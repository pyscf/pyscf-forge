#!/usr/bin/env python
# Copyright 2024-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Yu Hsuan Liang
#         Gengzhi Yang
#         Hong-Zhou Ye
#         Timothy C. Berkelbach
#

import numpy as np
from pyscf import lib
from pyscf.lib import logger, einsum
from pyscf.pbc.lpno import osv as osv_mod
from pyscf.pbc.lpno import kpair_domain as pd_mod
from pyscf.pbc.lpno.base import LocalMP2Base
from pyscf.pbc.lpno import kpao_mp2 as kpao_mp2_mod
from pyscf.pbc.lpno.kref import KPointReferenceMixin
from pyscf.pbc.lpno.tools import summarize_domain
from pyscf.pbc.lpno import ao2mo as _pbc_ao2mo
from pyscf.pbc.lpno import canonical
from pyscf.pbc.lpno import pair_data as pair_data_mod


class kdOSVMP2(KPointReferenceMixin, LocalMP2Base):
    '''Direct OSV-MP2 for periodic systems with k-point sampling.

    The mol, _scf, nocc, and nmo attributes describe the Gamma-point supercell.
    mol, cell, _scf, mo_coeff and mo_energy are built on first access, which
    pbc_osv_mode = 'pao' with direct integrals never needs.
    nlo_per_cell is the number of localized occupied orbitals in one unit cell,
    and e_hf, e_corr, and e_tot are per unit cell.

    After kernel(), t2[i, j] holds the amplitudes of near pair (i, j), with
    its first virtual index in the OSVs of i and its second in the OSVs of j.
    i is a reference-cell LO and j any supercell LO. The near pairs are the
    strong pairs, and there are no weak pairs.

    With keep_pair_data = True, the OSV bases and the data of a local
    coupled-cluster code are also kept in the pair_data attribute (see
    pyscf.pbc.lpno.pair_data.PairData). osv_coeff[j] is the OSV basis of LO j
    as (nvir_sc, nosv) coefficients over the supercell canonical virtual
    orbitals, and it takes 8 * nvir_sc * sum(nosv) bytes over all supercell
    LOs. make_rdm1, make_fno and to_canonical_t2 need this data. They
    describe the local wavefunction behind e_corr, not canonical MP2.

    Args:
        kmf : KRHF object with density fitting (with_df attribute required)
        lo_coeff : ndarray of shape (nao_supercell, nlo)
            Localized occupied orbital coefficients in the supercell basis.
        thresh_osv : float
            OSV truncation threshold. Default 1e-5.
        frozen : int or list of int, optional
            Frozen core orbital indices.
        mf : SCF object, optional
            Supercell SCF object.
        kmesh : list of int [nx, ny, nz], optional
            k-point mesh dimensions.

    Attributes:
        keep_pair_data : bool
            Keep the OSV bases and the other data in pair_data. Default is
            False. Set it before kernel().
        pbc_osv_mode : str
            Virtual space in which the OSVs are built: 'refcell' (default), the
            canonical virtual orbitals, or 'pao' (experimental), projected
            atomic orbitals of an atom domain.
        pbc_ao2mo_mode : str
            Density-fitting integrals: 'incore', 'outcore' (on disk), 'direct'
            (PAO mode only, without frozen virtuals or assigned orbitals) or
            'auto' (default), which picks 'direct' where it can and 'incore'
            otherwise. 'incore' falls back to 'outcore' when max_memory is too
            small.
        pbc_pao_domain_mode : str
            Atom domains of the PAOs: 'full' (default, all atoms), 'bp'
            (Boughton-Pulay) or 'principal' (largest Mulliken populations).
        pbc_pao_bp_thresh : float
            Completeness threshold of the 'bp' domains. Default 0.999.
        pbc_pao_principal_thresh : float
            Cumulative population of the 'principal' domains. Default 0.99.
        pbc_pao_q_thresh : float
            Atomic charge that selects atoms of the 'bp' or 'principal' domains.
            Default None, which is min(0.05, 5*(1-pbc_pao_bp_thresh)) for 'bp'
            and no charge criterion for 'principal'.
        pbc_pao_pair_screening : bool
            Whether thresh_distpair screens distant pairs in PAO mode. Default
            True.
        thresh_foo : float
            Residual coupling through LO Fock elements |F_ik| <= thresh_foo is
            neglected. Default 1e-5.
        thresh_distpair : float
            Energy cutoff in Hartree on the dipole estimate of each pair
            energy. A pair whose estimate is smaller in magnitude is a
            distant pair: its amplitudes are not solved, and its estimate is
            added to e_corr. Default 1e-6. Set 0 to disable the screening.
        dipole_mode : str
            Dipole estimate used for thresh_distpair, 'ewald' (lattice-summed,
            the default) or 'molecular' (bare dipole interaction, which is
            not lattice-periodic). 'direct' is an alias for 'molecular'.
        thresh_coupling : float
            Screen residual coupling terms with ``|F_ik| * ||T_src|| < thresh_coupling``
            at residual plan build (using initial-guess amplitudes when
            ``use_stacked_residual=True``, or current amplitudes in
            ``residual()``). Logs the dropped count and the sum of
            initial-guess estimates in ``_build_residual_plans()``.
            Default is 0 (disabled).
    '''

    ao2mo = _pbc_ao2mo.get_eris
    OSV = osv_mod.OSV
    PairDomain = pd_mod.PairDomain_kdOSV
    _keys = {'kpts', '_kscf', 'nlo', 'nlo_per_cell', 'pbc_ao2mo_mode',
             'pbc_osv_mode', *kpao_mp2_mod.PAO_KEYS,
             'keep_pair_data', 'thresh_coupling', 'osv_coeff', 'use_stacked_residual'}
    keep_pair_data = False

    def __init__(self, kmf, lo_coeff, thresh_osv=1e-5, frozen=None, mf=None, kmesh=None):
        lo_coeff = self._init_kpoint_reference(kmf, lo_coeff, kmesh)
        kmf = self._kscf
        super().__init__(kmf if mf is None else mf, lo_coeff, frozen=frozen)
        self.thresh_osv = thresh_osv
        self.with_df = kmf.with_df
        if mf is None:
            self._set_kspace_reference()

        self.thresh_coupling = 0
        self.dipole_mode = 'ewald'
        self.pbc_ao2mo_mode = 'auto'
        self.pbc_osv_mode = 'refcell'
        kpao_mp2_mod.set_default_options(self)
        self.use_stacked_residual = True
        self._pair_index = pd_mod.PeriodicPairIndex(
            self.nlo_per_cell, self.nlo, self._cell_sub)

    def _reset_run_state(self):
        super()._reset_run_state()
        self.osv_coeff = None

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        log = logger.new_logger(self, verbose)
        log.info('nlo_per_cell = %d', self.nlo_per_cell)
        if self.pbc_ao2mo_mode == 'auto':
            eff_mode = _pbc_ao2mo.resolve_ao2mo_mode(self)
            log.info('pbc_ao2mo_mode = auto (effective: %s)', eff_mode)
        else:
            log.info('pbc_ao2mo_mode = %s', self.pbc_ao2mo_mode)
        log.info('pbc_osv_mode = %s', self.pbc_osv_mode)
        if kpao_mp2_mod.uses_pao(self):
            kpao_mp2_mod.dump_flags(self, log)
        log.info('thresh_coupling = %.1e', self.thresh_coupling or 0)
        return self

    def _get_pair_index(self):
        pair_index = getattr(self, '_pair_index', None)
        if pair_index is None:
            pair_index = pd_mod.PeriodicPairIndex(
                self.nlo_per_cell, self.nlo, self._cell_sub)
            self._pair_index = pair_index
        return pair_index

    def make_osv(self, eris=None):
        log = logger.new_logger(self)
        if eris is None: eris = self.ao2mo()
        moe_lo = np.diag(self.foo)
        if kpao_mp2_mod.uses_pao(self):
            return kpao_mp2_mod.make_osv(self, eris, moe_lo)

        vir_coeff = self.split_mo_coeff()[2]
        vir_energy = self.split_mo_energy()[2]
        osv_param = self._get_osv_param()
        osv_param.update(self._get_refcell_osv_param(vir_coeff))
        osv = self.OSV(osv_param, eris, moe_lo,
                       vir_energy, verbose=self.verbose)

        summarize_domain(osv.nosv, log, 'OSV domain size')

        if self.chkfile:
            lib.chkfile.dump(self.chkfile, 'osv/nosv', osv.nosv)

        return osv

    def make_pao_full(self):
        return kpao_mp2_mod.make_pao_full(self)

    def get_osv_param(self):
        return {'thresh': self.thresh_osv}

    def _get_osv_param(self):
        return self.get_osv_param()

    def make_pair_domain(self, eris=None, timer=None):
        log = logger.new_logger(self)
        if timer is None: timer = {}

        cput0 = (logger.process_clock(), logger.perf_counter())
        owns_eris = eris is None
        if owns_eris: eris = self.ao2mo()
        cput1 = log.timer('DF ERIs', *cput0)
        timer['DF ERIs'] = np.asarray(cput1) - np.asarray(cput0)

        osv = self.make_osv(eris)
        to_vir = getattr(osv, 'get_canonical_projector', osv.u.__getitem__)
        if self.keep_pair_data:
            self.pair_data = pair_data_mod.new_pair_data(self, 'osv')
            self.pair_data.osv_coeff = [to_vir(j) for j in range(self.nlo)]
            self.pair_data.osv_energy = [np.array(osv.e[j]) for j in range(self.nlo)]
            self.osv_coeff = self.pair_data.osv_coeff
        if getattr(eris, '_refcell_ovLR', None) is not None:
            eris._refcell_ovLR = None
            eris._refcell_ovLI = None
        cput2 = log.timer('OSV domain', *cput1)
        timer['OSV domain'] = np.asarray(cput2) - np.asarray(cput1)

        if kpao_mp2_mod.uses_pao(self):
            return kpao_mp2_mod.make_kdosv_pair_domain(
                self, eris, osv, timer, cput2, log, owns_eris=owns_eris)

        pair_mask, epair_dist = self.screen_pairs(osv)
        self._update_pair_mask('Dist pair', ~pair_mask)
        self._update_pair_energy('Dist pair', epair_dist, ~pair_mask)
        cput3 = log.timer('Pair prescreen', *cput2)
        timer['Pair prescreen'] = np.asarray(cput3) - np.asarray(cput2)

        pair_index = self._get_pair_index()
        osv.get_ovlp(pair_mask=pd_mod.residual_ovlp_mask(
            pair_index, self.foo, self.thresh_foo, pair_mask, pair_mask,
            pair_index.expand_ref_pair_mask(pair_mask)))

        pair_domain = pd_mod.PairDomain_kdOSV(eris, osv, pair_mask, self.nlo_per_cell, self.nlo,
                                              list(zip(*np.where(pair_mask))),
                                              cell_sub=self._cell_sub)
        self._update_pair_mask('Strong pair', pair_domain.pair_mask)
        self._set_pair_tiers(pair_mask, pair_domain.pair_mask)

        if owns_eris:
            self._clear_eris(eris)

        cput4 = log.timer('Pair domain (JK build)', *cput3)
        timer['Pair domain'] = np.asarray(cput4) - np.asarray(cput3)

        return pair_domain

    def _set_pair_tiers(self, pair_mask, pair_mask_strong):
        data = self.pair_data
        if data is not None:
            data.mask_strong = pair_mask_strong
            data.mask_weak = np.zeros_like(pair_mask_strong)
            data.mask_dist = ~pair_mask
            data.e_dist = self._e_pair['Dist pair']
            pair_data_mod.add_dist_density(self, data)

    def kernel(self, eris=None, with_t2=True):
        out = super().kernel(eris)
        pair_data_mod.finish_pair_data(self)
        if not with_t2 and not self.keep_pair_data:
            self.t2 = None
            return self.e_corr, None
        return out

    def _get_refcell_osv_param(self, vir_coeff):
        return {
            'nlo_per_cell': self.nlo_per_cell,
            'vir_coeff': vir_coeff,
            's_ao': self.s1e,
            'kmesh': self.kmesh,
            'pair_index': self._get_pair_index(),
        }

    def _clear_eris(self, eris):
        if hasattr(eris, 'close'):
            eris.close()

    def _update_pair_mask(self, k, v):
        self._pair_mask[k] = v

    def _update_pair_energy(self, k, v, mask=None):
        self._e_pair_ss[k] = getattr(v, 'e_corr_ss', 0)
        self._e_pair_os[k] = getattr(v, 'e_corr_os', 0)
        self._e_pair[k] = v

    def screen_pairs(self, osv):
        """Return the near-pair mask and the dipole-model energies of the distant pairs."""
        return pd_mod.screen_pairs(self, osv)

    to_canonical_t2 = canonical.to_canonical_t2
    make_rdm1 = canonical.make_rdm1
    make_fno = canonical.make_fno

    def init_guess(self, pair_domain):
        t2 = pair_domain.new_array()
        moe_lo = np.diag(self.foo)
        osv = pair_domain.osv

        for i, j in pair_domain.loop_pair():
            e_osv_i = osv.e[i]
            e_osv_j = osv.e[j]
            denom = moe_lo[i] + moe_lo[j] - (e_osv_i[:, None] + e_osv_j)
            t2[i, j] = pair_domain.K[i, j] / denom

        return t2

    def update_amp(self, t2, pair_domain):
        t2new = t2.copy()
        moe_lo = np.diag(self.foo)
        osv = pair_domain.osv
        foo_mask = abs(self.foo) > self.thresh_foo

        use_prepacked = getattr(self, 'use_stacked_residual', False)
        if use_prepacked and pair_domain.residual_plans is None:
            pair_domain.residual_plans = self._build_residual_plans(
                t2, pair_domain, foo_mask)

        for i, j in pair_domain.loop_pair():
            if use_prepacked:
                R = self._residual_prepacked(t2new,
                                             pair_domain.residual_plans[(i, j)])
            else:
                R = self.residual(t2new, pair_domain, i, j, foo_mask)
            e_osv_i = osv.e[i]
            e_osv_j = osv.e[j]
            denom = moe_lo[i] + moe_lo[j] - (e_osv_i[:, None] + e_osv_j)
            t2new[i, j] = R / denom
        return t2new

    def residual(self, t2, pair_domain, i, j, foo_mask):
        R = pair_domain.K[i, j].copy()
        S = pair_domain.S
        nosv = pair_domain.osv.nosv
        foo = self.foo
        tol = self.thresh_coupling or 0

        pair_index = self._get_pair_index()

        for k in pair_domain.loop_k(i,j):
            k_ref, R_idx_k = pair_index.ref_cell(k)
            j_shifted = pair_index.relative_lo(j, R_idx_k)

            if k != j and foo_mask[k, j] and (i, k) in t2:
                S_kj = S[max(k, j), min(k, j)]
                if k < j: S_kj = S_kj.T.conj()
                if S_kj.shape != (nosv[k], nosv[j]):
                    raise ValueError(
                        f'Missing OSV overlap block S[{k}, {j}]: '
                        f'expected {(nosv[k], nosv[j])}, got {S_kj.shape}')
                if S_kj.size and (
                        tol <= 0 or abs(foo[k, j]) * np.linalg.norm(t2[i, k]) >= tol):
                    R -= foo[k, j] * lib.dot(t2[i, k], S_kj)

            if k != i and foo_mask[i, k] and (k_ref, j_shifted) in t2:
                S_ik = S[max(i, k), min(i, k)]
                if i < k: S_ik = S_ik.T.conj()
                if S_ik.shape != (nosv[i], nosv[k]):
                    raise ValueError(
                        f'Missing OSV overlap block S[{i}, {k}]: '
                        f'expected {(nosv[i], nosv[k])}, got {S_ik.shape}')
                if S_ik.size and (
                        tol <= 0
                        or abs(foo[i, k]) * np.linalg.norm(t2[k_ref, j_shifted]) >= tol):
                    R -= foo[i, k] * lib.dot(S_ik, t2[k_ref, j_shifted])
        return R

    def _build_residual_plans(self, t2, pair_domain, foo_mask):
        S = pair_domain.S
        nosv = pair_domain.osv.nosv
        foo = self.foo
        plans = {}
        pair_index = self._get_pair_index()
        log = logger.new_logger(self)
        tol = self.thresh_coupling or 0
        src_norm = {}
        n_total = 0
        n_drop = 0
        e_drop = 0.0

        def _keep(t2key, f, tval):
            nonlocal n_total, n_drop, e_drop
            n_total += 1
            if tol <= 0:
                return True
            val = src_norm.get(t2key)
            if val is None:
                val = src_norm[t2key] = float(np.linalg.norm(tval))
            est = abs(f) * val
            if est >= tol:
                return True
            n_drop += 1
            e_drop += est
            return False

        for i, j in pair_domain.loop_pair():
            term1_keys = []
            term1_fock = []
            term1_S = []
            term2_keys = []
            term2_fock = []
            term2_S = []

            for k in pair_domain.loop_k(i, j):
                k_ref, R_idx_k = pair_index.ref_cell(k)
                j_shifted = pair_index.relative_lo(j, R_idx_k)

                if k != j and foo_mask[k, j] and (i, k) in t2:
                    S_kj = S[max(k, j), min(k, j)]
                    if k < j: S_kj = S_kj.T.conj()
                    if S_kj.shape != (nosv[k], nosv[j]):
                        raise ValueError(
                            f'Missing OSV overlap block S[{k}, {j}]: '
                            f'expected {(nosv[k], nosv[j])}, got {S_kj.shape}')
                    if S_kj.size and _keep((i, k), foo[k, j], t2[i, k]):
                        term1_keys.append((i, k))
                        term1_fock.append(foo[k, j])
                        term1_S.append(np.ascontiguousarray(S_kj))

                if k != i and foo_mask[i, k] and (k_ref, j_shifted) in t2:
                    S_ik = S[max(i, k), min(i, k)]
                    if i < k: S_ik = S_ik.T.conj()
                    if S_ik.shape != (nosv[i], nosv[k]):
                        raise ValueError(
                            f'Missing OSV overlap block S[{i}, {k}]: '
                            f'expected {(nosv[i], nosv[k])}, got {S_ik.shape}')
                    if S_ik.size and _keep((k_ref, j_shifted), foo[i, k], t2[k_ref, j_shifted]):
                        term2_keys.append((k_ref, j_shifted))
                        term2_fock.append(foo[i, k])
                        term2_S.append(np.ascontiguousarray(S_ik))

            plan = {'K': pair_domain.K[i, j]}
            plan['term1_keys'] = term1_keys
            plan['term1_fock'] = np.ascontiguousarray(term1_fock, dtype=np.float64)
            plan['term1_R'] = np.vstack(term1_S) if term1_S else None
            plan['term2_keys'] = term2_keys
            plan['term2_fock'] = np.ascontiguousarray(term2_fock, dtype=np.float64)
            plan['term2_L'] = np.hstack(
                [f * s for f, s in zip(term2_fock, term2_S)]
            ) if term2_S else None
            plans[(i, j)] = plan

        if tol > 0:
            log.info(
                'coupling contribution screen (%.1e): %d / %d entries dropped, '
                'dropped |F|*|T| estimate sum %.3e',
                tol, n_drop, n_total, e_drop)
        return plans

    def _residual_prepacked(self, t2, plan):
        term1_keys = plan['term1_keys']
        term2_keys = plan['term2_keys']
        n_total = len(term1_keys) + len(term2_keys)
        if n_total == 0:
            return plan['K'].copy()
        R = plan['K'].copy()
        if term1_keys:
            L1 = np.hstack([f * t2[key]
                            for key, f in zip(term1_keys, plan['term1_fock'])])
            R -= lib.dot(L1, plan['term1_R'])
        if term2_keys:
            R2 = np.vstack([t2[key] for key in term2_keys])
            R -= lib.dot(plan['term2_L'], R2)
        return R

    def _energy_corr_pair(self, pair_domain, t2, with_ex=True):
        e_ss = {}
        e_os = {}

        for i, j in pair_domain.loop_pair():
            fac = 1 if i == j else 2
            ed = einsum('ab,ab->', t2[i, j], pair_domain.K[i, j]) * fac
            ex = (einsum('ab,ab->', t2[i, j], pair_domain.J[i, j]) * fac
                  if with_ex else 0)
            e_ss[i, j] = ed - ex
            e_os[i, j] = ed

        self._e_pair_ss['Strong pair'] = e_ss
        self._e_pair_os['Strong pair'] = e_os
        self._e_pair['Strong pair'] = {k: e_ss.get(k, 0) + e_os.get(k, 0) for k in e_ss}
        return

    def energy_corr(self, pair_domain, t2):
        self._energy_corr_pair(pair_domain, t2, with_ex=True)
        e_corr_sum, e_ss_sum, e_os_sum = self._sum_e_corr()
        e_corr = lib.tag_array(e_corr_sum,
                               e_corr_ss=e_ss_sum,
                               e_corr_os=e_os_sum)
        return e_corr

    def _sum_e_corr(self):
        total_ss_corr = 0.0
        total_os_corr = 0.0

        if 'Strong pair' in self._e_pair_ss:
            for (i, j), e_ss in self._e_pair_ss['Strong pair'].items():
                e_os = self._e_pair_os['Strong pair'][(i, j)]

                if i == j:
                    total_ss_corr += e_ss
                    total_os_corr += e_os
                else:
                    total_ss_corr += 0.5 * e_ss
                    total_os_corr += 0.5 * e_os


        for k in ['Dist pair']:
            if k in self._e_pair:
                arr_ss = self._e_pair_ss[k]
                arr_os = self._e_pair_os[k]
                for i in range(self.nlo_per_cell):
                    for j in range(self.nlo):
                        factor = 0.5 if i != j else 1.0
                        total_ss_corr += arr_ss[i, j].real * factor
                        total_os_corr += arr_os[i, j].real * factor

        total_e_corr = total_ss_corr + total_os_corr
        return total_e_corr, total_ss_corr, total_os_corr


    def _finalize(self, timer):
        from pyscf.mp.mp2 import MP2
        log = logger.new_logger(self)
        MP2._finalize(self)
        self._timer_summary(timer)

        log.info('-' * 44)
        log.info('Correlation energy breakdown')
        log.info('-' * 44)

        e_strong = 0.0
        for (i, j), energy in self._e_pair['Strong pair'].items():
            if i == j:
                e_strong += energy
            else:
                e_strong += 0.5 * energy

        e_total = self.e_corr

        log.info('%-15s  % 14.9f (%6.2f%%)', 'Strong pair', e_strong,
                 e_strong / e_total * 100 if e_total != 0 else 0)

        for k in ['Dist pair']:
            e_k = 0.0
            if k in self._e_pair:
                arr = self._e_pair[k]
                for i in range(self.nlo_per_cell):
                    for j in range(self.nlo):
                        factor = 0.5 if i != j else 1.0
                        e_k += arr[i, j].real * factor
            if e_k != 0 or k in self._e_pair:
                log.info('%-15s  % 14.9f (%6.2f%%)', k, e_k,
                         e_k / e_total * 100 if e_total != 0 else 0)

        log.info('-' * 44)
        log.info('%-15s  % 14.9f (100.00%%)', 'Total', e_total)
        log.info('-' * 44)
        log.info('')
