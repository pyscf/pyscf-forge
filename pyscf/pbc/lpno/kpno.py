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
from pyscf.lib import logger

from pyscf.pbc.lpno import osv as osv_mod
from pyscf.pbc.lpno.kappa import kappa_amp_factor, validate_kappa
from pyscf.pbc.lpno import kpair_domain as pd_mod
from pyscf.pbc.lpno import kpao_mp2 as kpao_mp2_mod
from pyscf.pbc.lpno.kkappa import solve_strong_pairs_kappa
from pyscf.pbc.lpno.kref import KPointReferenceMixin
from pyscf.pbc.lpno.kpair_domain import sum_periodic_pair_energy
from pyscf.pbc.lpno.base import LocalMP2Base
from pyscf.pbc.lpno.tools import summarize_domain
from pyscf.pbc.lpno import ao2mo as _pbc_ao2mo
from pyscf.pbc.lpno import canonical
from pyscf.pbc.lpno import pair_data as pair_data_mod

einsum = lib.einsum

THRESH_PRESETS = {
    'loose': {
        'thresh_pno': 1e-6,
        'thresh_osv': 3e-5,
        'thresh_distpair': 3e-6,
        'thresh_weakpair': 3e-5,
        'thresh_coupling': 1e-5,
        'promote_screened_pairs': False,
        'pbc_pao_doi_thresh': 5e-3,
    },
    'normal': {
        'thresh_pno': 3e-7,
        'thresh_osv': 3e-5,
        'thresh_distpair': 1e-6,
        'thresh_weakpair': 3e-6,
        'thresh_coupling': 1e-5,
        'promote_screened_pairs': False,
        'pbc_pao_doi_thresh': 3e-3,
    },
    'tight': {
        'thresh_pno': 1e-7,
        'thresh_osv': 1e-5,
        'thresh_distpair': 3e-7,
        'thresh_weakpair': 1e-6,
        'thresh_coupling': 1e-6,
        'promote_screened_pairs': False,
        'pbc_pao_doi_thresh': 1e-3,
    },
    'verytight': {
        'thresh_pno': 1e-8,
        'thresh_osv': 1e-5,
        'thresh_distpair': 1e-7,
        'thresh_weakpair': 3e-7,
        'thresh_coupling': 1e-6,
        'promote_screened_pairs': False,
        'pbc_pao_doi_thresh': 5e-4,
    },
}

OSV_THRESH_PRESETS = {
    'loose': {
        'thresh_osv': 3e-5,
        'thresh_distpair': 3e-6,
        'thresh_coupling': 1e-5,
        'pbc_pao_doi_thresh': 5e-3,
    },
    'normal': {
        'thresh_osv': 1e-5,
        'thresh_distpair': 1e-6,
        'thresh_coupling': 1e-5,
        'pbc_pao_doi_thresh': 3e-3,
    },
    'tight': {
        'thresh_osv': 3e-6,
        'thresh_distpair': 3e-7,
        'thresh_coupling': 1e-6,
        'pbc_pao_doi_thresh': 1e-3,
    },
    'verytight': {
        'thresh_osv': 1e-6,
        'thresh_distpair': 1e-7,
        'thresh_coupling': 1e-6,
        'pbc_pao_doi_thresh': 5e-4,
    },
}


def set_thresholds(mp, tier):
    """Apply a calibrated threshold preset (loose, normal, tight, verytight) to ``mp``."""
    presets = (
        OSV_THRESH_PRESETS
        if hasattr(mp, 'thresh_osv') and not hasattr(mp, 'thresh_pno')
        else THRESH_PRESETS
    )
    if not isinstance(tier, str):
        raise ValueError(
            f"unknown threshold preset {tier!r}; choose from {tuple(presets)}"
        )
    key = tier.strip().lower().replace('-', '').replace('_', '')
    preset = presets.get(key)
    if preset is None:
        raise ValueError(
            f"unknown threshold preset {tier!r}; choose from {tuple(presets)}"
        )
    for attr, val in preset.items():
        if hasattr(mp, attr):
            setattr(mp, attr, val)
    return mp


class KPNOMP2(KPointReferenceMixin, LocalMP2Base):
    '''Pair natural orbital (PNO) MP2 for periodic systems with k-point sampling.

    The mol, _scf, nocc, and nmo attributes describe the Gamma-point supercell.
    mol, cell, _scf, mo_coeff and mo_energy are built on first access, which
    pbc_osv_mode = 'pao' with direct integrals never needs.
    nlo_per_cell is the number of localized occupied orbitals in one unit cell,
    and e_hf, e_corr, and e_tot are per unit cell.

    After kernel(), t2[i, j] holds the amplitudes of strong pair (i, j) in
    its PNO basis, where i is a reference-cell LO and j any supercell LO.

    With keep_pair_data = True, the pair bases and the data of a local
    coupled-cluster code are also kept in the pair_data attribute (see
    pyscf.pbc.lpno.pair_data.PairData). pno_coeff[i, j] is the PNO basis of
    strong pair (i, j) as (nvir_sc, npno) coefficients over the supercell
    canonical virtual orbitals, and it takes 8 * nvir_sc * sum(npno) bytes
    over the strong pairs. The weak pairs add their semicanonical amplitudes
    and pair domains. make_rdm1, make_fno and to_canonical_t2 need this data.
    They describe the local wavefunction behind e_corr, not canonical MP2.

    Args:
        kmf : KRHF object with density fitting (with_df attribute required)
        lo_coeff : ndarray of shape (nao_supercell, nlo)
            Localized occupied orbital coefficients in the supercell basis.
        thresh_pno : float
            PNO truncation threshold based on occupation numbers. Default 3e-7.
            None keeps all PNOs, which gives OSV-MP2 with thresh_osv = 1e-5
            and thresh_weakpair = 0 by default.
        frozen : int or list of int, optional
            Frozen core orbital indices.
        mf : SCF object, optional
            Supercell SCF object.
        kmesh : list of int [nx, ny, nz], optional
            k-point mesh dimensions.
        kappa : float, optional
            Positive regularization parameter for orbital-invariant kappa-MP2
            (Lee & Head-Gordon, JCTC 2018, 14, 5203). Default None (unregularized).
            The strong pairs are then solved by Lanczos with conv_tol as its
            tolerance and max_cycle as its largest number of steps. It keeps one
            copy of the strong-pair amplitudes per step, up to max_cycle copies,
            without checking max_memory.

    Attributes:
        keep_pair_data : bool
            Keep the pair bases, weak-pair amplitudes and the other data in
            pair_data. Default is False. Set it before kernel().
        thresh_osv : float
            OSV truncation threshold. PNOs are built within the joint OSV
            space of a pair, so it bounds the accuracy of the method.
            Default is thresh_pno**0.5 / 10, limited to [1e-5, 3e-5].
        thresh_weakpair : float
            Energy cutoff in Hartree on the semicanonical energy of a pair in
            its joint OSV space. A pair below it is a weak pair, which adds
            its semicanonical energy only and is not coupled to other pairs.
            Default is min(3e-6, 10 * thresh_pno) (0 when thresh_pno is None
            or <= 1e-9).
        thresh_pno_ene : float
            Smallest fraction of the semicanonical pair energy that the PNOs
            recover (Eq. 19 of Werner et al., JCTC 2015, 11, 484). It prevents
            an empty PNO space. Default 0.9.
        thresh_psv_lindep : float
            Linear-dependency threshold of the joint OSV space. Default 1e-6.
        compress_diagpair : bool
            Whether to compress diagonal pairs with PNOs. Default False.
        pbc_osv_mode : str
            Virtual space in which the OSVs are built: 'canonical' (default;
            'refcell' is a legacy alias), the supercell canonical virtual
            orbitals, or 'pao', projected atomic orbitals of an atom domain.
        pbc_ao2mo_mode : str
            Density-fitting integrals: 'auto' (default, memory-budgeted B_k
            caching in PAO mode or incore otherwise), 'incore', 'direct' (PAO
            two-pass streaming), or 'outcore' (on disk).
        pbc_pao_domain_mode : str
            Atom domains of the PAOs: 'full' (default, all atoms), 'doi'
            (periodic differential overlap integrals), 'bp' (Boughton-Pulay),
            or 'principal' (largest Mulliken populations).
        pbc_pao_doi_thresh : float
            DOI score cutoff for 'doi' domains. Default 3e-3.
        pbc_pao_doi_metric : str
            DOI aggregation metric: 'shell_max' (default) or 'frob'.
        pbc_pao_doi_grid_level : int
            Primitive-cell Becke grid level for 'doi' domains. Default 0.
        pbc_pao_bp_thresh : float
            Completeness threshold of the 'bp' domains. Default 0.999.
        pbc_pao_principal_thresh : float
            Cumulative population of the 'principal' domains. Default 0.99.
        pbc_pao_q_thresh : float
            Atomic charge that selects atoms of the 'bp' or 'principal' domains.
            Default None, which is min(0.05, 5*(1-pbc_pao_bp_thresh)) for 'bp'
            and no charge criterion for 'principal'.
        pbc_pao_pair_screening : bool or None
            Whether thresh_distpair screens distant pairs in PAO mode. Default
            None (enabled whenever thresh_distpair > 0).
        thresh_foo : float
            Residual coupling through LO Fock elements |F_ik| <= thresh_foo is
            neglected. Default 1e-5.
        promote_screened_pairs : bool
            Whether the strong-pair residuals also couple through the LO Fock
            matrix to distant pairs, whose amplitudes stay at their
            semicanonical values. Default False. Not used with kappa.
        t2_clip_max : float
            Largest magnitude of an amplitude element in each update of the
            iterative solver. Default None (no clipping). Not used with kappa.
        thresh_distpair : float
            Energy cutoff in Hartree on the dipole estimate of each pair
            energy. A pair whose estimate is smaller in magnitude is a
            distant pair: its amplitudes are not solved, and its estimate is
            added to e_corr. Default is min(1e-6, thresh_weakpair / 3)
            (0 when thresh_pno is None or <= 1e-9). Set 0 to disable screening.
        dipole_mode : str
            Dipole estimate used for thresh_distpair, 'ewald' (lattice-summed,
            the default) or 'molecular' (bare dipole interaction, which is
            not lattice-periodic). 'direct' is an alias for 'molecular'.
        thresh_coupling : float
            Screen residual coupling terms with
            ``scale * |F_ik| * ||T_src|| < thresh_coupling`` (``scale = 2`` for
            diagonal targets ``i == j``) at residual plan build using
            initial-guess amplitudes, and skip screened-pair promotions with
            nonzero dipole estimate ``|F| * sqrt(|E_dist|) < thresh_coupling``.
            Logs the dropped count and the sum of initial-guess estimates.
            Default is 1e-5 (auto-disabled when ``thresh_pno`` is None or
            ``<= 1e-9``, ``thresh_foo <= 0``, or ``kappa`` is set).
    '''
    ao2mo = _pbc_ao2mo.get_eris
    OSV = osv_mod.OSV
    PairDomain = pd_mod.PairDomain_kPNO
    _keys = {'kpts', '_kscf', 'nlo', 'nlo_per_cell', 'pbc_ao2mo_mode',
             'pbc_osv_mode', 'promote_screened_pairs', 'keep_pair_data',
             'thresh_coupling', '_thresh_coupling', '_thresh_distpair',
             '_thresh_osv', '_thresh_weakpair', 'kappa', '_kappa',
             *kpao_mp2_mod.PAO_KEYS, 'thresh_pno', 'thresh_pno_ene',
             'thresh_psv_lindep', 'compress_diagpair', 'pno_coeff',
             't2_clip_max', 'with_ex_ene'}
    keep_pair_data = False
    with_ex_ene = True

    def __init__(self, kmf, lo_coeff, thresh_pno=3e-7, frozen=None, mf=None,
                 kmesh=None, kappa=None):
        lo_coeff = self._init_kpoint_reference(kmf, lo_coeff, kmesh)
        kmf = self._kscf
        super().__init__(kmf if mf is None else mf, lo_coeff, frozen=frozen)
        self.with_df = kmf.with_df
        if mf is None:
            self._set_kspace_reference()

        self.thresh_pno = thresh_pno
        self.thresh_pno_ene = 0.9
        self._thresh_osv = None
        self._thresh_weakpair = None
        self.thresh_psv_lindep = 1e-6
        self.compress_diagpair = False

        self._kappa = None
        self.kappa = kappa
        self._thresh_coupling = None
        self._thresh_distpair = None
        self.dipole_mode = 'ewald'

        self.t2_clip_max = None
        self.pbc_ao2mo_mode = 'auto'
        self.pbc_osv_mode = 'canonical'
        kpao_mp2_mod.set_default_options(self)
        self.promote_screened_pairs = False

        self._pair_index = pd_mod.PeriodicPairIndex(
            self.nlo_per_cell, self.nlo, self._cell_sub)

    @property
    def thresh_osv(self):
        if self._thresh_osv is None:
            return float(np.clip(max(self.thresh_pno or 0.0, 0.0)**0.5 / 10, 1e-5, 3e-5))
        return self._thresh_osv

    @thresh_osv.setter
    def thresh_osv(self, x):
        self._thresh_osv = x

    @property
    def thresh_distpair(self):
        if self._thresh_distpair is not None:
            return self._thresh_distpair
        if self.thresh_pno is None or self.thresh_pno <= 1e-9:
            return 0.0
        return float(min(1e-6, self.thresh_weakpair / 3.0))

    @thresh_distpair.setter
    def thresh_distpair(self, x):
        self._thresh_distpair = x

    @property
    def thresh_weakpair(self):
        if self._thresh_weakpair is None:
            if self.thresh_pno is None or self.thresh_pno <= 1e-9:
                return 0.0
            return float(min(3e-6, 10.0 * self.thresh_pno))
        return self._thresh_weakpair

    @thresh_weakpair.setter
    def thresh_weakpair(self, x):
        self._thresh_weakpair = x

    @property
    def thresh_coupling(self):
        if self._thresh_coupling is not None:
            return self._thresh_coupling
        if self.kappa is not None:
            return 0.0
        if (self.thresh_foo or 0) <= 0:
            return 0.0
        if self.thresh_pno is None or self.thresh_pno <= 1e-9:
            return 0.0
        return 1e-5

    @thresh_coupling.setter
    def thresh_coupling(self, x):
        self._thresh_coupling = x

    def set_thresholds(self, tier):
        return set_thresholds(self, tier)

    def check_sanity(self):
        super().check_sanity()
        t_dist = self.thresh_distpair or 0
        t_weak = self.thresh_weakpair or 0
        if t_dist > t_weak > 0:
            logger.new_logger(self).warn(
                'thresh_distpair (%.3e) > thresh_weakpair (%.3e); '
                'distant pair screening may bypass the weak-pair tier.',
                t_dist, t_weak,
            )
        return self

    @property
    def pno_param(self):
        if self.thresh_pno is None:
            return None
        return {'thresh': self.thresh_pno, 'thresh_ene': self.thresh_pno_ene}

    @property
    def kappa(self):
        return self._kappa

    @kappa.setter
    def kappa(self, value):
        self._kappa = validate_kappa(value)

    def _reset_run_state(self):
        super()._reset_run_state()
        self.pno_coeff = None
        self._t2_coupling = {}
        self._promote_screened = False

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        log = logger.new_logger(self, verbose)
        log.info('thresh_pno = %s', self.thresh_pno)
        log.info('thresh_pno_ene = %g', self.thresh_pno_ene)
        log.info('thresh_weakpair = %g', self.thresh_weakpair)
        log.info('thresh_psv_lindep = %g', self.thresh_psv_lindep)
        log.info('compress_diagpair = %s', self.compress_diagpair)
        log.info('nlo_per_cell = %d', self.nlo_per_cell)
        eff_mode = _pbc_ao2mo.resolve_ao2mo_mode(self)
        if self.pbc_ao2mo_mode == 'auto' or eff_mode != self.pbc_ao2mo_mode:
            log.info('pbc_ao2mo_mode = %s (effective: %s)',
                     self.pbc_ao2mo_mode, eff_mode)
        else:
            log.info('pbc_ao2mo_mode = %s', self.pbc_ao2mo_mode)
        log.info('pbc_osv_mode = %s', self.pbc_osv_mode)
        if kpao_mp2_mod.uses_pao(self):
            kpao_mp2_mod.dump_flags(self, log)
        if self.kappa is None:
            log.info('promote_screened_pairs = %s', self.promote_screened_pairs)
            log.info('thresh_coupling = %.1e', self.thresh_coupling or 0)
        else:
            log.info('promote_screened_pairs = %s (effective: False under kappa)',
                     self.promote_screened_pairs)
            log.info('thresh_coupling = %.1e (ignored under kappa)',
                     self.thresh_coupling or 0)
        log.info('kappa = %s', self.kappa)
        return self

    def _get_pair_index(self):
        pair_index = getattr(self, '_pair_index', None)
        if pair_index is None:
            pair_index = pd_mod.PeriodicPairIndex(
                self.nlo_per_cell, self.nlo, self._cell_sub)
            self._pair_index = pair_index
        return pair_index

    def make_osv(self, eris, thresh_osv=None):
        log = logger.new_logger(self)
        if thresh_osv is None: thresh_osv = self.thresh_osv
        moe_lo = np.diag(self.foo)
        if kpao_mp2_mod.uses_pao(self):
            return kpao_mp2_mod.make_osv(self, eris, moe_lo, thresh_osv)

        vir_energy = self.split_mo_energy()[2]
        osv_param = {'thresh': thresh_osv, 'kappa': self.kappa}
        osv_param.update(self._get_refcell_osv_param())
        osv = self.OSV(osv_param, eris, moe_lo, vir_energy)
        summarize_domain(osv.nosv, log, 'OSV domain size')
        if self.chkfile:
            lib.chkfile.dump(self.chkfile, 'osv/nosv', osv.nosv)
        return osv

    def make_pao_full(self):
        return kpao_mp2_mod.make_pao_full(self)

    def make_pair_domain(self, eris=None, timer=None):
        log = logger.new_logger(self)
        if timer is None: timer = {}

        cput0 = (logger.process_clock(), logger.perf_counter())
        owns_eris = eris is None
        if owns_eris: eris = self.ao2mo()
        cput1 = log.timer('DF ERIs', *cput0)
        timer['DF ERIs'] = np.asarray(cput1) - np.asarray(cput0)

        osv = self.make_osv(eris)
        if owns_eris and getattr(eris, '_refcell_ovLR', None) is not None:
            eris._refcell_ovLR = None
            eris._refcell_ovLI = None
        cput2 = log.timer('OSV domain', *cput1)
        timer['OSV domain'] = np.asarray(cput2) - np.asarray(cput1)

        if kpao_mp2_mod.uses_pao(self):
            return kpao_mp2_mod.make_kpno_pair_domain(
                self, eris, osv, timer, cput2, log, owns_eris=owns_eris)

        pair_mask, epair_dist = self.screen_pairs(osv)
        self._update_pair_mask('Dist pair', ~pair_mask)
        self._update_pair_energy('Dist pair', epair_dist, ~pair_mask)

        cput3 = log.timer('Pair prescreen', *cput2)
        timer['Pair prescreen'] = np.asarray(cput3) - np.asarray(cput2)

        promote_screened = self._should_promote_screened(pair_mask)
        self._promote_screened = promote_screened
        pair_mask_domain = (
            self._screened_promotion_mask(pair_mask, epair_dist)
            if promote_screened else pair_mask
        )
        if promote_screened:
            log.info('Screened-pair promotion: %d Energy-near | %d Promoted | %d Total pairs',
                     np.count_nonzero(pair_mask),
                     np.count_nonzero(pair_mask_domain & ~pair_mask),
                     np.count_nonzero(pair_mask_domain))

        pair_mask_full = self._expand_pair_mask(pair_mask_domain)
        ovlp_mask = pd_mod.residual_ovlp_mask(
            self._get_pair_index(), self.foo, self.thresh_foo,
            pair_mask, pair_mask_domain, pair_mask_full)
        osv.get_ovlp(pair_mask=ovlp_mask)
        osv.get_fock(pair_mask=pair_mask_full)

        moe_lo = np.diag(self.foo)
        vir_energy = self.split_mo_energy()[2]

        pair_domain = self.PairDomain(eris, osv, self.pno_param, moe_lo, vir_energy,
                                      pair_mask=pair_mask_domain,
                                      nlo_per_cell=self.nlo_per_cell,
                                      nlo=self.nlo,
                                      thresh_psv_lindep=self.thresh_psv_lindep,
                                      thresh_weakpair=self.thresh_weakpair,
                                      with_ex_ene=self.with_ex_ene,
                                      compress_diagpair=self.compress_diagpair,
                                      cell_sub=self._cell_sub,
                                      keep_weak_domains=promote_screened or self.keep_pair_data,
                                      kappa=self.kappa)

        if owns_eris:
            self._clear_eris(eris)
        pair_domain.eris = None
        osv.F = None

        pair_mask_strong = pair_mask & pair_domain.pair_mask_strong
        pair_mask_promoted = pair_mask_domain & ~pair_mask
        pair_domain.pair_mask_promoted = pair_mask_promoted
        pair_domain.pair_mask_strong = pair_mask_strong
        pair_domain.pair_mask_residual = pair_mask_strong | pair_mask_promoted
        pair_mask_weak = pair_mask & (~pair_mask_strong)

        if not self.keep_pair_data:
            for i, j in zip(*np.where(pair_mask_weak)):
                i, j = int(i), int(j)
                pair_domain.e[i].pop(j, None)
                pair_domain.w[i].pop(j, None)
                pair_domain.K[i].pop(j, None)

        self._update_pair_mask('Strong pair', pair_mask_strong)
        self._update_pair_mask('Weak pair', pair_mask_weak)
        if self.keep_pair_data:
            self._make_pair_data(pair_domain, pair_mask, pair_mask_weak)

        if hasattr(pair_domain, 'epair_psv'):
            self._update_pair_energy('Weak pair',
                                     self._mask_pair_energy(pair_domain.epair_psv,
                                                            pair_mask_weak))

        if self.pno_param is not None and hasattr(pair_domain, 'epair_pno'):
            self._update_pair_energy('PNO truncation',
                                     self._mask_pair_energy(pair_domain.epair_pno,
                                                            pair_mask_strong))

        summarize_domain(pair_domain.npsv, log, 'PNO domain size')

        cput4 = log.timer('Pair domain (PNO build)', *cput3)
        timer['Pair domain'] = np.asarray(cput4) - np.asarray(cput3)

        return pair_domain

    def _should_promote_screened(self, pair_mask):
        if not bool(np.any(~pair_mask)):
            return False
        promote = bool(getattr(self, 'promote_screened_pairs', False))
        if self.kappa is not None:
            if promote:
                logger.new_logger(self).warn(
                    'promote_screened_pairs=True is disabled when kappa is set; '
                    'strong-pair kappa-MP2 solves on the strong-pair subspace only.'
                )
            return False
        return promote

    def _screened_promotion_mask(self, pair_mask, epair=None):
        pair_mask_residual = pair_mask.copy()
        foo = self.foo
        foo_mask = abs(foo) > self.thresh_foo
        near_i, near_j = np.where(pair_mask)
        pair_index = self._get_pair_index()

        tol = self.thresh_coupling or 0
        tnorm = None
        if tol > 0 and epair is not None:
            tnorm = np.sqrt(np.abs(np.asarray(epair)))
        n_drop = 0
        e_drop = 0.0

        for i, j in zip(near_i, near_j):
            for k in np.where(foo_mask[:, j])[0]:
                if k == j:
                    continue
                if tnorm is not None and not pair_mask_residual[i, k] and tnorm[i, k] > 0:
                    est = abs(foo[k, j]) * tnorm[i, k]
                    if est < tol:
                        n_drop += 1
                        e_drop += est
                        continue
                pair_mask_residual[i, k] = True

            for k in np.where(foo_mask[i, :])[0]:
                if k == i:
                    continue
                k_ref, k_cell = pair_index.ref_cell(k)
                j_relative = pair_index.relative_lo(j, k_cell)
                if (tnorm is not None
                        and not pair_mask_residual[k_ref, j_relative]
                        and tnorm[k_ref, j_relative] > 0):
                    est = abs(foo[i, k]) * tnorm[k_ref, j_relative]
                    if est < tol:
                        n_drop += 1
                        e_drop += est
                        continue
                pair_mask_residual[k_ref, j_relative] = True

        if tnorm is not None:
            logger.new_logger(self).info(
                'coupling promotion screen (%.1e): %d promotions dropped, '
                'dropped |F|*|T_est| sum %.3e', tol, n_drop, e_drop)
        return pair_mask_residual

    def _mask_pair_energy(self, e_pair, mask):
        e_pair_masked = np.asarray(e_pair) * mask
        e_pair_ss = getattr(e_pair, 'e_corr_ss', e_pair * 0.5) * mask
        e_pair_os = getattr(e_pair, 'e_corr_os', e_pair * 0.5) * mask
        return lib.tag_array(e_pair_masked, e_corr_ss=e_pair_ss, e_corr_os=e_pair_os)

    def _get_refcell_osv_param(self):
        return {
            'nlo_per_cell': self.nlo_per_cell,
            'vir_coeff': self.split_mo_coeff()[2],
            's_ao': self.s1e,
            'kmesh': self.kmesh,
            'pair_index': self._get_pair_index(),
        }

    def _expand_pair_mask(self, pair_mask):
        return self._get_pair_index().expand_ref_pair_mask(pair_mask)

    def _clear_eris(self, eris):
        if hasattr(eris, 'close'):
            eris.close()

    def screen_pairs(self, osv):
        """Return the near-pair mask and the dipole-model energies of the distant pairs."""
        return pd_mod.screen_pairs(self, osv)

    to_canonical_t2 = canonical.to_canonical_t2
    make_rdm1 = canonical.make_rdm1
    make_fno = canonical.make_fno

    def _make_pair_data(self, pair_domain, pair_mask, pair_mask_weak):
        '''Collect the pair tiers, bases and semicanonical data for ``self.pair_data``.'''
        data = pair_data_mod.new_pair_data(self, 'pno')
        data.mask_strong = pair_domain.pair_mask_strong
        data.mask_weak = pair_mask_weak
        data.mask_dist = ~pair_mask
        data.pno_coeff = {}
        data.pno_energy = {}
        for i, j in pair_domain.loop_strong_pairs():
            data.pno_coeff[i, j] = pair_domain.get_u(i, j)
            data.pno_energy[i, j] = pair_domain.e[i][j]
        moe_lo = np.diag(self.foo)
        for i, j in zip(*np.where(pair_mask_weak)):
            i, j = int(i), int(j)
            e = pair_domain.e[i][j]
            if self.kappa is None:
                data.weak_t2[i, j] = pair_domain.K[i][j] / (
                    moe_lo[i] + moe_lo[j] - (e[:, None] + e))
            else:
                delta = (e[:, None] + e) - (moe_lo[i] + moe_lo[j])
                data.weak_t2[i, j] = -pair_domain.K[i][j] * kappa_amp_factor(delta, self.kappa)
            data.weak_coeff[i, j] = pair_domain.get_u(i, j)
            data.weak_energy[i, j] = e
        data.e_semican = self._mask_pair_energy(pair_domain.epair_psv, pair_mask)
        data.e_weak = self._mask_pair_energy(pair_domain.epair_psv, pair_mask_weak)
        data.e_dist = self._e_pair['Dist pair']
        pair_data_mod.add_dist_density(self, data)
        self.pair_data = data
        self.pno_coeff = data.pno_coeff

    def _kernel_kappa(self, eris=None, with_t2=True):
        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())

        self._reset_run_state()
        self.check_sanity()
        self.dump_flags()
        if (self.thresh_coupling or 0) > 0:
            log.warn('thresh_coupling=%.1e is ignored when kappa is set.',
                     self.thresh_coupling)

        if self.chkfile:
            lib.chkfile.dump(self.chkfile, 'lo_coeff', self.lo_coeff)

        self.e_hf = self.get_e_hf()

        timer = {}
        pair_domain = self.make_pair_domain(eris=eris, timer=timer)

        cput1 = (logger.process_clock(), logger.perf_counter())
        need_t2 = bool(with_t2 or self.keep_pair_data)
        e_os, e_ss, t2, converged = solve_strong_pairs_kappa(
            self, pair_domain, self.kappa, with_t2=need_t2,
            tol=self.conv_tol, max_iter=self.max_cycle)
        e_tot = {p: e_ss[p] + e_os[p] for p in e_ss}
        e_strong = lib.tag_array(e_tot, e_corr_ss=e_ss, e_corr_os=e_os)
        self._update_pair_energy('Strong pair', e_strong)

        e_corr_sum, e_ss_sum, e_os_sum = self._sum_e_corr()
        self.e_corr = float(e_corr_sum)
        self.e_corr_ss = float(e_ss_sum)
        self.e_corr_os = float(e_os_sum)
        self.t2 = t2 if need_t2 else None
        self.converged = converged

        cput2 = log.timer('Kappa strong', *cput1)
        timer['Kappa strong'] = np.asarray(cput2) - np.asarray(cput1)
        timer['Total'] = sum(timer.values())

        log.timer(self.__class__.__name__, *cput0)
        self._timer = timer
        self._finalize(timer)
        pair_data_mod.finish_pair_data(self)
        if not with_t2 and not self.keep_pair_data:
            self.t2 = None
            return self.e_corr, None
        return self.e_corr, self.t2

    def kernel(self, eris=None, with_t2=True):
        if self.kappa is not None:
            return self._kernel_kappa(eris=eris, with_t2=with_t2)
        out = super().kernel(eris)
        pair_data_mod.finish_pair_data(self)
        if not with_t2 and not self.keep_pair_data:
            self.t2 = None
            return self.e_corr, None
        return out

    def _update_pair_energy(self, k, v, mask=None):
        v_ss = getattr(v, 'e_corr_ss', None)
        v_os = getattr(v, 'e_corr_os', None)

        if v_ss is None: v_ss = v * 0.5
        if v_os is None: v_os = v * 0.5

        self._e_pair_ss[k] = v_ss
        self._e_pair_os[k] = v_os
        self._e_pair[k] = v

    def _update_pair_mask(self, k, v):
        self._pair_mask[k] = v

    def _energy_corr_pair(self, pair_domain, t2, with_ex=True):
        e_corr_os = {}
        e_corr_ss = {}
        for i, j in pair_domain.loop_strong_pairs():
            fac = 1 if i == j else 2
            Kij = pair_domain.K[i][j]
            t2ij = t2[i, j]
            ed = einsum('ab,ab->', t2ij, Kij) * fac
            if with_ex:
                ex = einsum('ab,ba->', t2ij, Kij) * fac
            else:
                ex = 0
            e_corr_ss[i,j] = ed - ex
            e_corr_os[i,j] = ed
        e_corr_total = {p: e_corr_ss[p] + e_corr_os[p] for p in e_corr_ss}
        e_corr = lib.tag_array(e_corr_total, e_corr_ss=e_corr_ss, e_corr_os=e_corr_os)

        self._update_pair_energy('Strong pair', e_corr)
        return e_corr

    def _sum_e_corr(self):
        e_ss_sum = 0.0
        e_os_sum = 0.0
        for k in ['Strong pair', 'Weak pair', 'PNO truncation', 'Dist pair']:
            if k in self._e_pair_ss:
                e_ss_sum += sum_periodic_pair_energy(self._e_pair_ss[k], self.nlo_per_cell)
                e_os_sum += sum_periodic_pair_energy(self._e_pair_os[k], self.nlo_per_cell)
        return float(e_ss_sum + e_os_sum), float(e_ss_sum), float(e_os_sum)

    def energy_corr(self, pair_domain, t2):
        self._energy_corr_pair(pair_domain, t2, with_ex=True)
        e_corr_sum, e_ss_sum, e_os_sum = self._sum_e_corr()
        return lib.tag_array(e_corr_sum,
                               e_corr_ss=e_ss_sum,
                               e_corr_os=e_os_sum)

    def init_guess(self, pair_domain):
        t2 = {}
        moe_lo = np.diag(self.foo)
        for i, j in pair_domain.loop_strong_pairs():
            vij = pair_domain.e[i][j]
            Kij = pair_domain.K[i][j]
            d = moe_lo[i] + moe_lo[j] - (vij[:, None] + vij)
            t2[i, j] = Kij / d
        self._t2_coupling = {}
        for i, j in zip(*np.where(pair_domain.pair_mask_promoted)):
            vij = pair_domain.e[i][j]
            d = moe_lo[i] + moe_lo[j] - (vij[:, None] + vij)
            self._t2_coupling[i, j] = pair_domain.K[i][j] / d
        return t2

    def _get_residual_t2(self, t2, i, j):
        if (i, j) in t2:
            return t2[i, j]
        return self._t2_coupling.get((i, j))

    def _build_residual_plans(self, t2, pair_domain, foo_mask):
        '''Precompute the residual overlap projections and work buffers for strong pairs.'''
        foo = self.foo
        moe_lo = np.diag(foo)
        plans = {}
        pair_index = self._get_pair_index()
        osv = pair_domain.osv
        S_osv = osv.S
        w_all = pair_domain.w
        nosv = osv.nosv

        log = logger.new_logger(self)
        tol = self.thresh_coupling or 0
        src_norm = {}
        n_total = 0
        n_drop = 0
        e_drop = 0.0

        def _keep(t2key, f, tval, scale=1.0):
            nonlocal n_total, n_drop, e_drop
            n_total += 1
            if tol <= 0:
                return True
            val = src_norm.get(t2key)
            if val is None:
                val = src_norm[t2key] = float(np.linalg.norm(tval))
            est = scale * abs(f) * val
            if est >= tol:
                return True
            n_drop += 1
            e_drop += est
            return False

        strong_pairs = list(pair_domain.loop_strong_pairs())
        can_dedup = not np.iscomplexobj(foo)
        if can_dedup:
            canon_pairs, swap_map = pair_index.split_canonical_pairs(strong_pairs)
        else:
            canon_pairs, swap_map = strong_pairs, {}
        swap_to_canon = {swap: canon for canon, swap in swap_map.items()}
        pair_domain._residual_canon_pairs = canon_pairs
        pair_domain._residual_swap_map = swap_map

        def _resolve_t2_key(t2key):
            canon = swap_to_canon.get(t2key)
            if canon is not None:
                return canon, True
            return t2key, False

        k_lists = pair_domain.precompute_k_lists(foo_mask)
        meta = {}
        for i, j in canon_pairs:
            k_list = k_lists.get((i, j))
            if k_list is None:
                k_list = pair_domain.loop_k(i, j, foo_mask)
            ent = []
            if i == j:
                for k in k_list:
                    if k != i and foo_mask[k, i]:
                        f = foo[k, i]
                        tv = self._get_residual_t2(t2, i, k)
                        if tv is not None and _keep((i, k), f, tv, scale=2.0):
                            ent.append(((i, k), (i, k), f))
            else:
                for k in k_list:
                    if k != j and foo_mask[k, j]:
                        f = foo[k, j]
                        tv = self._get_residual_t2(t2, i, k)
                        if tv is not None and _keep((i, k), f, tv):
                            ent.append(((i, k), (i, k), f))
                    if k != i and foo_mask[i, k]:
                        f = foo[i, k]
                        k_ref, k_cell = pair_index.ref_cell(k)
                        j_rel = pair_index.relative_lo(j, k_cell)
                        tv = self._get_residual_t2(t2, k_ref, j_rel)
                        if tv is not None and _keep((k_ref, j_rel), f, tv):
                            ent.append(((k_ref, j_rel), (k, j), f))
            meta[(i, j)] = ent

        if tol > 0:
            log.info(
                'coupling contribution screen (%.1e): %d / %d entries dropped, '
                'dropped |F|*|T| estimate sum %.3e',
                tol, n_drop, n_total, e_drop)

        def osv_S(x, y):
            blk = S_osv[max(x, y), min(x, y)]
            if x < y:
                blk = blk.T.conj()
            if blk.shape != (nosv[x], nosv[y]):
                raise ValueError(
                    f'Missing OSV overlap block S[{x}, {y}]: '
                    f'expected {(nosv[x], nosv[y])}, got {blk.shape}')
            return blk

        H = {}

        def get_H(x, t2key, orb):
            x_ref, x_cell = pair_index.ref_cell(x)
            ko, lo = orb
            ko_rel = pair_index.relative_lo(ko, x_cell)
            lo_rel = pair_index.relative_lo(lo, x_cell)
            p, q = t2key
            swap = pair_index.swap_ref_pair(p, q)
            if swap != (p, q) and swap < (p, q) and swap[1] in w_all[swap[0]]:
                key = (x_ref, lo_rel, ko_rel)
                p, q = swap
                ko_rel, lo_rel = lo_rel, ko_rel
            else:
                key = (x_ref, ko_rel, lo_rel)
            val = H.get(key)
            if val is None:
                w = w_all[p][q]
                wt = w[:nosv[p]]
                wb = w[nosv[p]:]
                Sxk = osv_S(x_ref, ko_rel)
                val = lib.dot(Sxk, wt) if Sxk.size else None
                if wb.shape[0]:
                    Sxl = osv_S(x_ref, lo_rel)
                    if Sxl.size:
                        contrib = lib.dot(Sxl, wb)
                        val = contrib if val is None else val + contrib
                if val is None:
                    val = np.zeros((nosv[x_ref], w.shape[1]))
                H[key] = val
            return val

        max_bt_size = 0
        for (i, j), ent in meta.items():
            K = pair_domain.K[i][j]
            vij = pair_domain.e[i][j]
            denom = moe_lo[i] + moe_lo[j] - (vij[:, None] + vij)

            if not ent:
                plans[(i, j)] = {
                    'K': K,
                    'denom': denom,
                    'is_diag': i == j,
                    't2_keys': [],
                    't2_trans': [],
                }
                continue

            HI = np.hstack([get_H(i, t2key, orb) for t2key, orb, _ in ent])
            w_tgt = w_all[i][j]
            wt = w_tgt[:nosv[i]]
            wb = w_tgt[nosv[i]:]
            S_concat = lib.dot(wt.T.conj(), HI)
            if wb.shape[0]:
                HJ = np.hstack([get_H(j, t2key, orb) for t2key, orb, _ in ent])
                S_concat += lib.dot(wb.T.conj(), HJ)

            offs = np.cumsum([0] + [w_all[p][q].shape[1] for (p, q), _, _ in ent])
            S_concat_T = np.ascontiguousarray(S_concat.T.conj())
            del S_concat
            bt_size = int(offs[-1]) * K.shape[0]
            if bt_size > max_bt_size:
                max_bt_size = bt_size

            resolved = [_resolve_t2_key(t2key) for t2key, _, _ in ent]
            plans[(i, j)] = {
                'K': K,
                'denom': denom,
                'is_diag': i == j,
                'S_concat_T': S_concat_T,
                't2_keys': [k for k, _ in resolved],
                't2_trans': [tr for _, tr in resolved],
                'f_vals': np.asarray([f for _, _, f in ent], dtype=np.float64),
                'offs': offs,
            }

        H.clear()
        bt_buf = np.empty(max_bt_size, dtype=np.float64)
        for plan in plans.values():
            if plan['t2_keys']:
                plan['bt_buf'] = bt_buf

        return plans

    def _residual_prepacked(self, t2, plan):
        '''Evaluate the residual of one strong pair from its plan.'''
        t2_keys = plan['t2_keys']
        if not t2_keys:
            return plan['K'].copy()

        offs = plan['offs']
        S_T = plan['S_concat_T']
        f_vals = plan['f_vals']
        t2_trans = plan.get('t2_trans')
        is_diag = plan['is_diag']
        n_pno = plan['K'].shape[0]
        total_k = int(offs[-1])
        BT = plan['bt_buf'][:total_k * n_pno].reshape(total_k, n_pno)
        get = self._get_residual_t2

        for idx, key in enumerate(t2_keys):
            t2_val = get(t2, *key)
            if is_diag:
                t2_val = t2_val + t2_val.T
            elif not (t2_trans is not None and t2_trans[idx]):
                t2_val = t2_val.T
            a0 = int(offs[idx])
            a1 = int(offs[idx + 1])
            blk = BT[a0:a1]
            np.matmul(t2_val, S_T[a0:a1], out=blk)
            blk *= f_vals[idx]

        return plan['K'] - np.matmul(BT.T, S_T)

    def update_amp(self, t2, pair_domain):
        t2new = t2.copy()
        foo_mask = abs(self.foo) > self.thresh_foo

        if pair_domain.residual_plans is None:
            pair_domain.residual_plans = self._build_residual_plans(
                t2, pair_domain, foo_mask)

        canon_pairs = getattr(pair_domain, '_residual_canon_pairs', None)
        if canon_pairs is None:
            canon_pairs = list(pair_domain.loop_strong_pairs())
        swap_map = getattr(pair_domain, '_residual_swap_map', None) or {}

        for i, j in canon_pairs:
            plan = pair_domain.residual_plans[(i, j)]
            R = self._residual_prepacked(t2new, plan)
            R /= plan['denom']

            if self.t2_clip_max is not None:
                t2_abs = np.abs(R)
                if np.max(t2_abs) > self.t2_clip_max:
                    R = R * np.minimum(1.0, self.t2_clip_max / np.maximum(t2_abs, 1e-10))

            t2new[i, j] = R

        for pair, swap in swap_map.items():
            t2new[swap] = np.ascontiguousarray(t2new[pair].T)

        return t2new

    def _finalize(self, timer):
        from pyscf.mp.mp2 import MP2
        log = logger.new_logger(self)
        MP2._finalize(self)
        self._timer_summary(timer)

        log.info('-' * 44)
        log.info('Correlation energy breakdown')
        log.info('-' * 44)

        e_total = self.e_corr
        for k in ['Strong pair', 'Weak pair', 'PNO truncation', 'Dist pair']:
            if k in self._e_pair_ss:
                e_k = (sum_periodic_pair_energy(self._e_pair_ss[k], self.nlo_per_cell)
                       + sum_periodic_pair_energy(self._e_pair_os[k], self.nlo_per_cell))
                pct = e_k / e_total * 100 if e_total != 0 else 0
                log.info('%-15s  % 14.9f (%6.2f%%)', k, e_k, pct)

        log.info('-' * 44)
        log.info('%-15s  % 14.9f (100.00%%)', 'Total', e_total)
        log.info('-' * 44)
        log.info('')
