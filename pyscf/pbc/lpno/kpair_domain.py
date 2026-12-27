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

from functools import partial, reduce

import numpy as np
from scipy.special import erfc

from pyscf import lib
from pyscf.lib import logger

from pyscf.pbc.lpno.domain import minimum_image_vectors
from pyscf.pbc.lpno.kappa import kappa_amp_factor, kappa_damp, kappa_g
from pyscf.pbc.lpno.pno import get_pno1
from pyscf.pbc.lpno.tools import safe_eigh
from pyscf.pbc.df.ft_ao import ft_aopair_kpts
from pyscf.pbc.lno.tools import zdotCNtoR
from pyscf.pbc.lpno.kpts2supcell import get_k2s_phase
from pyscf.pbc.lpno.kref import SupercellGeometry

einsum = lib.einsum


def map_global_lo_to_ref_R(global_lo_idx, nlo_per_cell, nlo):
    """Split global_idx into (ref_lo_idx, R_cell_idx)."""
    return global_lo_idx % nlo_per_cell, global_lo_idx // nlo_per_cell


def sum_periodic_pair_energy(data, nlo_per_cell):
    """Sum reference-cell pair energies with weight 1.0 on diagonal and 0.5 off-diagonal."""
    if data is None:
        return 0.0
    if isinstance(data, dict):
        return sum(float(np.real(val)) * (1.0 if i == j else 0.5)
                   for (i, j), val in data.items())
    arr = np.asarray(data)
    if arr.ndim == 2:
        return float(np.real((arr.sum() + np.trace(arr[:, :nlo_per_cell])) * 0.5))
    return float(np.real(np.sum(arr)))


class PeriodicPairIndex:
    """Index algebra for reference-cell periodic pair storage.

    The supercell code serializes k-mesh translation cells as integers, but the
    arithmetic is multi-dimensional.  ``cell_sub[a, b]`` is the PySCF/PBC
    conservation map for cell ``a - b`` in that serialized ordering.
    """

    def __init__(self, nlo_per_cell, nlo, cell_sub):
        self.nlo_per_cell = int(nlo_per_cell)
        self.nlo = int(nlo)
        if self.nlo_per_cell <= 0 or self.nlo % self.nlo_per_cell != 0:
            raise ValueError("nlo must be a positive multiple of nlo_per_cell")
        self.ncell = self.nlo // self.nlo_per_cell
        self.cell_sub = np.asarray(cell_sub, dtype=int)
        if self.cell_sub.shape != (self.ncell, self.ncell):
            raise ValueError(
                "cell_sub shape must be (ncell, ncell), got "
                f"{self.cell_sub.shape} for ncell={self.ncell}"
            )

    def ref_cell(self, global_lo_idx):
        return map_global_lo_to_ref_R(
            global_lo_idx, self.nlo_per_cell, self.nlo)

    def validate_ref_pair_mask(self, pair_mask, label="pair",
                               require_diagonal=False):
        pair_mask = np.asarray(pair_mask)
        expected = (self.nlo_per_cell, self.nlo)
        if pair_mask.shape != expected:
            raise ValueError(
                f"{label} mask shape must be {expected}, got {pair_mask.shape}"
            )
        if pair_mask.dtype != np.bool_:
            raise ValueError(f"{label} mask must have boolean dtype")
        if require_diagonal:
            diag = np.arange(self.nlo_per_cell)
            if not np.all(pair_mask[diag, diag]):
                raise ValueError(
                    f"{label} mask must include reference-cell diagonal pairs"
                )
        return pair_mask

    def relative_cell(self, target_cell, origin_cell):
        return self.cell_sub[target_cell, origin_cell]

    def inverse_cell(self, cell_idx):
        return int(self.relative_cell(0, cell_idx))

    def relative_lo(self, global_lo_idx, origin_cell):
        lo_ref, cell_idx = self.ref_cell(global_lo_idx)
        rel_cell = self.relative_cell(cell_idx, origin_cell)
        return rel_cell * self.nlo_per_cell + lo_ref

    def swap_ref_pair(self, i_ref, j_global):
        j_ref, j_cell = self.ref_cell(j_global)
        i_rel = self.relative_lo(i_ref, j_cell)
        return j_ref, i_rel

    def symmetrize_ref_pair_mask(self, pair_mask):
        pair_mask = self.validate_ref_pair_mask(pair_mask)
        out = pair_mask.copy()
        i_refs, j_globals = np.where(pair_mask)
        if i_refs.size:
            j_refs, i_rels = self.swap_ref_pair(i_refs, j_globals)
            out[j_refs, i_rels] = True
        return out

    def shifted_ref_pair(self, i_ref, j_global, target_cell):
        j_ref, j_cell = self.ref_cell(j_global)
        i_shifted = i_ref + target_cell * self.nlo_per_cell
        j_shifted_cell = self.relative_cell(j_cell, self.inverse_cell(target_cell))
        j_shifted = j_shifted_cell * self.nlo_per_cell + j_ref
        return i_shifted, j_shifted

    def expand_ref_pair_mask(self, pair_mask):
        pair_mask = self.validate_ref_pair_mask(pair_mask)

        pair_mask_full = np.zeros((self.nlo, self.nlo), dtype=bool)
        i_refs, j_globals = np.where(pair_mask)
        for target_cell in range(self.ncell):
            i_shifted, j_shifted = self.shifted_ref_pair(
                i_refs, j_globals, target_cell)
            pair_mask_full[np.maximum(i_shifted, j_shifted),
                           np.minimum(i_shifted, j_shifted)] = True
        np.fill_diagonal(pair_mask_full, True)
        return pair_mask_full

    def split_canonical_pairs(self, pairs):
        pair_list = [(int(i), int(j)) for i, j in pairs]
        pair_set = set(pair_list)
        canon = []
        swap_map = {}
        for i, j in pair_list:
            swap = self.swap_ref_pair(i, j)
            if swap < (i, j) and swap in pair_set:
                continue
            canon.append((i, j))
            if swap != (i, j) and swap in pair_set:
                swap_map[(i, j)] = swap
        return canon, swap_map


def _can_dedup_osv(osv, pair_index):
    return pair_index is not None and (
        getattr(osv, "_pair_index", None) is not None or hasattr(osv, "pao")
    )


def _swap_psv_rows(w, ni):
    return np.ascontiguousarray(np.vstack((w[ni:], w[:ni])))


def _transpose_block(a):
    return np.ascontiguousarray(a.T.conj() if np.iscomplexobj(a) else a.T)


_EMPTY_2D = np.zeros((0, 0), dtype=np.float64)


def collapse_pair_mask_to_ref(pair_index, pair_mask):
    """Collapse a full ``(nlo, nlo)`` or ref ``(npc, nlo)`` mask into a symmetric ref mask."""
    npc = pair_index.nlo_per_cell
    nlo = pair_index.nlo
    if pair_mask is None:
        return np.ones((npc, nlo), dtype=bool)
    mask = np.asarray(pair_mask, dtype=bool)
    if mask.shape == (npc, nlo):
        ref_mask = mask.copy()
        for i in range(npc):
            ref_mask[i, i] = True
        return pair_index.symmetrize_ref_pair_mask(ref_mask)
    if mask.shape != (nlo, nlo):
        raise ValueError(
            f"pair_mask shape must be {(nlo, nlo)} or {(npc, nlo)}, got {mask.shape}"
        )
    ref_mask = np.zeros((npc, nlo), dtype=bool)
    for i in range(npc):
        ref_mask[i, i] = True
    xs, ys = np.where(mask)
    if xs.size:
        x_refs, x_cells = pair_index.ref_cell(xs)
        y_rels = pair_index.relative_lo(ys, x_cells)
        ref_mask[x_refs, y_rels] = True
        y_refs, y_cells = pair_index.ref_cell(ys)
        x_rels = pair_index.relative_lo(xs, y_cells)
        ref_mask[y_refs, x_rels] = True
    return ref_mask


class BlockToeplitzOSVTable:
    """Reference-cell-only periodic OSV overlap or Fock table with O(N_k) storage.

    Stores only reference-cell blocks ``(i_ref, j_global)`` and serves any
    global lookup ``table[x, y]`` by shifting ``(x, y)`` by ``-R_x`` into the
    reference cell. Swap partners share underlying storage via transpose views
    for real blocks. Masked-out blocks return a ``(0, 0)`` array so callers
    can still detect missing overlap blocks.
    """

    def __init__(self, pair_index, nosv):
        self.pair_index = pair_index
        self.nlo_per_cell = pair_index.nlo_per_cell
        self.nocc = pair_index.nlo
        self.nosv = list(nosv)
        self._blocks = [{} for _ in range(self.nlo_per_cell)]

    def set_ref_block(self, i_ref, j_global, block):
        i_ref = int(i_ref)
        j_global = int(j_global)
        self._blocks[i_ref][j_global] = block
        j_ref, i_rel = self.pair_index.swap_ref_pair(i_ref, j_global)
        if (j_ref, i_rel) != (i_ref, j_global):
            swap_blk = block.T.conj() if np.iscomplexobj(block) else block.T
            self._blocks[j_ref][i_rel] = swap_blk

    def has_ref_block(self, i_ref, j_global):
        return int(j_global) in self._blocks[int(i_ref)]

    def __getitem__(self, idx):
        x, y = idx
        x_ref, x_cell = self.pair_index.ref_cell(int(x))
        y_rel = self.pair_index.relative_lo(int(y), x_cell)
        blk = self._blocks[x_ref].get(y_rel)
        return _EMPTY_2D if blk is None else blk


def _get_periodic_pair_index(owner):
    pair_index = getattr(owner, "pair_index", None)
    if pair_index is None:
        pair_index = PeriodicPairIndex(
            owner.nlo_per_cell, owner.nlo, owner.cell_sub)
        owner.pair_index = pair_index
    return pair_index


def residual_ovlp_mask(pair_index, foo, thresh_foo, target_mask, source_mask,
                       pair_mask_full):
    """Extend lower-triangle ``pair_mask_full`` with OSV overlaps needed by residuals.

    For every target pair ``(i, j)`` in ``target_mask``, residual couplings
    ``F[k, j] * T[i, k]`` (with ``(i, k)`` in ``source_mask``) need ``S[k, j]``,
    and ``F[i, k] * T[k_ref, j_shifted]`` (with ``(k_ref, j_shifted)`` in
    ``source_mask``) need ``S[i, k]``.
    """
    ovlp_mask = pair_mask_full.copy()
    if np.all(source_mask):
        return ovlp_mask
    foo_mask = np.abs(foo) > thresh_foo
    near_i, near_j = np.where(target_mask)
    for i, j in zip(near_i, near_j):
        i, j = int(i), int(j)
        for k in np.where(foo_mask[:, j] & source_mask[i, :])[0]:
            k = int(k)
            if k != j:
                ovlp_mask[max(k, j), min(k, j)] = True
        for k in np.where(foo_mask[i, :])[0]:
            k = int(k)
            if k == i:
                continue
            k_ref, k_cell = pair_index.ref_cell(k)
            j_shifted = pair_index.relative_lo(j, k_cell)
            if source_mask[k_ref, j_shifted]:
                ovlp_mask[max(i, k), min(i, k)] = True
    return ovlp_mask


def get_kdosv_eris(
    osv, eris, near_list, with_K=True, with_J=True, pair_index=None
):
    """Calculate dOSV-type ERIs for cell 0 and other cells, treating every pair as interacting.
        K[i,j,R_rel](a_i, b_j) = (i a_i | j b_j)
        J[i,j,R_rel](a_i, b_j) = (j a_i | i b_j)

    Args:
        with_K, with_J:
            If False, return None for K or J.

    Returns:
        K, J
    """
    if not (with_J or with_K):
        return None, None

    if _can_dedup_osv(osv, pair_index):
        work_list, swap_map = pair_index.split_canonical_pairs(near_list)
    else:
        work_list, swap_map = list(near_list), {}

    nosv = osv.nosv
    J = {} if with_J else None
    K = {} if with_K else None
    self_proj = {}

    def get_self_proj(orb):
        val = self_proj.get(orb)
        if val is None:
            vR, vI = eris.get_occ_blk(orb, orb + 1)
            uT = osv.u[orb].T.conj()
            val = (lib.dot(uT, vR[0]), lib.dot(uT, vI[0]))
            self_proj[orb] = val
        return val

    for i, j in work_list:
        iALR, iALI = get_self_proj(i)

        if j == i:
            Kii = np.empty((nosv[i], nosv[i]))
            zdotCNtoR(iALR, iALI, iALR.T, iALI.T, cR=Kii)
            if with_K:
                K[i, j] = Kii
            if with_J:
                J[i, j] = Kii
            continue

        if with_K:
            jBLR, jBLI = get_self_proj(j)
            K[i, j] = np.empty((nosv[i], nosv[j]))
            zdotCNtoR(iALR, iALI, jBLR.T, jBLI.T, cR=K[i, j])
        if with_J:
            ivLR, ivLI = eris.get_occ_blk(i, i + 1)
            ivLR, ivLI = ivLR[0], ivLI[0]
            jvLR, jvLI = eris.get_occ_blk(j, j + 1)
            jvLR, jvLI = jvLR[0], jvLI[0]
            jALR = lib.dot(osv.u[i].T.conj(), jvLR)
            jALI = lib.dot(osv.u[i].T.conj(), jvLI)
            iBLR = lib.dot(osv.u[j].T.conj(), ivLR)
            iBLI = lib.dot(osv.u[j].T.conj(), ivLI)
            J[i, j] = np.empty((nosv[i], nosv[j]))
            zdotCNtoR(jALR, jALI, iBLR.T, iBLI.T, cR=J[i, j])

    for (i, j), swap in swap_map.items():
        if with_K:
            K[swap] = _transpose_block(K[i, j])
        if with_J:
            J[swap] = _transpose_block(J[i, j])
    return K, J


class PSVPairCollector:
    """Collect the PSV or PNO data of the reference-cell pairs as they are built.

    A pair is weak if its PSV energy is below ``thresh_weakpair`` and its swap
    partner is not strong. A weak pair whose partner is still to come is held,
    and is compressed if the partner turns out to be strong.
    """

    def __init__(self, osv, pair_mask, occ_energy, pno_param, nlo_per_cell, nlo,
                 thresh_weakpair, with_ex_ene, keep_weak_domains, kappa, pair_index):
        self.osv = osv
        self.pair_mask = pair_mask
        self.occ_energy = occ_energy
        self.pno_param = pno_param
        self.thresh_weakpair = thresh_weakpair
        self.with_ex_ene = with_ex_ene
        self.keep_weak_domains = keep_weak_domains
        self.kappa = kappa
        self.pair_index = pair_index

        self.strong_pair_mask = np.zeros((nlo_per_cell, nlo), dtype=bool)
        self.es = [{} for _ in range(nlo_per_cell)]
        self.ws = [{} for _ in range(nlo_per_cell)]
        self.Ks = [{} for _ in range(nlo_per_cell)]
        self.epair_psv_ss = np.zeros((nlo_per_cell, nlo))
        self.epair_psv_os = np.zeros((nlo_per_cell, nlo))
        self.epair_pno_ss = np.zeros((nlo_per_cell, nlo))
        self.epair_pno_os = np.zeros((nlo_per_cell, nlo))
        self.deferred_weak = {}

    def add_uncompressed_diagonal(self, i, K):
        self.es[i][i] = self.osv.e[i]
        self.ws[i][i] = np.eye(self.osv.u[i].shape[1])
        self.Ks[i][i] = K
        self.strong_pair_mask[i, i] = True

    def compress_strong(self, i, j, fac, epsv, wpsv, Kpsv, t2psv, k_pno_in,
                        eij_psv_os, eij_psv_ss, swap_partner=None):
        self.strong_pair_mask[i, j] = True
        if swap_partner is not None:
            self.strong_pair_mask[swap_partner] = True
        ni = self.osv.nosv[i]
        if self.pno_param is None:
            self.es[i][j], self.ws[i][j], self.Ks[i][j] = epsv, wpsv, Kpsv
            if swap_partner is not None:
                self.es[swap_partner[0]][swap_partner[1]] = epsv.copy()
                self.ws[swap_partner[0]][swap_partner[1]] = _swap_psv_rows(wpsv, ni)
                self.Ks[swap_partner[0]][swap_partner[1]] = _transpose_block(Kpsv)
            return

        occ_energy = self.occ_energy
        epno, upno = get_pno1(k_pno_in, t2psv, epsv, ieqj=(i == j), **self.pno_param)

        wpno = lib.dot(wpsv, upno)
        Kpno = reduce(lib.dot, (upno.T.conj(), Kpsv, upno))

        if self.kappa is None:
            Tpno = Kpno / (
                occ_energy[i] + occ_energy[j] - (epno[:, None] + epno)
            )
            ed_pno = einsum("ab,ab->", Tpno, Kpno).real
            ex_pno = -einsum("ab,ba->", Tpno, Kpno).real if self.with_ex_ene else 0
        else:
            delta_pno = (epno[:, None] + epno) - (occ_energy[i] + occ_energy[j])
            w_pno = kappa_g(delta_pno, self.kappa)
            ed_pno = -einsum("ab,ab,ab->", Kpno, Kpno, w_pno).real
            ex_pno = (einsum("ab,ba,ab->", Kpno, Kpno, w_pno).real
                      if self.with_ex_ene else 0)
        eij_pno_os = ed_pno * fac
        eij_pno_ss = (ed_pno + ex_pno) * fac

        self.epair_pno_os[i, j] = eij_psv_os - eij_pno_os
        self.epair_pno_ss[i, j] = eij_psv_ss - eij_pno_ss

        self.es[i][j], self.ws[i][j], self.Ks[i][j] = epno, wpno, Kpno
        if swap_partner is not None:
            self.es[swap_partner[0]][swap_partner[1]] = epno.copy()
            self.ws[swap_partner[0]][swap_partner[1]] = _swap_psv_rows(wpno, ni)
            self.Ks[swap_partner[0]][swap_partner[1]] = _transpose_block(Kpno)
            self.epair_pno_os[swap_partner] = self.epair_pno_os[i, j]
            self.epair_pno_ss[swap_partner] = self.epair_pno_ss[i, j]

    def finish_pair(self, i, j, fac, epsv, wpsv, Kpsv, swap_partner=None):
        occ_energy = self.occ_energy
        if self.kappa is None:
            t2psv = Kpsv / (occ_energy[i] + occ_energy[j] - (epsv[:, None] + epsv))
            ed = einsum("ab,ab->", t2psv, Kpsv).real
            ex = -einsum("ab,ba->", t2psv, Kpsv).real if self.with_ex_ene else 0
            k_pno_in = Kpsv
        else:
            delta_psv = (epsv[:, None] + epsv) - (occ_energy[i] + occ_energy[j])
            t2psv = -Kpsv * kappa_amp_factor(delta_psv, self.kappa)
            w_psv = kappa_g(delta_psv, self.kappa)
            ed = -einsum("ab,ab,ab->", Kpsv, Kpsv, w_psv).real
            ex = (einsum("ab,ba,ab->", Kpsv, Kpsv, w_psv).real
                  if self.with_ex_ene else 0)
            k_pno_in = Kpsv * kappa_damp(delta_psv, self.kappa)
        eij_psv_os = ed * fac
        eij_psv_ss = (ed + ex) * fac
        eij_psv = eij_psv_os + eij_psv_ss
        self.epair_psv_os[i, j] = eij_psv_os
        self.epair_psv_ss[i, j] = eij_psv_ss

        es, ws, Ks = self.es, self.ws, self.Ks
        if swap_partner is not None:
            self.epair_psv_os[swap_partner] = eij_psv_os
            self.epair_psv_ss[swap_partner] = eij_psv_ss
            if abs(eij_psv) < self.thresh_weakpair:
                self.strong_pair_mask[i, j] = False
                self.strong_pair_mask[swap_partner] = False
                if self.keep_weak_domains:
                    ni = self.osv.nosv[i]
                    es[i][j], ws[i][j], Ks[i][j] = epsv, wpsv, Kpsv
                    es[swap_partner[0]][swap_partner[1]] = epsv.copy()
                    ws[swap_partner[0]][swap_partner[1]] = _swap_psv_rows(wpsv, ni)
                    Ks[swap_partner[0]][swap_partner[1]] = _transpose_block(Kpsv)
                return
            self.compress_strong(
                i, j, fac, epsv, wpsv, Kpsv, t2psv, k_pno_in,
                eij_psv_os, eij_psv_ss, swap_partner=swap_partner)
            return

        deferred_weak = self.deferred_weak
        pair_index = self.pair_index
        swap = pair_index.swap_ref_pair(i, j) if pair_index is not None else None
        partner_strong = swap is not None and bool(self.strong_pair_mask[swap])
        if abs(eij_psv) < self.thresh_weakpair and not partner_strong:
            self.strong_pair_mask[i, j] = False
            if swap is not None and swap in deferred_weak:
                rec = deferred_weak.pop(swap)
                if self.keep_weak_domains:
                    es[swap[0]][swap[1]], ws[swap[0]][swap[1]], Ks[swap[0]][swap[1]] = (
                        rec[1], rec[2], rec[3])
                    es[i][j], ws[i][j], Ks[i][j] = epsv, wpsv, Kpsv
            elif swap is not None and swap != (i, j) and self.pair_mask[swap]:
                deferred_weak[(i, j)] = (
                    fac, epsv, wpsv, Kpsv, t2psv, k_pno_in, eij_psv_os, eij_psv_ss)
            elif self.keep_weak_domains:
                es[i][j], ws[i][j], Ks[i][j] = epsv, wpsv, Kpsv
            return

        self.compress_strong(
            i, j, fac, epsv, wpsv, Kpsv, t2psv, k_pno_in, eij_psv_os, eij_psv_ss)
        if swap is not None and swap in deferred_weak:
            rec = deferred_weak.pop(swap)
            self.compress_strong(swap[0], swap[1], *rec)

    def results(self):
        """Return ``(strong_pair_mask, es, ws, Ks, epair_psv, epair_pno)``."""
        if self.keep_weak_domains:
            for (i, j), rec in self.deferred_weak.items():
                self.es[i][j], self.ws[i][j], self.Ks[i][j] = rec[1], rec[2], rec[3]
        self.deferred_weak.clear()

        epair_psv = lib.tag_array(
            self.epair_psv_ss + self.epair_psv_os,
            e_corr_ss=self.epair_psv_ss,
            e_corr_os=self.epair_psv_os,
        )
        epair_pno = lib.tag_array(
            self.epair_pno_ss + self.epair_pno_os,
            e_corr_ss=self.epair_pno_ss,
            e_corr_os=self.epair_pno_os,
        )
        return self.strong_pair_mask, self.es, self.ws, self.Ks, epair_psv, epair_pno


def get_kpsv_eri(
    osv,
    eris,
    pair_mask,
    occ_energy,
    vir_energy,
    pno_param=None,
    nlo_per_cell=None,
    nlo=None,
    thresh_psv_lindep=1e-6,
    thresh_weakpair=0,
    with_ex_ene=True,
    compress_diagpair=False,
    keep_weak_domains=False,
    kappa=None,
    pair_index=None,
):
    """
    Calculate PSV/PNO ERIs for k-point calculations by looping over reference
    cell orbitals `i` and all supercell orbitals `j`.
    """
    can_dedup = _can_dedup_osv(osv, pair_index)
    nosv = osv.nosv
    pairs = PSVPairCollector(
        osv, pair_mask, occ_energy, pno_param, nlo_per_cell, nlo,
        thresh_weakpair, with_ex_ene, keep_weak_domains, kappa, pair_index)

    for i in range(nlo_per_cell):
        ivLR, ivLI = eris.get_occ_blk(i, i + 1)
        ivLR, ivLI = ivLR[0], ivLI[0]

        pair_data = []
        for j in range(nlo):
            if not pair_mask[i, j]:
                continue
            fac = 1 if i == j else 2

            if i == j and not compress_diagpair:
                iALR = lib.dot(osv.u[i].T.conj(), ivLR)
                iALI = lib.dot(osv.u[i].T.conj(), ivLI)
                Kii = np.empty((nosv[i], nosv[i]))
                zdotCNtoR(iALR, iALI, iALR.T, iALI.T, cR=Kii)
                pairs.add_uncompressed_diagonal(i, Kii)
                continue

            swap_partner = None
            if can_dedup:
                swap = pair_index.swap_ref_pair(i, j)
                if swap < (i, j) and pair_mask[swap]:
                    continue
                if swap != (i, j) and pair_mask[swap]:
                    swap_partner = swap

            s = np.eye(nosv[i] + nosv[j])
            s_ij = osv.S[max(i, j), min(i, j)]
            if i > j:
                s[: nosv[i], nosv[i] :] = s_ij
                s[nosv[i] :, : nosv[i]] = s_ij.T.conj()
            else:
                s[: nosv[i], nosv[i] :] = s_ij.T.conj()
                s[nosv[i] :, : nosv[i]] = s_ij
            f = np.diag(np.hstack((osv.e[i], osv.e[j])))
            f_ij = osv.F[max(i, j), min(i, j)]
            if i > j:
                f[: nosv[i], nosv[i] :] = f_ij
                f[nosv[i] :, : nosv[i]] = f_ij.T.conj()
            else:
                f[: nosv[i], nosv[i] :] = f_ij.T.conj()
                f[nosv[i] :, : nosv[i]] = f_ij

            epsv, wpsv = safe_eigh(f, s, lindep_thr=thresh_psv_lindep)
            pair_data.append((j, fac, epsv, wpsv, swap_partner))

        for j, fac, epsv, wpsv, swap_partner in pair_data:
            ni = nosv[i]
            upsv = lib.dot(osv.u[i], wpsv[:ni]) + lib.dot(osv.u[j], wpsv[ni:])
            iALR = lib.dot(upsv.T.conj(), ivLR)
            iALI = lib.dot(upsv.T.conj(), ivLI)
            jvLR, jvLI = eris.get_occ_blk(j, j + 1)
            jvLR, jvLI = jvLR[0], jvLI[0]
            jBLR = lib.dot(upsv.T.conj(), jvLR)
            jBLI = lib.dot(upsv.T.conj(), jvLI)
            Kpsv = np.empty((iALR.shape[0], jBLR.shape[0]))
            zdotCNtoR(iALR, iALI, jBLR.T, jBLI.T, cR=Kpsv)
            pairs.finish_pair(i, j, fac, epsv, wpsv, Kpsv, swap_partner=swap_partner)

    return pairs.results()


MIN_DIPOLE_DISTANCE = 1.0


def _lattice_points(lattice, radius):
    """Lattice vectors no longer than ``radius``."""
    nmax = (radius * np.linalg.norm(np.linalg.inv(lattice), axis=0) + 1e-9).astype(int)
    points = lib.cartesian_prod([np.arange(-n, n+1) for n in nmax]) @ lattice
    return points[np.linalg.norm(points, axis=1) <= radius]


def _ewald_sums(lattice, rmax, precision=1e-16):
    """Ewald ``(eta, Ls, Gv, vol)`` for the dipole tensor at distances up to ``rmax``.

    ``eta`` gives the real-space and reciprocal sums the same number of terms.
    Both tails beyond ``s / eta`` and ``2 * s * eta`` are then about
    ``(16 / pi) * s * eta**3 * exp(-s**2)``, which is kept below ``precision``.
    """
    vol = abs(np.linalg.det(lattice))
    eta = np.sqrt(np.pi) / vol**(1./3)
    s = 1.0
    while 16 / np.pi * s * eta**3 * np.exp(-s**2) > precision:
        s += 0.1
    Ls = _lattice_points(lattice, s / eta + rmax)
    Gv = _lattice_points(2 * np.pi * np.linalg.inv(lattice).T, 2 * s * eta)
    return eta, Ls, Gv, vol


def _ewald_dipole_tensor(R, eta, Ls, Gv, vol):
    """Build the Ewald-summed dipole-dipole interaction tensor T_αβ(R).

    T(R) = T_real(R) + T_recip(R), where:
      T_real_αβ = Σ_L [ A(|R+L|) δ_αβ - B(|R+L|) (R+L)_α(R+L)_β / |R+L|² ]
      T_recip_αβ = (4π/Ω) Σ_{G≠0} (G_α G_β / G²) exp(-G²/4η²) cos(G·R)

    with A(r) = erfc(ηr)/r³ + 2η/√π exp(-η²r²)/r²
         B(r) = 3 erfc(ηr)/r³ + 2η/√π (3+2η²r²) exp(-η²r²)/r²

    R must not be a lattice vector. The trace of T(R) is then -4π/Ω.
    """
    d = R + Ls
    r = np.linalg.norm(d, axis=1)
    x2 = (eta * r)**2
    gauss = 2.0 * eta / np.sqrt(np.pi) * np.exp(-x2) / r**2
    coulomb = erfc(eta * r) / r**3
    b = (3.0 * coulomb + gauss * (3.0 + 2.0 * x2)) / r**2
    T = np.eye(3) * np.sum(coulomb + gauss) - lib.dot(d.T * b, d)

    G2 = np.sum(Gv * Gv, axis=1)
    G = Gv[G2 > 1e-20]
    G2 = G2[G2 > 1e-20]
    w = 4.0 * np.pi / vol * np.exp(-G2 / (4.0 * eta**2)) * np.cos(G @ R) / G2
    return T + lib.dot(G.T * w, G)


def _molecular_dipole_tensor(R):
    r = np.linalg.norm(R)
    return (np.eye(3) - 3.0 * np.outer(R, R) / r**2) / r**3


def _position_waves(lattice, tol=1e-6):
    """Shortest reciprocal vectors, one of each pair ``b`` and ``-b``, that span the space.

    Vectors of equal length are kept together, which preserves the symmetry of
    the lattice. Longer vectors in the span of shorter ones are left out.

    Returns:
        index : (nb, 3) int ndarray of coordinates in the reciprocal basis
        b : (nb, 3) ndarray
    """
    recip = 2 * np.pi * np.linalg.inv(lattice).T
    b = _lattice_points(recip, np.linalg.norm(recip, axis=1).max() * (1 + tol))
    index = np.rint(b @ np.linalg.inv(recip)).astype(int)
    lead = index[np.arange(len(index)), np.argmax(index != 0, axis=1)]
    b, index = b[lead > 0], index[lead > 0]
    length = np.linalg.norm(b, axis=1)
    keep = np.zeros(len(b), dtype=bool)
    while np.linalg.matrix_rank(b[keep], tol=tol) < 3:
        span = np.linalg.pinv(b[keep]) @ b[keep]
        outside = np.linalg.norm(b - b @ span, axis=1) > tol
        shortest = length[outside].min()
        keep |= outside & (length < shortest * (1 + tol))
    return index[keep], b[keep]


def lo_centered_dipoles(cell, kmesh, lo_coeff, nlo_per_cell, max_cycle=100):
    """Centers of the reference-cell LOs and their dipole integrals with the supercell AOs.

    The position operator is not periodic. It is replaced by a periodic one
    that equals ``r - center`` near the LO. With ``b`` the shortest reciprocal
    vectors of the supercell and ``x = b.(r - center)``, each ``x`` is expanded as

        x = 8/5 sin x - 2/5 sin 2x + 8/105 sin 3x - 1/140 sin 4x + O(x^9),

    and ``r - center`` is the least-squares solution of ``b.(r - center) = x``.
    No periodic image has to be chosen for any AO. The center is the point at
    which the expectation value of the operator vanishes.

    The LOs of other cells are translated copies, so their centers differ from
    these by lattice vectors and their transition dipoles are the same.

    Returns:
        centers : (nlo_per_cell, 3) ndarray
        rows : (nlo_per_cell, 3, nao_sc) ndarray of ``<LO| r - center |AO>``
    """
    geometry = SupercellGeometry(cell, kmesh)
    ncell, nao = geometry.ncell, cell.nao_nr()
    kpts = cell.make_kpts(geometry.kmesh, wrap_around=False, with_gamma_point=True)
    phase = get_k2s_phase(cell, kpts, geometry.kmesh)
    lo_ref = np.asarray(lo_coeff)[:, :nlo_per_cell].reshape(ncell, nao, nlo_per_cell)
    lo_k = einsum("Rk,Rpi->kpi", phase.conj(), lo_ref)

    k_index = lib.cartesian_prod([np.arange(n) for n in geometry.kmesh])
    index, b = _position_waves(geometry.a)
    weights = np.array((8/5, -2/5, 8/105, -1/140))
    order = np.arange(1, len(weights) + 1)
    waves = np.empty((nlo_per_cell, len(b), len(order), ncell, nao), dtype=np.complex128)
    for m, n in np.ndindex(len(b), len(order)):
        bra = np.ravel_multi_index((k_index - order[n] * index[m]).T, geometry.kmesh,
                                   mode='wrap')
        pair_k = np.asarray(ft_aopair_kpts(cell, np.zeros((1, 3)), q=order[n] * b[m],
                                           kptjs=kpts)).reshape(ncell, nao, nao)
        rows_k = einsum("kpi,kpq->kiq", lo_k[bra].conj(), pair_k)
        waves[:, m, n] = einsum("Sk,kiq->iSq", phase.conj(), rows_k)

    to_position = np.linalg.pinv(b)

    def displacement(waves_i, center):
        shifted = np.exp(1j * np.outer(b @ center, order)) * weights
        return -to_position @ einsum("mn,mn...->m...", shifted, waves_i).imag.reshape(len(b), -1)

    s_k = np.asarray(cell.pbc_intor("int1e_ovlp", kpts=kpts))
    s_lo = einsum("Rk,kpq,kqi->Rpi", phase, s_k, lo_k).real
    ao_atom = np.concatenate([np.full(p1 - p0, ia) for ia, (p0, p1)
                              in enumerate(cell.aoslice_by_atom()[:, 2:])])
    expectation = einsum("imnRp,Rpi->imn", waves, lo_ref)
    centers = np.empty((nlo_per_cell, 3))
    rows = np.empty((nlo_per_cell, 3, ncell * nao))
    for i in range(nlo_per_cell):
        cell_id, ao = np.unravel_index(np.argmax(abs(lo_ref * s_lo)[:, :, i]), (ncell, nao))
        center = cell.atom_coord(ao_atom[ao]) + geometry.translations[cell_id]
        for _ in range(max_cycle):
            step = displacement(expectation[i], center)[:, 0]
            center = center + step
            if np.linalg.norm(step) < 1e-10:
                break
        centers[i] = center
        rows[i] = displacement(waves[i], center)
    return centers, rows


def pair_dipole_energies(mp, osv, on_dist=None):
    """Dipole-model pair energies of the pairs (i, j), i in the reference cell.

    Each pair has dipole-model amplitudes ``t = v / denom`` in the OSVs of i
    and j, where ``v`` is the dipole approximation of (ia|jb). Its energy is
    ``4 * sum(t * v)``. With ``mp.kappa``, ``v`` is multiplied by
    ``1 - exp(kappa * denom)``. ``mp.dipole_mode`` selects the interaction
    tensor: 'ewald' sums it over the supercell lattice, which matches the
    Coulomb kernel of 3D density fitting, and 'molecular' uses the closest
    image only.

    Pairs with centers closer than ``MIN_DIPOLE_DISTANCE`` Bohr have no valid
    dipole expansion. They are always near, and their energy is left at zero.
    A pair and its swap partner are evaluated once. ``on_dist`` is called as
    ``on_dist(i, j, t, v, denom)`` for every distant pair, both orders included.

    Returns:
        epair : (nlo_per_cell, nlo) ndarray
        Rpair : (nlo_per_cell, nlo) ndarray of minimum-image distances in Bohr
        near_mask : (nlo_per_cell, nlo) bool ndarray
    """
    if mp.dipole_mode not in ('ewald', 'molecular', 'direct'):
        raise ValueError(f"unknown dipole_mode {mp.dipole_mode!r}; "
                         "choose 'ewald' or 'molecular'")
    pair_index = mp._get_pair_index()
    npc, nlo = pair_index.nlo_per_cell, pair_index.nlo
    kappa = getattr(mp, 'kappa', None)
    moe_lo = np.diag(mp.foo)
    geometry = SupercellGeometry(mp._kscf.cell, mp.kmesh)
    centers, rows = lo_centered_dipoles(mp._kscf.cell, mp.kmesh, mp.lo_coeff, npc)
    dipoles = [osv.project_ao_rows(i, rows[i]) for i in range(npc)]

    all_centers = (geometry.translations[:, None] + centers).reshape(nlo, 3)
    Rvecpair = minimum_image_vectors(centers[:, None] - all_centers, geometry.a)
    Rpair = np.linalg.norm(Rvecpair, axis=-1)
    near_mask = pair_index.symmetrize_ref_pair_mask(Rpair < MIN_DIPOLE_DISTANCE)
    epair = np.zeros_like(Rpair)

    if mp.dipole_mode == 'ewald':
        ewald = _ewald_sums(geometry.a, Rpair.max())
        tensor = partial(_ewald_dipole_tensor, eta=ewald[0], Ls=ewald[1], Gv=ewald[2],
                         vol=ewald[3])
    else:
        tensor = _molecular_dipole_tensor

    for i, j in zip(*np.where(~near_mask)):
        swap = pair_index.swap_ref_pair(i, j)
        if swap < (i, j):
            continue
        j_ref = j % npc
        v = reduce(lib.dot, (dipoles[i].T, tensor(Rvecpair[i, j]), dipoles[j_ref]))
        denom = moe_lo[i] + moe_lo[j] - (osv.e[i][:, None] + osv.e[j_ref])
        if kappa is None:
            t = v / denom
        else:
            t = -v * kappa_amp_factor(-denom, kappa)
            v = v * kappa_damp(-denom, kappa)
        epair[i, j] = epair[swap] = 4 * np.sum(t * v)
        if abs(epair[i, j]) > mp.thresh_distpair:
            near_mask[i, j] = near_mask[swap] = True
        elif on_dist is not None:
            on_dist(i, j, t, v, denom)
            if swap != (i, j):
                on_dist(*swap, t.T, v.T, denom.T)
    return epair, Rpair, near_mask


def screen_pairs(mp, osv):
    """Near-pair mask and the dipole-model energies of the distant pairs.

    Every pair is near if ``mp.thresh_distpair`` is None or not positive. With
    ``mp.keep_pair_data``, ``mp._dist_density`` collects the density of the
    distant pairs.
    """
    log = logger.new_logger(mp)
    pair_index = mp._get_pair_index()
    shape = (pair_index.nlo_per_cell, pair_index.nlo)
    mp._dist_density = None
    if mp.thresh_distpair is None or mp.thresh_distpair <= 0:
        epair, near_mask = np.zeros(shape), np.ones(shape, dtype=bool)
    else:
        mp._dist_density = make_dist_density(mp, osv)
        epair, Rpair, near_mask = pair_dipole_energies(mp, osv, mp._dist_density)
        if mp.chkfile:
            lib.chkfile.dump(mp.chkfile, 'pair/mask_near', near_mask)
            lib.chkfile.dump(mp.chkfile, 'pair/Edist', epair)
            lib.chkfile.dump(mp.chkfile, 'pair/R', Rpair)

    epair = epair * ~near_mask
    ndist = np.count_nonzero(~near_mask)
    log.info('Pair prescreen (%s, thresh=%s): %d Near | %d Dist | %d Total pairs',
             mp.dipole_mode, mp.thresh_distpair, near_mask.size - ndist, ndist, near_mask.size)
    if ndist:
        log.info('Dist-pair energy estimate (dipole approx): %.9f Ha',
                 sum_periodic_pair_energy(epair, pair_index.nlo_per_cell))
    return near_mask, lib.tag_array(epair, e_corr_ss=epair * 0.5, e_corr_os=epair * 0.5)


class DistantPairDensity:
    """Unrelaxed density of the dipole-model amplitudes of the distant pairs.

    :func:`pair_dipole_energies` gives each distant pair (i, j) the amplitudes
    ``t = v / denom`` in the OSVs of i and j. They are the stationary point
    of the Hylleraas functional

        J = 4 sum(t * v) - 2 sum(t**2 * denom)

    of Pinski and Neese, J. Chem. Phys. 150, 164102 (2019), Eq. (13): it has
    no exchange integrals, and its Fock terms are the orbital energies of the
    two LOs and the OSVs. At the stationary point J is half the pair energy
    ``4 * sum(t * v)``. The derivative of J with
    respect to the Fock matrix is the unrelaxed prescreening density, Eqs.
    (31) and (32). It has no exchange part, and its occupied block is
    diagonal in the LOs.

    With kappa regularization, ``v`` and ``t`` hold the damped interaction and
    amplitudes. J is still half the pair energy, but the density is that of the
    amplitudes. It leaves out the derivative of the damping factor.

    Call the object as the ``on_dist`` argument of :func:`pair_dipole_energies`.
    It adds the density of each pair as it goes, so it never stores amplitudes.

    Args:
        coeff : function j -> (nvir_sc, nosv) OSV coefficients of LO j over
            the supercell canonical virtual orbitals.

    Attributes:
        energy : (nlo_per_cell, nlo) ndarray
            Twice the value of J of each pair, which is its dipole-model energy.
        occ : (nlo,) ndarray
            ``occ[j]`` is the sum over pairs (i, j) of ``2 * sum(t * (S_i t S_j))``,
            with S the overlap of the OSVs. This is the diagonal of the
            occupied density up to the factor of -nkpts.
    """

    def __init__(self, coeff, nlo_per_cell, nlo):
        self.coeff = coeff
        self.energy = np.zeros((nlo_per_cell, nlo))
        self.occ = np.zeros(nlo)
        self.npair = 0
        self._gram = {}
        self._tt = {}

    def _get_gram(self, j):
        gram = self._gram.get(j)
        if gram is None:
            c = self.coeff(j)
            gram = self._gram[j] = lib.dot(c.T, c)
        return gram

    def __call__(self, i, j, t, v, denom):
        gi, gj = self._get_gram(i), self._get_gram(j)
        self.energy[i, j] = 2 * (4 * np.sum(t * v) - 2 * np.sum(t * t * denom))
        self.occ[j] += 2 * np.sum(t * lib.dot(gi, lib.dot(t, gj)))
        tt = lib.dot(t.T, lib.dot(gi, t))
        self._tt[j] = tt if j not in self._tt else self._tt[j] + tt
        self.npair += 1

    def virtual_density(self, nvir_sc):
        """(nvir_sc, nvir_sc) sum over the pairs of ``2 * c_j (t^T S_i t) c_j^T``."""
        dvv = np.zeros((nvir_sc, nvir_sc))
        for j, tt in self._tt.items():
            c = self.coeff(j)
            dvv += 2 * lib.dot(c, lib.dot(tt, c.T))
        return dvv


def make_dist_density(mp, osv):
    """A DistantPairDensity for the screening of ``mp``, or None if the pair data is off."""
    if not mp.keep_pair_data:
        return None
    to_vir = getattr(osv, "get_canonical_projector", osv.u.__getitem__)
    return DistantPairDensity(to_vir, mp.nlo_per_cell, mp.nlo)


class PairDomain_kdOSV(lib.StreamObject):
    """
    Attributes:
        eris:
        osv :
        pair_mask (ndarray): A boolean array of shape (nlo_per_cell, nlo) indicating
                             which pairs are treated as strong pairs.
        near_list (list): A list of (i, j) tuples for strong pairs.
        nlo (int): Total number of localized orbitals in the supercell.
        nlo_per_cell (int): Number of localized orbitals per unit cell.
        npair (int): The number of strong pairs.
        K (dict): (i a_i | j b_j)
        J (dict): (j a_i | i b_j)
    """
    residual_plans = None

    def __init__(
        self,
        eris,
        osv,
        pair_mask,
        nlo_per_cell,
        nlo,
        near_list,
        with_J=True,
        s1e=None,
        vir_coeff=None,
        cell_sub=None,
    ):
        self.eris = eris
        self.osv = osv
        self.pair_mask = pair_mask
        self.nlo = nlo
        self.nlo_per_cell = nlo_per_cell
        self.near_list = near_list
        self.npair = len(self.near_list)
        self.cell_sub = cell_sub
        self.pair_index = PeriodicPairIndex(nlo_per_cell, nlo, cell_sub)
        self.s1e = s1e
        self.vir_coeff = vir_coeff
        self.K = None
        self.J = None
        self.build(with_J)

    @property
    def S(self):
        """S[i,j](a_i, b_j) = <a_i|b_j>."""
        return self.osv.get_ovlp()

    def build(self, with_J):
        self.K, self.J = get_kdosv_eris(
            self.osv,
            self.eris,
            self.near_list,
            with_J=with_J,
            pair_index=self.pair_index,
        )

    def loop_pair(self):
        return self.near_list

    def new_array(self):
        return {}

    def loop_k(self, i, j):
        """k indices contributing to R_ij = K_ij - sum_k (f_kj*t[i,k]*S + f_ik*S*t[k,j])"""
        pair_index = _get_periodic_pair_index(self)
        j_ref, R_idx_j = pair_index.ref_cell(j)
        all_k = np.arange(self.nlo)
        all_k_ref = all_k % self.nlo_per_cell
        all_R_idx_k = all_k // self.nlo_per_cell

        all_R_idx_j_shifted = pair_index.relative_cell(
            R_idx_j, all_R_idx_k)
        all_j_shifted = all_R_idx_j_shifted * self.nlo_per_cell + j_ref

        mask_i = self.pair_mask[i, :]
        mask_j = self.pair_mask[all_k_ref, all_j_shifted]
        return np.where(mask_i | mask_j)[0]


class PairDomain_kPNO(lib.StreamObject):
    """
    PNO-based pair domain for k-point calculations.

    Attributes:
        osv (OSV object):
            Provides osv.u, osv.e, osv.nosv.
        npsv (1D list of length nocc):
            Number of PSVs for each occupied.
        w :
            Joint OSV-to-PSV transformation matrix.
        e :
            PSV energy (pseudocanonicalized).
        K :
            K[i,j](a_ij, b_ij) := (i a_ij | j b_ij)
        epair_psv :
            Semicanonical MP2 pair energy of every pair that was built, in
            its PSV domain. Diagonal pairs that are not compressed have none.
        epair_pno :
            Energy lost by truncating the PSVs to PNOs, for strong pairs.
    """
    residual_plans = None

    def __init__(
        self,
        eris,
        osv,
        pno_param,
        occ_energy,
        vir_energy,
        pair_mask=None,
        thresh_psv_lindep=1e-6,
        thresh_weakpair=0,
        with_ex_ene=True,
        compress_diagpair=False,
        nlo_per_cell=None,
        nlo=None,
        cell_sub=None,
        keep_weak_domains=False,
        kappa=None,
    ):
        self.osv = osv
        self.eris = eris
        self.pno_param = pno_param
        self.occ_energy = occ_energy
        self.vir_energy = vir_energy
        self.pair_mask = pair_mask
        self.thresh_psv_lindep = thresh_psv_lindep
        self.thresh_weakpair = thresh_weakpair
        self.with_ex_ene = with_ex_ene
        self.compress_diagpair = compress_diagpair
        self.nlo_per_cell = nlo_per_cell
        self.nlo = nlo
        self.cell_sub = cell_sub
        self.pair_index = PeriodicPairIndex(nlo_per_cell, nlo, cell_sub)
        self.keep_weak_domains = keep_weak_domains
        self.kappa = kappa

        self.e = None
        self.w = None
        self.K = None
        self.pair_mask_strong = None
        self.epair_pno = None
        self.epair_psv = None

        self.build()

    def build(self):
        builder = get_kpsv_eri
        (
            self.pair_mask_strong,
            self.e,
            self.w,
            self.K,
            self.epair_psv,
            self.epair_pno,
        ) = builder(
            self.osv,
            self.eris,
            self.pair_mask,
            self.occ_energy,
            self.vir_energy,
            pno_param=self.pno_param,
            nlo_per_cell=self.nlo_per_cell,
            nlo=self.nlo,
            thresh_psv_lindep=self.thresh_psv_lindep,
            thresh_weakpair=self.thresh_weakpair,
            with_ex_ene=self.with_ex_ene,
            compress_diagpair=self.compress_diagpair,
            keep_weak_domains=self.keep_weak_domains,
            kappa=self.kappa,
            pair_index=self.pair_index,
        )

        self.epair_psv_ss = self.epair_psv.e_corr_ss
        self.epair_psv_os = self.epair_psv.e_corr_os

        if self.epair_pno is not None:
            self.epair_pno_ss = self.epair_pno.e_corr_ss
            self.epair_pno_os = self.epair_pno.e_corr_os

        self.npsv = np.zeros((self.nlo_per_cell, self.nlo), dtype=np.int32)
        for i, j in self.loop_strong_pairs():
            self.npsv[i, j] = self.e[i][j].size

    def loop_k(self, i, j, foo_mask=None):
        pair_index = _get_periodic_pair_index(self)
        j_ref, R_idx_j = pair_index.ref_cell(j)
        all_k = np.arange(self.nlo)
        all_k_ref = all_k % self.nlo_per_cell
        all_R_idx_k = all_k // self.nlo_per_cell

        all_R_idx_j_shifted = pair_index.relative_cell(
            R_idx_j, all_R_idx_k)
        all_j_shifted = all_R_idx_j_shifted * self.nlo_per_cell + j_ref

        pair_mask_residual = getattr(self, "pair_mask_residual", self.pair_mask_strong)
        mask_i = pair_mask_residual[i, :]
        mask_j = pair_mask_residual[all_k_ref, all_j_shifted]

        mask = mask_i | mask_j

        if foo_mask is not None:
            mask = mask & (foo_mask[:, j] | foo_mask[i, :])

        return np.where(mask)[0]

    def precompute_k_lists(self, foo_mask):
        """{(i,j): k_indices} for all strong pairs."""
        k_lists = {}
        for i, j in self.loop_strong_pairs():
            k_lists[(i, j)] = self.loop_k(i, j, foo_mask)
        return k_lists

    def loop_strong_pairs(self):
        """Yield strong pairs (i, j)."""
        for i in range(self.nlo_per_cell):
            for j in range(self.nlo):
                if self.pair_mask_strong[i, j]:
                    yield i, j

    def get_u(self, i, j):
        """PNO coefficients of pair (i, j) over the supercell canonical virtual orbitals."""
        j_ref, _ = map_global_lo_to_ref_R(j, self.nlo_per_cell, self.nlo)

        u = self.osv.u
        if i == j:
            w = self.w[i].get(j)
            if w is None:
                return u[i]
            ni = self.osv.nosv[i]
            if w.shape[0] == 2 * ni:
                w = w[:ni] + w[ni:]
            return lib.dot(u[i], w)
        else:
            w = self.w[i][j]
            ni = self.osv.nosv[i]
            return lib.dot(u[i], w[:ni]) + lib.dot(u[j], w[ni:])
