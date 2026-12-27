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

"""Pair-domain builders for periodic PAO-basis OSVs."""

import numpy as np
from pyscf import lib
from pyscf.lib import logger

from pyscf.pbc.lno.tools import zdotCNtoR
from pyscf.pbc.lpno.kpair_domain import (
    PairDomain_kPNO,
    PairDomain_kdOSV,
    PeriodicPairIndex,
    PSVPairCollector,
    _transpose_block,
)
from pyscf.pbc.lpno.tools import safe_eigh


def _get_pao_osv_projector(osv, pao, orb_idx):
    pao2vir = pao.get_orbital_pao2vir_coeff(orb_idx)
    if osv.u[orb_idx].shape[0] != pao2vir.shape[1]:
        raise ValueError(
            "PAO-basis OSV coefficients must have one row per PAO-domain "
            f"function; got {osv.u[orb_idx].shape[0]} OSV rows for "
            f"{pao2vir.shape[1]} PAO-domain rows"
        )
    return lib.dot(pao2vir, osv.u[orb_idx])


def get_pao_osv_components_projector(osv, pao, components):
    """Form a PSV projector from PAO-basis OSV component weights."""
    projector = None
    for orb_idx, coeff in components:
        orb_projector = lib.dot(_get_pao_osv_projector(osv, pao, orb_idx), coeff)
        projector = (orb_projector if projector is None
                     else projector + orb_projector)
    if projector is None:
        raise ValueError("components must contain at least one OSV component")
    return projector


def _get_projected_blk_batch(eris, occ_idx, projectors):
    if not projectors:
        return []
    if hasattr(eris, "get_projected_blk_batch"):
        return eris.get_projected_blk_batch(occ_idx, projectors)
    return [eris.get_projected_blk(occ_idx, projector)
            for projector in projectors]


def _make_kspace_mq_builder(osv, pao, eris, needed_m):
    """Build k-space Fourier-convolution helper for PAO M_q[(r, orb)] blocks."""
    pidx = pao.pair_index
    npc = pidx.nlo_per_cell
    nkpts = pao.ncell
    npao_cell = pao.npao_cell
    phase_conj = np.ascontiguousarray(eris.phase.conj())
    phase_conj_t = np.ascontiguousarray(phase_conj.T)
    sqrt_nk = np.sqrt(nkpts)

    active_r = sorted({int(r) for r, _ in needed_m})
    active_cells = sorted({int(orb) // npc for _, orb in needed_m})
    cell_to_slot = {c: idx for idx, c in enumerate(active_cells)}
    pf_act = np.ascontiguousarray(phase_conj[active_cells])
    pf_act_re = np.ascontiguousarray(pf_act.real)
    pf_act_im = np.ascontiguousarray(pf_act.imag)

    orb_ref_offs = [0]
    u_hat_parts = []
    for orb_ref in range(npc):
        ui = osv.u[orb_ref]
        nosv_r = ui.shape[1]
        orb_ref_offs.append(orb_ref_offs[-1] + nosv_r)
        ci, li = divmod(pao.get_pao_idx(orb_ref), npao_cell)
        u_full = np.zeros((nkpts, npao_cell, nosv_r), dtype=np.float64)
        u_full[ci, li, :] = ui
        u_hat = (
            sqrt_nk * lib.dot(phase_conj_t, u_full.reshape(nkpts, -1))
        ).reshape(nkpts, npao_cell, nosv_r)
        u_hat_parts.append(u_hat.transpose(0, 2, 1))
    sum_nosv = orb_ref_offs[-1]
    u_hat_all = [
        np.ascontiguousarray(np.concatenate([p[k] for p in u_hat_parts], axis=0))
        for k in range(nkpts)
    ]

    def compute_mq_split(q, b_k):
        nauxq = b_k.shape[3]
        if nauxq == 0 or sum_nosv == 0 or npao_cell == 0:
            return {}, {}
        kikj = eris.kikj_by_q[q]
        n_act = len(active_cells)
        mq_re_by_r = {}
        mq_im_by_r = {}
        m_hat = np.empty((nkpts, sum_nosv, nauxq), dtype=np.complex128)
        for r in active_r:
            for ki, kj in kikj:
                m_hat[kj] = lib.dot(u_hat_all[kj], b_k[ki, r])
            mh_re = np.ascontiguousarray(m_hat.real).reshape(nkpts, -1)
            mh_im = np.ascontiguousarray(m_hat.imag).reshape(nkpts, -1)
            mq_re_by_r[r] = (
                lib.dot(pf_act_re, mh_re) - lib.dot(pf_act_im, mh_im)
            ).reshape(n_act, sum_nosv, nauxq)
            mq_im_by_r[r] = (
                lib.dot(pf_act_re, mh_im) + lib.dot(pf_act_im, mh_re)
            ).reshape(n_act, sum_nosv, nauxq)
        return mq_re_by_r, mq_im_by_r

    def extract_lists(m_list, mq_re_by_r, mq_im_by_r):
        re_list = []
        im_list = []
        for r, orb in m_list:
            orb_ref = orb % npc
            c_slot = cell_to_slot[orb // npc]
            o0 = orb_ref_offs[orb_ref]
            o1 = orb_ref_offs[orb_ref + 1]
            re_list.append(mq_re_by_r[r][c_slot, o0:o1, :])
            im_list.append(mq_im_by_r[r][c_slot, o0:o1, :])
        return re_list, im_list

    return compute_mq_split, extract_lists


def _build_kdosv_eris_pao_direct(osv, eris, pao, near_list, with_K=True, with_J=True):
    """Stream q-blocks from ``eris`` to build PAO-basis kdOSV ERIs in O(N_k) memory."""
    nocc = osv.nocc
    nosv = osv.nosv
    pidx = pao.pair_index
    npao_cell = pao.npao_cell
    J = {} if with_J else None
    K = {} if with_K else None

    work_list, swap_map = pidx.split_canonical_pairs(near_list)
    needed_m = set()
    for i, j in work_list:
        if not (0 <= i < nocc and 0 <= j < nocc):
            raise ValueError(f"near_list pair {(i, j)} outside nocc={nocc}")
        if i >= pidx.nlo_per_cell:
            raise ValueError(
                f"direct PAO streaming requires reference-cell i < {pidx.nlo_per_cell}, got {i}"
            )
        if with_K:
            K[i, j] = np.zeros((nosv[i], nosv[j]), dtype=np.float64)
        if with_J:
            J[i, j] = np.zeros((nosv[i], nosv[j]), dtype=np.float64)
        needed_m.add((i, i))
        if i != j:
            j_ref, j_cell = pidx.ref_cell(j)
            if with_K:
                needed_m.add((j_ref, j_ref))
            if with_J:
                i_rel = pidx.relative_lo(i, j_cell)
                needed_m.add((i, j))
                needed_m.add((j_ref, i_rel))

    use_kspace_mq = hasattr(eris, "stream_pao_k") and (
        nocc == 0 or not np.iscomplexobj(osv.u[0])
    )
    if use_kspace_mq and needed_m:
        m_list = sorted(needed_m)
        compute_mq_split, extract_lists = _make_kspace_mq_builder(
            osv, pao, eris, needed_m
        )
        for _, q, q_phase, b_k in eris.stream_pao_k(pao):
            if b_k.shape[3] == 0:
                continue
            mq_re_by_r, mq_im_by_r = compute_mq_split(q, b_k)
            if not mq_re_by_r:
                continue
            re_list, im_list = extract_lists(m_list, mq_re_by_r, mq_im_by_r)
            mq_re = dict(zip(m_list, re_list, strict=True))
            mq_im = dict(zip(m_list, im_list, strict=True))
            for i, j in work_list:
                if i == j:
                    ar, ai = mq_re[(i, i)], mq_im[(i, i)]
                    kii = lib.dot(ar, ar.T) + lib.dot(ai, ai.T)
                    if with_K:
                        K[i, j] += kii
                    if with_J:
                        J[i, j] += kii
                    continue
                j_ref, j_cell = pidx.ref_cell(j)
                pr = float(q_phase[j_cell].real)
                pi = float(q_phase[j_cell].imag)
                if with_K:
                    ar, ai = mq_re[(i, i)], mq_im[(i, i)]
                    br0, bi0 = mq_re[(j_ref, j_ref)], mq_im[(j_ref, j_ref)]
                    br = pr * br0 - pi * bi0
                    bi = pr * bi0 + pi * br0
                    K[i, j] += lib.dot(ar, br.T) + lib.dot(ai, bi.T)
                if with_J:
                    i_rel = pidx.relative_lo(i, j_cell)
                    ar0, ai0 = mq_re[(j_ref, i_rel)], mq_im[(j_ref, i_rel)]
                    ar = pr * ar0 - pi * ai0
                    ai = pr * ai0 + pi * ar0
                    br, bi = mq_re[(i, j)], mq_im[(i, j)]
                    J[i, j] += lib.dot(ar, br.T) + lib.dot(ai, bi.T)
        for (i, j), swap in swap_map.items():
            if with_K:
                K[swap] = _transpose_block(K[i, j])
            if with_J:
                J[swap] = _transpose_block(J[i, j])
        return K, J

    unique_orbs = {orb for _, orb in needed_m}
    dom_cl = {
        orb: divmod(pao.get_pao_idx(orb), npao_cell) for orb in unique_orbs
    }

    for _, _, q_phase, b_q in eris.stream_pao_q(pao):
        m_q = {}
        for r, orb in needed_m:
            c_orb, l_orb = dom_cl[orb]
            u_ph = osv.u[orb] * q_phase[c_orb, None]
            m_q[(r, orb)] = lib.dot(u_ph.T, b_q[c_orb, r, l_orb, :])

        for i, j in work_list:
            if i == j:
                a = m_q[(i, i)]
                kii = lib.dot(a.real, a.real.T) + lib.dot(a.imag, a.imag.T)
                if with_K:
                    K[i, j] += kii
                if with_J:
                    J[i, j] += kii
                continue

            j_ref, j_cell = pidx.ref_cell(j)
            phase_j = q_phase[j_cell]
            if with_K:
                a = m_q[(i, i)]
                b = phase_j * m_q[(j_ref, j_ref)]
                K[i, j] += lib.dot(a.real, b.real.T) + lib.dot(a.imag, b.imag.T)
            if with_J:
                i_rel = pidx.relative_lo(i, j_cell)
                a = phase_j * m_q[(j_ref, i_rel)]
                b = m_q[(i, j)]
                J[i, j] += lib.dot(a.real, b.real.T) + lib.dot(a.imag, b.imag.T)

    for (i, j), swap in swap_map.items():
        if with_K:
            K[swap] = _transpose_block(K[i, j])
        if with_J:
            J[swap] = _transpose_block(J[i, j])
    return K, J


def get_kdosv_eris_pao_projected(
    osv, eris, pao, near_list, with_K=True, with_J=True
):
    """Build kdOSV ERIs for OSVs represented in local PAO coordinates."""
    if not (with_J or with_K):
        return None, None
    if hasattr(eris, "stream_pao_q") and getattr(pao, "_use_toeplitz", False):
        return _build_kdosv_eris_pao_direct(
            osv, eris, pao, near_list, with_K=with_K, with_J=with_J
        )

    nocc = osv.nocc
    nosv = osv.nosv
    pidx = getattr(pao, "pair_index", None)
    if pidx is not None:
        work_list, swap_map = pidx.split_canonical_pairs(near_list)
    else:
        work_list, swap_map = list(near_list), {}
    J = {} if with_J else None
    K = {} if with_K else None
    projector_cache = {}
    block_cache = {}

    def projector(orb_idx):
        orb_idx = int(orb_idx)
        if orb_idx not in projector_cache:
            projector_cache[orb_idx] = _get_pao_osv_projector(osv, pao, orb_idx)
        return projector_cache[orb_idx]

    needed_blocks = {}

    def add_needed(occ_idx, orb_idx):
        occ_idx = int(occ_idx)
        orb_idx = int(orb_idx)
        orb_list = needed_blocks.setdefault(occ_idx, [])
        if orb_idx not in orb_list:
            orb_list.append(orb_idx)

    for i, j in work_list:
        if not (0 <= i < nocc and 0 <= j < nocc):
            raise ValueError(f"near_list pair {(i, j)} outside nocc={nocc}")
        add_needed(i, i)
        if i != j:
            add_needed(j, j)
            if with_J:
                add_needed(j, i)
                add_needed(i, j)

    for occ_idx, orb_indices in needed_blocks.items():
        blocks = _get_projected_blk_batch(
            eris, occ_idx, [projector(orb_idx) for orb_idx in orb_indices])
        for orb_idx, block in zip(orb_indices, blocks):
            block_cache[(occ_idx, orb_idx)] = block

    def project(occ_idx, orb_idx):
        block_key = (int(occ_idx), int(orb_idx))
        if block_key not in block_cache:
            block_cache[block_key] = eris.get_projected_blk(
                occ_idx, projector(orb_idx))
        return block_cache[block_key]

    for i, j in work_list:
        iALR, iALI = project(i, i)

        if i == j:
            Kii = np.empty((nosv[i], nosv[i]))
            zdotCNtoR(iALR, iALI, iALR.T, iALI.T, cR=Kii)
            if with_K:
                K[i, j] = Kii
            if with_J:
                J[i, j] = Kii
            continue

        jBLR, jBLI = project(j, j)
        if with_K:
            K[i, j] = np.empty((nosv[i], nosv[j]))
            zdotCNtoR(iALR, iALI, jBLR.T, jBLI.T, cR=K[i, j])

        if with_J:
            jALR, jALI = project(j, i)
            iBLR, iBLI = project(i, j)
            J[i, j] = np.empty((nosv[i], nosv[j]))
            zdotCNtoR(jALR, jALI, iBLR.T, iBLI.T, cR=J[i, j])

    for (i, j), swap in swap_map.items():
        if with_K:
            K[swap] = _transpose_block(K[i, j])
        if with_J:
            J[swap] = _transpose_block(J[i, j])
    return K, J


def _build_kpsv_eri_pao_direct(osv, eris, pao, pair_mask, thresh_psv_lindep, compress_diagpair):
    """Stream q-blocks from ``eris`` to build the PSV-basis K blocks of every canonical pair.

    Returns the uncompressed diagonal pairs ``i``, the canonical pair domains
    ``(i, j, fac, epsv, wpsv)``, ``kpsv_map[i, j]``, and ``swap_partners``.
    """
    pidx = pao.pair_index
    nosv = osv.nosv
    npao_cell = pao.npao_cell
    diag_uncompressed = []
    psv_pairs = []
    kpsv_map = {}
    needed_m = set()
    swap_partners = {}

    use_kspace_mq = hasattr(eris, "stream_pao_k") and (
        osv.nocc == 0 or not np.iscomplexobj(osv.u[0])
    )

    for i in range(pidx.nlo_per_cell):
        for j in range(pidx.nlo):
            if not pair_mask[i, j]:
                continue
            fac = 1 if i == j else 2
            if i == j and not compress_diagpair:
                diag_uncompressed.append(i)
                kpsv_map[(i, i)] = np.zeros(
                    (nosv[i], nosv[i]), dtype=np.float64
                )
                needed_m.add((i, i))
                continue

            swap = pidx.swap_ref_pair(i, j)
            if swap < (i, j) and pair_mask[swap]:
                continue
            if swap != (i, j) and pair_mask[swap]:
                swap_partners[(i, j)] = swap

            s = np.eye(nosv[i] + nosv[j])
            s_ij = osv.S[max(i, j), min(i, j)]
            if i > j:
                s[:nosv[i], nosv[i]:] = s_ij
                s[nosv[i]:, :nosv[i]] = s_ij.T.conj()
            else:
                s[:nosv[i], nosv[i]:] = s_ij.T.conj()
                s[nosv[i]:, :nosv[i]] = s_ij

            f = np.diag(np.hstack((osv.e[i], osv.e[j])))
            f_ij = osv.F[max(i, j), min(i, j)]
            if i > j:
                f[:nosv[i], nosv[i]:] = f_ij
                f[nosv[i]:, :nosv[i]] = f_ij.T.conj()
            else:
                f[:nosv[i], nosv[i]:] = f_ij.T.conj()
                f[nosv[i]:, :nosv[i]] = f_ij

            epsv, wpsv = safe_eigh(f, s, lindep_thr=thresh_psv_lindep)
            npsv = epsv.shape[0]
            psv_pairs.append((i, j, fac, epsv, wpsv))
            kpsv_map[(i, j)] = np.zeros((npsv, npsv), dtype=np.float64)
            needed_m.add((i, i))
            if i != j:
                j_ref, j_cell = pidx.ref_cell(j)
                i_rel = pidx.relative_lo(i, j_cell)
                needed_m.add((j_ref, j_ref))
                needed_m.add((i, j))
                needed_m.add((j_ref, i_rel))

    logger.new_logger(eris).info(
        "PAO direct K blocks: %d canonical PSV pairs, %d uncompressed diagonal pairs, est mem= %.2f MB",
        len(psv_pairs), len(diag_uncompressed),
        sum(block.nbytes for block in kpsv_map.values()) / 1024**2)

    if use_kspace_mq and needed_m:
        m_list = sorted(needed_m)
        compute_mq_split, extract_lists = _make_kspace_mq_builder(
            osv, pao, eris, needed_m
        )
        for _, q, q_phase, b_k in eris.stream_pao_k(pao):
            if b_k.shape[3] == 0:
                continue
            mq_re_by_r, mq_im_by_r = compute_mq_split(q, b_k)
            if not mq_re_by_r:
                continue
            re_list, im_list = extract_lists(m_list, mq_re_by_r, mq_im_by_r)
            mq_re = dict(zip(m_list, re_list, strict=True))
            mq_im = dict(zip(m_list, im_list, strict=True))

            for i in diag_uncompressed:
                ar, ai = mq_re[(i, i)], mq_im[(i, i)]
                kpsv_map[(i, i)] += lib.dot(ar, ar.T) + lib.dot(ai, ai.T)

            for i, j, _, _, wpsv in psv_pairs:
                ni = nosv[i]
                wi_t = wpsv[:ni].T
                wj_t = wpsv[ni:].T
                if i == j:
                    ws_t = wi_t + wj_t
                    ir = lib.dot(ws_t, mq_re[(i, i)])
                    ii_ = lib.dot(ws_t, mq_im[(i, i)])
                    kpsv_map[(i, j)] += lib.dot(ir, ir.T) + lib.dot(ii_, ii_.T)
                else:
                    j_ref, j_cell = pidx.ref_cell(j)
                    i_rel = pidx.relative_lo(i, j_cell)
                    ir = lib.dot(wi_t, mq_re[(i, i)]) + lib.dot(wj_t, mq_re[(i, j)])
                    ii_ = lib.dot(wi_t, mq_im[(i, i)]) + lib.dot(wj_t, mq_im[(i, j)])
                    jr0 = lib.dot(wi_t, mq_re[(j_ref, i_rel)]) + lib.dot(wj_t, mq_re[(j_ref, j_ref)])
                    ji0 = lib.dot(wi_t, mq_im[(j_ref, i_rel)]) + lib.dot(wj_t, mq_im[(j_ref, j_ref)])
                    pr = float(q_phase[j_cell].real)
                    pi = float(q_phase[j_cell].imag)
                    jr = pr * jr0 - pi * ji0
                    ji = pr * ji0 + pi * jr0
                    kpsv_map[(i, j)] += lib.dot(ir, jr.T) + lib.dot(ii_, ji.T)

        return diag_uncompressed, psv_pairs, kpsv_map, swap_partners

    unique_orbs = {orb for _, orb in needed_m}
    dom_cl = {
        orb: divmod(pao.get_pao_idx(orb), npao_cell) for orb in unique_orbs
    }

    for _, _, q_phase, b_q in eris.stream_pao_q(pao):
        m_q = {}
        for r, orb in needed_m:
            c_orb, l_orb = dom_cl[orb]
            u_ph = osv.u[orb] * q_phase[c_orb, None]
            m_q[(r, orb)] = lib.dot(u_ph.T, b_q[c_orb, r, l_orb, :])

        for i in diag_uncompressed:
            a = m_q[(i, i)]
            kpsv_map[(i, i)] += (
                lib.dot(a.real, a.real.T) + lib.dot(a.imag, a.imag.T)
            )

        for i, j, _, _, wpsv in psv_pairs:
            ni = nosv[i]
            wi_t = wpsv[:ni].T
            wj_t = wpsv[ni:].T
            if i == j:
                i_psv = lib.dot(wi_t + wj_t, m_q[(i, i)])
                kpsv_map[(i, j)] += (
                    lib.dot(i_psv.real, i_psv.real.T)
                    + lib.dot(i_psv.imag, i_psv.imag.T)
                )
            else:
                j_ref, j_cell = pidx.ref_cell(j)
                i_rel = pidx.relative_lo(i, j_cell)
                i_psv = (
                    lib.dot(wi_t, m_q[(i, i)])
                    + lib.dot(wj_t, m_q[(i, j)])
                )
                j_psv = q_phase[j_cell] * (
                    lib.dot(wi_t, m_q[(j_ref, i_rel)])
                    + lib.dot(wj_t, m_q[(j_ref, j_ref)])
                )
                kpsv_map[(i, j)] += (
                    lib.dot(i_psv.real, j_psv.real.T)
                    + lib.dot(i_psv.imag, j_psv.imag.T)
                )

    return diag_uncompressed, psv_pairs, kpsv_map, swap_partners


def get_kpsv_eri_pao_projected(
    osv,
    eris,
    pao,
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
    """Build periodic PSV and PNO pair data from PAO-basis OSVs."""
    del vir_energy
    nosv = osv.nosv
    pairs = PSVPairCollector(
        osv, pair_mask, occ_energy, pno_param, nlo_per_cell, nlo,
        thresh_weakpair, with_ex_ene, keep_weak_domains, kappa, pair_index)
    ref_projector_cache = {}
    orbital_block_cache = {}

    def orbital_projector(orb_idx):
        orb_idx = int(orb_idx)
        if orb_idx < nlo_per_cell:
            if orb_idx not in ref_projector_cache:
                ref_projector_cache[orb_idx] = _get_pao_osv_projector(
                    osv, pao, orb_idx)
            return ref_projector_cache[orb_idx]
        return _get_pao_osv_projector(osv, pao, orb_idx)

    def orbital_projected_block(occ_idx, orb_idx):
        block_key = (int(occ_idx), int(orb_idx))
        if block_key not in orbital_block_cache:
            orbital_block_cache[block_key] = eris.get_projected_blk(
                occ_idx, orbital_projector(orb_idx))
        return orbital_block_cache[block_key]

    if hasattr(eris, "stream_pao_q") and getattr(pao, "_use_toeplitz", False):
        diag_uncompressed, psv_pairs, kpsv_map, swap_partners = (
            _build_kpsv_eri_pao_direct(
                osv, eris, pao, pair_mask, thresh_psv_lindep, compress_diagpair
            )
        )

        for i in diag_uncompressed:
            pairs.add_uncompressed_diagonal(i, kpsv_map.pop((i, i)))

        for i, j, fac, epsv, wpsv in psv_pairs:
            pairs.finish_pair(
                i, j, fac, epsv, wpsv, kpsv_map.pop((i, j)),
                swap_partner=swap_partners.get((i, j)),
            )
        return pairs.results()

    pidx = getattr(pao, "pair_index", None) if pair_index is None else pair_index
    for j in range(nlo):
        j_proj = None
        j_batch = []
        for i in range(nlo_per_cell):
            if not pair_mask[i, j]:
                continue
            fac = 1 if i == j else 2

            if i == j and not compress_diagpair:
                iALR, iALI = orbital_projected_block(i, i)
                Kii = np.empty((nosv[i], nosv[i]))
                zdotCNtoR(iALR, iALI, iALR.T, iALI.T, cR=Kii)
                pairs.add_uncompressed_diagonal(i, Kii)
                continue

            swap_partner = None
            if pidx is not None:
                swap = pidx.swap_ref_pair(i, j)
                if swap < (i, j) and pair_mask[swap]:
                    continue
                if swap != (i, j) and pair_mask[swap]:
                    swap_partner = swap

            s = np.eye(nosv[i] + nosv[j])
            s_ij = osv.S[max(i, j), min(i, j)]
            if i > j:
                s[:nosv[i], nosv[i]:] = s_ij
                s[nosv[i]:, :nosv[i]] = s_ij.T.conj()
            else:
                s[:nosv[i], nosv[i]:] = s_ij.T.conj()
                s[nosv[i]:, :nosv[i]] = s_ij

            f = np.diag(np.hstack((osv.e[i], osv.e[j])))
            f_ij = osv.F[max(i, j), min(i, j)]
            if i > j:
                f[:nosv[i], nosv[i]:] = f_ij
                f[nosv[i]:, :nosv[i]] = f_ij.T.conj()
            else:
                f[:nosv[i], nosv[i]:] = f_ij.T.conj()
                f[nosv[i]:, :nosv[i]] = f_ij

            epsv, wpsv = safe_eigh(f, s, lindep_thr=thresh_psv_lindep)
            ni = nosv[i]
            if j_proj is None:
                j_proj = orbital_projector(j)
            upsv = lib.dot(orbital_projector(i), wpsv[:ni]) + lib.dot(j_proj, wpsv[ni:])
            j_batch.append((i, fac, epsv, wpsv, upsv, swap_partner))

        if not j_batch:
            continue

        j_blocks = _get_projected_blk_batch(
            eris, j, [item[4] for item in j_batch])

        for (i, fac, epsv, wpsv, upsv, swap_partner), (jBLR, jBLI) in zip(
                j_batch, j_blocks, strict=True):
            iALR, iALI = eris.get_projected_blk(i, upsv)
            Kpsv = np.empty((iALR.shape[0], jBLR.shape[0]))
            zdotCNtoR(iALR, iALI, jBLR.T, jBLI.T, cR=Kpsv)
            del iALR, iALI, jBLR, jBLI, upsv
            pairs.finish_pair(i, j, fac, epsv, wpsv, Kpsv, swap_partner=swap_partner)

    return pairs.results()


class PairDomain_kdOSV_PAOBasis(PairDomain_kdOSV):
    """kdOSV pair domain for OSVs stored in PAO-domain coordinates."""

    def __init__(
        self,
        eris,
        osv,
        pao,
        pair_mask,
        nlo_per_cell,
        nlo,
        near_list,
        with_J=True,
        cell_sub=None,
    ):
        self.eris = eris
        self.osv = osv
        self.pao = pao
        self.nlo = nlo
        self.nlo_per_cell = nlo_per_cell
        self.cell_sub = cell_sub
        self.pair_index = PeriodicPairIndex(nlo_per_cell, nlo, cell_sub)
        self.pair_mask = self.pair_index.validate_ref_pair_mask(
            pair_mask, label="pair", require_diagonal=True).copy()
        self.near_list = near_list
        self.npair = len(self.near_list)
        self.K = None
        self.J = None
        self.build(with_J)

    def build(self, with_J):
        self.K, self.J = get_kdosv_eris_pao_projected(
            self.osv, self.eris, self.pao, self.near_list, with_J=with_J)

    @property
    def S(self):
        return self.osv.get_ovlp()


class PairDomain_kPNO_PAOBasis(PairDomain_kPNO):
    """KPNO pair domain for OSVs stored in PAO-domain coordinates."""

    def __init__(
        self,
        eris,
        osv,
        pao,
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
        self.pao = pao
        super().__init__(
            eris,
            osv,
            pno_param,
            occ_energy,
            vir_energy,
            pair_mask=pair_mask,
            thresh_psv_lindep=thresh_psv_lindep,
            thresh_weakpair=thresh_weakpair,
            with_ex_ene=with_ex_ene,
            compress_diagpair=compress_diagpair,
            nlo_per_cell=nlo_per_cell,
            nlo=nlo,
            cell_sub=cell_sub,
            keep_weak_domains=keep_weak_domains,
            kappa=kappa,
        )

    def build(self):
        (
            self.pair_mask_strong,
            self.e,
            self.w,
            self.K,
            self.epair_psv,
            self.epair_pno,
        ) = get_kpsv_eri_pao_projected(
            self.osv,
            self.eris,
            self.pao,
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

    def get_u(self, i, j):
        """PNO coefficients of pair (i, j) over the supercell canonical virtual orbitals."""
        if i == j:
            w = self.w[i].get(j)
            if w is None:
                return _get_pao_osv_projector(self.osv, self.pao, i)
            ni = self.osv.nosv[i]
            if w.shape[0] == 2 * ni:
                w = w[:ni] + w[ni:]
            return get_pao_osv_components_projector(
                self.osv, self.pao, [(i, w)])
        w = self.w[i][j]
        ni = self.osv.nosv[i]
        return get_pao_osv_components_projector(
            self.osv, self.pao, [(i, w[:ni]), (j, w[ni:])])
