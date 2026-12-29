#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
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
# Authors:
#          Qinjie Yang <qjyang21@m.fudan.edu.cn>
#          Shirong Wang <srwang20@fudan.edu.cn>
#

"""Density-fitted CIS(D) corrections for double-hybrid TDA.

The kernels in this module implement the restricted and unrestricted
spin-conserving SCS-CIS(D) corrections used by double-hybrid TDA.  Large
intermediates are processed in batches and the DF factors are transformed
directly from the DH RI fitting object instead of materializing the full AO
DF tensor.

References
----------
(1) Head-Gordon, M.; Rico, R. J.; Oumi, M.; Lee, T. J. A Doubles Correction
    to Electronic Excited States from Configuration Interaction in the Space
    of Single Substitutions. Chem. Phys. Lett. 1994, 219 (1), 21-29.
    https://doi.org/10.1016/0009-2614(94)00070-0
(2) Rhee, Y. M.; Head-Gordon, M. Scaled Second-Order Perturbation
    Corrections to Configuration Interaction Singles: Efficient and Reliable
    Excitation Energy Methods. J. Phys. Chem. A 2007, 111 (24), 5314-5326.
    https://doi.org/10.1021/jp068409j
"""

import numpy as np
from pyscf.ao2mo import _ao2mo

from pyscf import df, lib
from pyscf.dh.dhutil import available_memory, calc_batch_size, gen_batch, timing


@timing
def _get_cderi_blocks_multi(dfobj, specs, max_memory=2000):
    """Transform DF factors to the MO blocks (ia, ij, ab) for several spins.

    Each element of ``specs`` is ``(C, nocc, nmo)`` where ``C`` is ordered
    with occupied orbitals first.  One pass over ``dfobj.loop`` builds the
    blocks for all specs.
    """
    naux = dfobj.get_naoaux()
    mem_avail = available_memory(max_memory)
    unit = 0
    outs = []
    for C, nocc, nmo in specs:
        nvir = nmo - nocc
        unit += nocc * nvir + nocc * nocc + nvir * nvir
        outs.append([
            np.empty((naux, nocc, nvir)),
            np.empty((naux, nocc, nocc)),
            np.empty((naux, nvir, nvir)),
        ])
    pre_flop = naux * unit
    nbatch = max(1, calc_batch_size(unit, mem_avail, pre_flop=pre_flop))

    p0 = 0
    for Y_ao in dfobj.loop(nbatch):
        nb = Y_ao.shape[0]
        p1 = p0 + nb
        if not Y_ao.flags.c_contiguous:
            Y_ao = np.ascontiguousarray(Y_ao)
        for (C, nocc, nmo), out in zip(specs, outs):
            nvir = nmo - nocc
            B_ia, B_ij, B_ab = out
            B_ia[p0:p1] = _ao2mo.nr_e2(
                Y_ao, C, (0, nocc, nocc, nmo), aosym='s2', mosym='s1'
            ).reshape(nb, nocc, nvir)
            B_ij[p0:p1] = _ao2mo.nr_e2(
                Y_ao, C, (0, nocc, 0, nocc), aosym='s2', mosym='s1'
            ).reshape(nb, nocc, nocc)
            B_ab[p0:p1] = _ao2mo.nr_e2(
                Y_ao, C, (nocc, nmo, nocc, nmo), aosym='s2', mosym='s1'
            ).reshape(nb, nvir, nvir)
        p0 = p1
    return [tuple(out) for out in outs]


def _get_cderi_blocks(dfobj, C, nocc, nmo, max_memory=2000):
    """Transform DF factors to the MO blocks (ia, ij, ab)."""
    return _get_cderi_blocks_multi(
        dfobj, [(C, nocc, nmo)], max_memory=max_memory)[0]


def _get_r_orbitals(mf, mytd=None):
    mo_coeff = mf.mo_coeff
    mo_energy = np.asarray(mf.mo_energy)
    mo_occ = np.asarray(mf.mo_occ)
    if mytd is not None and hasattr(mytd, 'get_frozen_mask'):
        mask = mytd.get_frozen_mask()
        mo_coeff = mo_coeff[:, mask]
        mo_energy = mo_energy[mask]
        mo_occ = mo_occ[mask]
    occidx = np.where(mo_occ > 0)[0]
    viridx = np.where(mo_occ == 0)[0]
    order = np.concatenate([occidx, viridx])
    C = np.ascontiguousarray(mo_coeff[:, order])
    e = mo_energy[order]
    nocc = occidx.size
    nvir = viridx.size
    return C, e[:nocc], e[nocc:], nocc, nvir


def _get_u_orbitals(mf, mytd=None):
    mo_coeff = mf.mo_coeff
    mo_energy = mf.mo_energy
    mo_occ = mf.mo_occ
    if mytd is not None and hasattr(mytd, 'get_frozen_mask'):
        masks = mytd.get_frozen_mask()
    else:
        masks = (np.ones(mo_occ[0].size, dtype=bool),
                 np.ones(mo_occ[1].size, dtype=bool))
    result = []
    for s in (0, 1):
        mask = masks[s]
        Cs = mo_coeff[s][:, mask]
        es = np.asarray(mo_energy[s])[mask]
        occs = np.asarray(mo_occ[s])[mask]
        occidx = np.where(occs > 0)[0]
        viridx = np.where(occs == 0)[0]
        order = np.concatenate([occidx, viridx])
        Cs = np.ascontiguousarray(Cs[:, order])
        es = es[order]
        result.append((Cs, es[:occidx.size], es[occidx.size:],
                       occidx.size, viridx.size))
    return result


def _batch_size_I(nocc, nvir, mem_avail, pre_flop=0):
    unit = 4 * nocc * nvir * nvir
    return max(1, min(nocc, calc_batch_size(unit, mem_avail, pre_flop=pre_flop)))


def _get_M(X, B_ia):
    # M[k,c] = sum_{P,j,b} B[P,j,c] B[P,k,b] X[j,b]
    Z = lib.einsum("Pkb,jb->Pkj", B_ia, X)
    return lib.einsum("Pjc,Pkj->kc", B_ia, Z)


# ---------------------------------------------------------------------------
# Restricted kernels
# ---------------------------------------------------------------------------

def _r_prepare_T(B_ia, eo, ev, nocc, nvir, nbatch, ss):
    T = np.zeros_like(B_ia)
    D_ia = eo[:, None] - ev[None, :]
    for sI in gen_batch(0, nocc, nbatch):
        D = D_ia[sI][:, :, None, None] + D_ia[None, None, :, :]
        g = lib.einsum("PIa,Pjb->Iajb", B_ia[:, sI], B_ia)
        if ss:
            g -= lib.einsum("PIb,Pja->Iajb", B_ia[:, sI], B_ia)
        a = g / D
        T[:, sI] = lib.einsum("Iajb,Pjb->PIa", a, B_ia)
    R_ab = lib.einsum("Pkb,Pka->ab", B_ia, T)
    R_ij = lib.einsum("Pja,Pia->ij", B_ia, T)
    return T, R_ab, R_ij


def _r_ue_ss(D_s, B_ia, sI, Dden, omega, lambd):
    u = lib.einsum("PIa,Pjb->Iajb", D_s[:, sI], B_ia)
    u -= lib.einsum("PIb,Pja->Iajb", D_s[:, sI], B_ia)
    u += lib.einsum("PIa,Pjb->Iajb", B_ia[:, sI], D_s)
    u -= lib.einsum("PIb,Pja->Iajb", B_ia[:, sI], D_s)
    return 2 * np.einsum("iajb->", 0.25 * u * u / (Dden + lambd * omega))


def _r_ue_os(D_s, B_ia, sI, Dden, omega, lambd, singlet):
    if not singlet:
        u = lib.einsum("PIb,Pja->Iajb", B_ia[:, sI], D_s)
        u -= lib.einsum("PIb,Pja->Iajb", D_s[:, sI], B_ia)
        return np.einsum("iajb->", u * u / (Dden + lambd * omega))
    u = lib.einsum("PIa,Pjb->Iajb", D_s[:, sI], B_ia)
    u += lib.einsum("PIa,Pjb->Iajb", B_ia[:, sI], D_s)
    return np.einsum("iajb->", u * u / (Dden + lambd * omega))


@timing
def _r_scs_cispd(mytd, CTss, CUss, CTos, CUos, lambd,
                 dfobj=None, auxbasis_ri=None, max_memory=None):
    mf = mytd._scf
    mol = mf.mol
    C, eo, ev, nocc, nvir = _get_r_orbitals(mf, mytd)
    nmo = nocc + nvir
    if dfobj is None:
        if auxbasis_ri is None:
            auxbasis_ri = df.make_auxbasis(mol, mp2fit=True)
        dfobj = df.DF(mol, auxbasis_ri)
    if max_memory is None:
        max_memory = getattr(mf, 'max_memory', 2000)
    mem_avail = available_memory(max_memory)

    B_ia, B_ij, B_ab = _get_cderi_blocks(dfobj, C, nocc, nmo, max_memory)
    naux = B_ia.shape[0]
    nbatch = _batch_size_I(nocc, nvir, mem_avail,
                           pre_flop=3 * naux * nocc * nvir)

    nstates = len(mytd.xy)
    Xs = np.asarray([xy[0] for xy in mytd.xy])
    omega = np.asarray(mytd.e, dtype=float)
    singlet = getattr(mytd, 'singlet', True)
    if singlet is None:
        singlet = True
    do_ss = (CTss != 0 and CUss != 0)

    D_ia = eo[:, None] - ev[None, :]
    bytes_per_state = naux * nocc * nvir * 8
    ns_batch = max(1, int(0.25 * mem_avail * 1024 ** 2 //
                          max(bytes_per_state, 1)))
    ns_batch = min(ns_batch, nstates) if nstates else 1
    all_fit = nstates > 0 and ns_batch >= nstates

    if not all_fit:
        if do_ss:
            T_ss, R_ab_ss, R_ij_ss = _r_prepare_T(
                B_ia, eo, ev, nocc, nvir, nbatch, True)
        else:
            T_ss = R_ab_ss = R_ij_ss = None
        T_os, R_ab_os, R_ij_os = _r_prepare_T(
            B_ia, eo, ev, nocc, nvir, nbatch, False)
    else:
        T_ss = np.zeros_like(B_ia) if do_ss else None
        T_os = np.zeros_like(B_ia)
        R_ab_ss = R_ij_ss = R_ab_os = R_ij_os = None

    w_ss = np.zeros((nstates, nocc, nvir))
    w_os = np.zeros((nstates, nocc, nvir))
    Ue_ss = np.zeros(nstates)
    Ue_os = np.zeros(nstates)

    for s0 in range(0, nstates, ns_batch):
        s1 = min(s0 + ns_batch, nstates)
        Xb = Xs[s0:s1]
        nsb = s1 - s0
        Db = (lib.einsum("sib,Pab->sPia", Xb, B_ab)
              - lib.einsum("sja,Pij->sPia", Xb, B_ij))
        Mb = np.empty((nsb, nocc, nvir))
        for s in range(nsb):
            Mb[s] = _get_M(Xb[s], B_ia)

        for sI in gen_batch(0, nocc, nbatch):
            Dden = D_ia[sI][:, :, None, None] + D_ia[None, None, :, :]
            g = lib.einsum("PIa,Pjb->Iajb", B_ia[:, sI], B_ia)
            a_ss = None
            if do_ss:
                a_ss = (g - lib.einsum("PIb,Pja->Iajb",
                                       B_ia[:, sI], B_ia)) / Dden
            a_os = g / Dden
            if all_fit:
                if do_ss:
                    T_ss[:, sI] = lib.einsum("Iajb,Pjb->PIa", a_ss, B_ia)
                T_os[:, sI] = lib.einsum("Iajb,Pjb->PIa", a_os, B_ia)
            for s in range(nsb):
                idx = s0 + s
                if do_ss:
                    w_ss[idx, sI] += lib.einsum("Iakc,kc->Ia", a_ss, Mb[s])
                    Ue_ss[idx] += _r_ue_ss(Db[s], B_ia, sI, Dden,
                                           omega[idx], lambd)
                if singlet:
                    w_os[idx, sI] += lib.einsum("Iakc,kc->Ia", a_os, Mb[s])
                else:
                    w_os[idx, sI] -= lib.einsum("Iakc,kc->Ia", a_os, Mb[s])
                Ue_os[idx] += _r_ue_os(Db[s], B_ia, sI, Dden,
                                       omega[idx], lambd, singlet)

    if all_fit:
        if do_ss:
            R_ab_ss = lib.einsum("Pkb,Pka->ab", B_ia, T_ss)
            R_ij_ss = lib.einsum("Pja,Pia->ij", B_ia, T_ss)
        R_ab_os = lib.einsum("Pkb,Pka->ab", B_ia, T_os)
        R_ij_os = lib.einsum("Pja,Pia->ij", B_ia, T_os)

    if nstates:
        f = lib.einsum("Pjb,sjb->sP", B_ia, Xs)
        if do_ss and singlet:
            w_ss -= 2 * lib.einsum("sP,PIa->sIa", f, T_ss)
        if singlet:
            w_os -= 2 * lib.einsum("sP,PIa->sIa", f, T_os)

    if do_ss:
        XE_ss = np.array([2 * np.einsum("ia,ib,ab->", Xs[s], Xs[s], R_ab_ss)
                          for s in range(nstates)])
        XI_ss = np.array([2 * np.einsum("ic,jc,ij->", Xs[s], Xs[s], R_ij_ss)
                          for s in range(nstates)])
        V3_ss = np.array([2 * np.einsum("ia,ia->", Xs[s], w_ss[s])
                          for s in range(nstates)])
        Te_ss = -(XE_ss + XI_ss + V3_ss)
        e_ss = CTss * Te_ss + CUss * Ue_ss
    else:
        XE_ss = XI_ss = V3_ss = Te_ss = e_ss = np.zeros(nstates)

    XE_os = np.array([2 * np.einsum("ia,ib,ab->", Xs[s], Xs[s], R_ab_os)
                      for s in range(nstates)])
    XI_os = np.array([2 * np.einsum("ic,jc,ij->", Xs[s], Xs[s], R_ij_os)
                      for s in range(nstates)])
    V3_os = np.array([2 * np.einsum("ia,ia->", Xs[s], w_os[s])
                      for s in range(nstates)])
    Te_os = -(XE_os + XI_os + V3_os)
    e_os = CTos * Te_os + CUos * Ue_os

    e = e_ss + e_os
    return {
        'e': e,
        'Te_ss': Te_ss, 'Ue_ss': Ue_ss,
        'Te_os': Te_os, 'Ue_os': Ue_os,
        'XE_ss': XE_ss, 'XI_ss': XI_ss, 'V3_ss': V3_ss,
        'XE_os': XE_os, 'XI_os': XI_os, 'V3_os': V3_os,
    }


# ---------------------------------------------------------------------------
# Unrestricted kernels
# ---------------------------------------------------------------------------

def _u_prepare_T_pair(B_I, B_other, D_ia_I, D_ia_other,
                      nocc_I, nbatch, ss):
    T = np.zeros_like(B_I)
    for sI in gen_batch(0, nocc_I, nbatch):
        D = D_ia_I[sI][:, :, None, None] + D_ia_other[None, None, :, :]
        g = lib.einsum("PIa,Pjb->Iajb", B_I[:, sI], B_other)
        if ss:
            g -= lib.einsum("PIb,Pja->Iajb", B_I[:, sI], B_other)
        a = g / D
        T[:, sI] = lib.einsum("Iajb,Pjb->PIa", a, B_other)
    return T


def _u_R(B_ia, T):
    R_ab = lib.einsum("Pkb,Pka->ab", B_ia, T)
    R_ij = lib.einsum("Pja,Pia->ij", B_ia, T)
    return R_ab, R_ij


def _u_ue_ss(D_s, B, sI, Dden, omega, lambd):
    u = lib.einsum("PIa,Pjb->Iajb", D_s[:, sI], B)
    u -= lib.einsum("PIb,Pja->Iajb", D_s[:, sI], B)
    u += lib.einsum("PIa,Pjb->Iajb", B[:, sI], D_s)
    u -= lib.einsum("PIb,Pja->Iajb", B[:, sI], D_s)
    return np.einsum("iajb->", 0.25 * u * u / (Dden + lambd * omega))


def _u_ue_os(D_b, B_b, D_a, B_a, sI, Dden, omega, lambd):
    u = lib.einsum("PIa,Pjb->Iajb", D_b[:, sI], B_a)
    u += lib.einsum("PIa,Pjb->Iajb", B_b[:, sI], D_a)
    return np.einsum("iajb->", u * u / (Dden + lambd * omega))


@timing
def _u_scs_cispd(mytd, CTss, CUss, CTos, CUos, lambd,
                 dfobj=None, auxbasis_ri=None, max_memory=None):
    mf = mytd._scf
    mol = mf.mol
    orb_a, orb_b = _get_u_orbitals(mf, mytd)
    C_a, eo_a, ev_a, nocc_a, nvir_a = orb_a
    C_b, eo_b, ev_b, nocc_b, nvir_b = orb_b
    nmo_a = nocc_a + nvir_a
    nmo_b = nocc_b + nvir_b
    if dfobj is None:
        if auxbasis_ri is None:
            auxbasis_ri = df.make_auxbasis(mol, mp2fit=True)
        dfobj = df.DF(mol, auxbasis_ri)
    if max_memory is None:
        max_memory = getattr(mf, 'max_memory', 2000)
    mem_avail = available_memory(max_memory)

    (B_ia_a, B_ij_a, B_ab_a), (B_ia_b, B_ij_b, B_ab_b) = \
        _get_cderi_blocks_multi(
            dfobj,
            [(C_a, nocc_a, nmo_a), (C_b, nocc_b, nmo_b)],
            max_memory=max_memory)
    naux = B_ia_a.shape[0]
    nbatch_a = _batch_size_I(nocc_a, nvir_a, mem_avail,
                             pre_flop=3 * naux * (nocc_a * nvir_a +
                                                  nocc_b * nvir_b))
    nbatch_b = _batch_size_I(nocc_b, nvir_b, mem_avail,
                             pre_flop=3 * naux * (nocc_a * nvir_a +
                                                  nocc_b * nvir_b))

    nstates = len(mytd.xy)
    X_a = np.asarray([xy[0][0] for xy in mytd.xy])
    X_b = np.asarray([xy[0][1] for xy in mytd.xy])
    omega = np.asarray(mytd.e, dtype=float)
    do_ss = (CTss != 0 and CUss != 0)

    D_ia_a = eo_a[:, None] - ev_a[None, :]
    D_ia_b = eo_b[:, None] - ev_b[None, :]

    bytes_per_state = naux * (nocc_a * nvir_a + nocc_b * nvir_b) * 8
    ns_batch = max(1, int(0.25 * mem_avail * 1024 ** 2 //
                          max(bytes_per_state, 1)))
    ns_batch = min(ns_batch, nstates) if nstates else 1
    all_fit = nstates > 0 and ns_batch >= nstates

    if not all_fit:
        if do_ss:
            T_a_ss = _u_prepare_T_pair(B_ia_a, B_ia_a, D_ia_a, D_ia_a,
                                       nocc_a, nbatch_a, True)
            T_b_ss = _u_prepare_T_pair(B_ia_b, B_ia_b, D_ia_b, D_ia_b,
                                       nocc_b, nbatch_b, True)
            R_ab_a_ss, R_ij_a_ss = _u_R(B_ia_a, T_a_ss)
            R_ab_b_ss, R_ij_b_ss = _u_R(B_ia_b, T_b_ss)
        else:
            T_a_ss = T_b_ss = None
            R_ab_a_ss = R_ij_a_ss = R_ab_b_ss = R_ij_b_ss = None
        T_a_os = _u_prepare_T_pair(B_ia_a, B_ia_b, D_ia_a, D_ia_b,
                                   nocc_a, nbatch_a, False)
        T_b_os = _u_prepare_T_pair(B_ia_b, B_ia_a, D_ia_b, D_ia_a,
                                   nocc_b, nbatch_b, False)
        R_ab_aa_os, R_ij_aa_os = _u_R(B_ia_a, T_a_os)
        R_ab_bb_os, R_ij_bb_os = _u_R(B_ia_b, T_b_os)
    else:
        T_a_ss = np.zeros_like(B_ia_a) if do_ss else None
        T_b_ss = np.zeros_like(B_ia_b) if do_ss else None
        T_a_os = np.zeros_like(B_ia_a)
        T_b_os = np.zeros_like(B_ia_b)
        R_ab_a_ss = R_ij_a_ss = R_ab_b_ss = R_ij_b_ss = None
        R_ab_aa_os = R_ij_aa_os = R_ab_bb_os = R_ij_bb_os = None

    w_a_ss = np.zeros((nstates, nocc_a, nvir_a))
    w_b_ss = np.zeros((nstates, nocc_b, nvir_b))
    w_a_os = np.zeros((nstates, nocc_a, nvir_a))
    w_b_os = np.zeros((nstates, nocc_b, nvir_b))
    Ue_ss = np.zeros(nstates)
    Ue_os = np.zeros(nstates)

    for s0 in range(0, nstates, ns_batch):
        s1 = min(s0 + ns_batch, nstates)
        Xa_b = X_a[s0:s1]
        Xb_b = X_b[s0:s1]
        nsb = s1 - s0
        Da_b = (lib.einsum("sib,Pab->sPia", Xa_b, B_ab_a)
                - lib.einsum("sja,Pij->sPia", Xa_b, B_ij_a))
        Db_b = (lib.einsum("sib,Pab->sPia", Xb_b, B_ab_b)
                - lib.einsum("sja,Pij->sPia", Xb_b, B_ij_b))
        Ma_b = np.empty((nsb, nocc_a, nvir_a))
        Mb_b = np.empty((nsb, nocc_b, nvir_b))
        for s in range(nsb):
            Ma_b[s] = _get_M(Xa_b[s], B_ia_a)
            Mb_b[s] = _get_M(Xb_b[s], B_ia_b)

        for sI in gen_batch(0, nocc_a, nbatch_a):
            Dden_aa = (D_ia_a[sI][:, :, None, None]
                       + D_ia_a[None, None, :, :])
            g_aa = lib.einsum("PIa,Pjb->Iajb", B_ia_a[:, sI], B_ia_a)
            if do_ss:
                a_aa_ss = (g_aa - lib.einsum("PIb,Pja->Iajb",
                                             B_ia_a[:, sI], B_ia_a)) / Dden_aa
            Dden_ab = (D_ia_a[sI][:, :, None, None]
                       + D_ia_b[None, None, :, :])
            a_ab_os = lib.einsum("PIa,Pjb->Iajb",
                                 B_ia_a[:, sI], B_ia_b) / Dden_ab
            if all_fit:
                if do_ss:
                    T_a_ss[:, sI] = lib.einsum(
                        "Iajb,Pjb->PIa", a_aa_ss, B_ia_a)
                T_a_os[:, sI] = lib.einsum(
                    "Iajb,Pjb->PIa", a_ab_os, B_ia_b)
            for s in range(nsb):
                idx = s0 + s
                if do_ss:
                    w_a_ss[idx, sI] += lib.einsum(
                        "Iakc,kc->Ia", a_aa_ss, Ma_b[s])
                    Ue_ss[idx] += _u_ue_ss(
                        Da_b[s], B_ia_a, sI, Dden_aa, omega[idx], lambd)
                w_a_os[idx, sI] += lib.einsum(
                    "Iakc,kc->Ia", a_ab_os, Mb_b[s])

        for sI in gen_batch(0, nocc_b, nbatch_b):
            Dden_bb = (D_ia_b[sI][:, :, None, None]
                       + D_ia_b[None, None, :, :])
            g_bb = lib.einsum("PIa,Pjb->Iajb", B_ia_b[:, sI], B_ia_b)
            if do_ss:
                a_bb_ss = (g_bb - lib.einsum("PIb,Pja->Iajb",
                                             B_ia_b[:, sI], B_ia_b)) / Dden_bb
            Dden_ba = (D_ia_b[sI][:, :, None, None]
                       + D_ia_a[None, None, :, :])
            a_ba_os = lib.einsum("PIa,Pjb->Iajb",
                                 B_ia_b[:, sI], B_ia_a) / Dden_ba
            if all_fit:
                if do_ss:
                    T_b_ss[:, sI] = lib.einsum(
                        "Iajb,Pjb->PIa", a_bb_ss, B_ia_b)
                T_b_os[:, sI] = lib.einsum(
                    "Iajb,Pjb->PIa", a_ba_os, B_ia_a)
            for s in range(nsb):
                idx = s0 + s
                if do_ss:
                    w_b_ss[idx, sI] += lib.einsum(
                        "Iakc,kc->Ia", a_bb_ss, Mb_b[s])
                    Ue_ss[idx] += _u_ue_ss(
                        Db_b[s], B_ia_b, sI, Dden_bb, omega[idx], lambd)
                w_b_os[idx, sI] += lib.einsum(
                    "Iakc,kc->Ia", a_ba_os, Ma_b[s])
                Ue_os[idx] += _u_ue_os(
                    Db_b[s], B_ia_b, Da_b[s], B_ia_a, sI, Dden_ba,
                    omega[idx], lambd)

    if all_fit:
        if do_ss:
            R_ab_a_ss, R_ij_a_ss = _u_R(B_ia_a, T_a_ss)
            R_ab_b_ss, R_ij_b_ss = _u_R(B_ia_b, T_b_ss)
        R_ab_aa_os, R_ij_aa_os = _u_R(B_ia_a, T_a_os)
        R_ab_bb_os, R_ij_bb_os = _u_R(B_ia_b, T_b_os)

    if nstates:
        f_a = lib.einsum("Pjb,sjb->sP", B_ia_a, X_a)
        f_b = lib.einsum("Pjb,sjb->sP", B_ia_b, X_b)
        f_sum = f_a + f_b
        if do_ss:
            w_a_ss -= lib.einsum("sP,PIa->sIa", f_sum, T_a_ss)
            w_b_ss -= lib.einsum("sP,PIa->sIa", f_sum, T_b_ss)
        w_a_os -= lib.einsum("sP,PIa->sIa", f_sum, T_a_os)
        w_b_os -= lib.einsum("sP,PIa->sIa", f_sum, T_b_os)

    if do_ss:
        XE_ss = np.array([
            np.einsum("ia,ib,ab->", X_a[s], X_a[s], R_ab_a_ss)
            + np.einsum("ia,ib,ab->", X_b[s], X_b[s], R_ab_b_ss)
            for s in range(nstates)])
        XI_ss = np.array([
            np.einsum("ic,jc,ij->", X_a[s], X_a[s], R_ij_a_ss)
            + np.einsum("ic,jc,ij->", X_b[s], X_b[s], R_ij_b_ss)
            for s in range(nstates)])
        V3_ss = np.array([
            np.einsum("ia,ia->", X_a[s], w_a_ss[s])
            + np.einsum("ia,ia->", X_b[s], w_b_ss[s])
            for s in range(nstates)])
        Te_ss = -(XE_ss + XI_ss + V3_ss)
        e_ss = CTss * Te_ss + CUss * Ue_ss
    else:
        XE_ss = XI_ss = V3_ss = Te_ss = e_ss = np.zeros(nstates)

    XE_os = np.array([
        np.einsum("ia,ib,ab->", X_a[s], X_a[s], R_ab_aa_os)
        + np.einsum("ia,ib,ab->", X_b[s], X_b[s], R_ab_bb_os)
        for s in range(nstates)])
    XI_os = np.array([
        np.einsum("ic,jc,ij->", X_a[s], X_a[s], R_ij_aa_os)
        + np.einsum("ic,jc,ij->", X_b[s], X_b[s], R_ij_bb_os)
        for s in range(nstates)])
    V3_os = np.array([
        np.einsum("ia,ia->", X_a[s], w_a_os[s])
        + np.einsum("ia,ia->", X_b[s], w_b_os[s])
        for s in range(nstates)])
    Te_os = -(XE_os + XI_os + V3_os)
    e_os = CTos * Te_os + CUos * Ue_os

    e = e_ss + e_os
    return {
        'e': e,
        'Te_ss': Te_ss, 'Ue_ss': Ue_ss,
        'Te_os': Te_os, 'Ue_os': Ue_os,
        'XE_ss': XE_ss, 'XI_ss': XI_ss, 'V3_ss': V3_ss,
        'XE_os': XE_os, 'XI_os': XI_os, 'V3_os': V3_os,
    }


def R_SCS_CISPD(mytd, CTss=0.3333, CUss=0.0, CTos=1.2, CUos=1.54,
                lambd=0, dfobj=None, auxbasis_ri=None, max_memory=None):
    return _r_scs_cispd(mytd, CTss, CUss, CTos, CUos, lambd,
                        dfobj=dfobj, auxbasis_ri=auxbasis_ri,
                        max_memory=max_memory)['e']


def U_SCS_CISPD(mytd, CTss=0.3333, CUss=0.0, CTos=1.2, CUos=1.54,
                lambd=0, dfobj=None, auxbasis_ri=None, max_memory=None):
    return _u_scs_cispd(mytd, CTss, CUss, CTos, CUos, lambd,
                        dfobj=dfobj, auxbasis_ri=auxbasis_ri,
                        max_memory=max_memory)['e']


class CISpD(lib.StreamObject):
    """Base class for SCS-CIS(D) corrections to a CIS/TDA calculation."""

    def __init__(self, mytd, CTss=1.0, CUss=1.0, CTos=1.0, CUos=1.0,
                 lambd=1, dfobj=None, auxbasis_ri=None, max_memory=None):
        self._tda = mytd
        mf = mytd._scf
        self.mol = getattr(mytd, 'mol', mf.mol)
        self._scf = mf
        self.verbose = getattr(mytd, 'verbose', mf.verbose)
        self.stdout = getattr(mytd, 'stdout', mf.stdout)
        self.max_memory = (getattr(mytd, 'max_memory', mf.max_memory)
                           if max_memory is None else max_memory)
        self.chkfile = getattr(mytd, 'chkfile', mf.chkfile)
        self.e_tda = mytd.e
        self.xy = mytd.xy
        self.converged = mytd.converged
        self.e_Delta_pD = None
        self.e = None
        self.res = None
        self.Te_ss = self.Ue_ss = self.Te_os = self.Ue_os = None
        self.XE_ss = self.XI_ss = self.V3_ss = None
        self.XE_os = self.XI_os = self.V3_os = None
        self.dfobj = dfobj
        self.auxbasis_ri = auxbasis_ri
        self.CTss = CTss
        self.CUss = CUss
        self.CTos = CTos
        self.CUos = CUos
        self.lambd = 1 if lambd is None else lambd

    def _store_res(self, res):
        self.res = res
        self.e_Delta_pD = res['e']
        self.Te_ss = res['Te_ss']
        self.Ue_ss = res['Ue_ss']
        self.Te_os = res['Te_os']
        self.Ue_os = res['Ue_os']
        self.XE_ss = res['XE_ss']
        self.XI_ss = res['XI_ss']
        self.V3_ss = res['V3_ss']
        self.XE_os = res['XE_os']
        self.XI_os = res['XI_os']
        self.V3_os = res['V3_os']
        self.e = self.e_tda + self.e_Delta_pD
        return self.e


class RCISpD(CISpD):
    """Restricted SCS-CIS(D) correction for a CIS/TDA calculation."""

    def kernel(self, CTss=None, CUss=None, CTos=None, CUos=None, lambd=None):
        if CTss is None:
            CTss = self.CTss
        if CUss is None:
            CUss = self.CUss
        if CTos is None:
            CTos = self.CTos
        if CUos is None:
            CUos = self.CUos
        if lambd is None:
            lambd = self.lambd
        self.e_tda = self._tda.e
        self.xy = self._tda.xy
        self.converged = self._tda.converged
        res = _r_scs_cispd(
            self._tda, CTss, CUss, CTos, CUos, lambd,
            dfobj=self.dfobj, auxbasis_ri=self.auxbasis_ri,
            max_memory=self.max_memory)
        return self._store_res(res)

