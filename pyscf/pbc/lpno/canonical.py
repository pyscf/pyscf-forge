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

"""k-point canonical views of periodic local MP2 amplitudes.

A local method describes its amplitudes as pair blocks ``(i, j, t, ca, cb)``
from ``mp.pair_data`` (see :class:`pyscf.pbc.lpno.pair_data.PairData`), which
the method keeps when ``mp.keep_pair_data = True``. ``i``
is a reference-cell LO, ``j`` is any supercell LO, and ``t[p, q]`` is
``T^{ij}_{ab}`` with ``a`` expanded in the columns of ``ca`` and ``b`` in the
columns of ``cb``. Both bases are coefficients over the supercell canonical
virtual orbitals ``mp.split_mo_coeff()[2]``. The supercell is the Gamma-point
supercell, so ``t``, ``ca`` and ``cb`` are real.

Strong pairs have coupled amplitudes. Weak pairs carry their semicanonical
amplitudes, which are decoupled from every other pair. Distant pairs carry
no stored amplitudes. Their dipole-model amplitudes enter the density only,
as the unrelaxed prescreening density of the local method.

Translation symmetry fixes every pair whose first LO lies outside the
reference cell, and it turns the sum over those translations into a factor
of ``nkpts`` on the k-point diagonal.
"""

import numpy as np

from pyscf import lib
from pyscf.mp import mp2
from pyscf.pbc.lpno.kpts2supcell import get_k2s_phase
from pyscf.pbc.lpno.kref import SupercellGeometry

einsum = lib.einsum


def bloch_projectors(mp):
    '''Overlaps between the local orbitals and the active Bloch orbitals.

    The Bloch orbitals are ``mp._kscf.mo_coeff`` normalized over the
    supercell, the same orbitals and gauge that KMP2 on ``mp._kscf`` uses.

    Returns:
        occ : (nlo, nkpts, nocc) ndarray, ``<lo_I | psi_{k,i}>``
        vir : (nkpts, nvir, nvir_sc) ndarray, ``<psi_{k,a} | vir_A>``
    '''
    kmf = mp._kscf
    cell = kmf.cell
    nkpts = len(kmf.kpts)
    phase = get_k2s_phase(cell, kmf.kpts, mp.kmesh)
    ncell, nao = phase.shape[0], cell.nao_nr()

    nocc_k = {int(np.count_nonzero(occ > 0)) for occ in kmf.mo_occ}
    if len(nocc_k) != 1:
        raise NotImplementedError('k-points with different numbers of occupied orbitals')
    nocc_k = nocc_k.pop()
    nfrozen_k = nocc_k - mp.nlo_per_cell
    vir_sc = mp.split_mo_coeff()[2]
    if len({np.shape(c)[1] for c in kmf.mo_coeff}) != 1:
        raise NotImplementedError('k-points with different numbers of virtual orbitals')
    nvir = kmf.mo_coeff[0].shape[1] - nocc_k
    if vir_sc.shape[1] != nkpts * nvir:
        raise NotImplementedError('frozen virtual orbitals')

    s_lo = lib.dot(mp.s1e, mp.lo_coeff).reshape(ncell, nao, -1)
    s_vir = lib.dot(mp.s1e, vir_sc).reshape(ncell, nao, -1)
    occ = np.empty((mp.nlo, nkpts, mp.nlo_per_cell), dtype=np.complex128)
    vir = np.empty((nkpts, nvir, vir_sc.shape[1]), dtype=np.complex128)
    for k, c in enumerate(kmf.mo_coeff):
        occ[:, k] = einsum('R,RuI,um->Im', phase[:, k], s_lo, c[:, nfrozen_k:nocc_k])
        vir[k] = einsum('R,ua,RuA->aA', phase[:, k].conj(), c[:, nocc_k:].conj(), s_vir)

    gram = einsum('Ikm,Ikn->kmn', occ.conj(), occ)
    if abs(gram - np.eye(mp.nlo_per_cell)).max() > 1e-6:
        raise ValueError('lo_coeff does not span the active occupied Bloch orbitals '
                         'of each k-point (frozen core must be the lowest bands)')
    return occ, vir


def _pair_blocks(mp, t2):
    data = mp.pair_data
    if data is None:
        if not mp.keep_pair_data:
            raise RuntimeError(
                'The pair bases are not stored. Set mp.keep_pair_data = True '
                'and run kernel() again.')
        raise RuntimeError('Run kernel() first.')
    if t2 is None:
        t2 = mp.t2 if mp.t2 is not None else data.t2
    if t2 is None:
        raise RuntimeError('Run kernel() first.')
    return list(data.strong_blocks(t2)), list(data.weak_blocks())


def to_canonical_t2(mp, t2=None):
    '''Dense t2 in the KMP2 layout, built from the local pair amplitudes.

    Needs ``mp.keep_pair_data = True`` before ``mp.kernel()``.

    Args:
        t2 : local pair amplitudes in the layout of ``mp.t2``. Default is ``mp.t2``.

    Returns an array of shape (nkpts, nkpts, nkpts, nocc, nocc, nvir, nvir)
    indexed ``[ki, kj, ka, i, j, a, b]``, in the orbitals of ``mp._kscf``.
    It can seed ``KRCCSD(mp._kscf).kernel(t1=t1, t2=t2)``. PySCF needs an
    explicit t1 (zeros) when t2 is given. For a time-reversal reduced input,
    ``mp._kscf`` is the full-BZ expansion that the local method built, so the
    result follows that object's k-point order and MO gauge.

    The strong pairs of KPNOMP2 (the near pairs of kdOSVMP2) and the weak
    pairs of KPNOMP2 contribute. Distant pairs and the PNO truncation
    remainder are zero in t2, although the distant pairs are in the density.
    The MP2 energy of this t2 is therefore ``mp.e_corr`` minus the
    distant-pair energy and the PNO truncation energy. When ``mp.kappa`` is
    set on KPNOMP2, ``t2`` carries a single damping factor
    ``(1 - exp(-kappa * D)) / D`` while ``mp.e_corr`` carries two factors
    ``(1 - exp(-kappa * D))**2 / D``, so the bare MP2 energy contracted from
    ``to_canonical_t2`` differs from ``mp.e_corr``.

    Memory: the result takes 16 * nkpts**3 * nocc**2 * nvir**2 bytes, the
    same as KMP2.t2. The Bloch projectors take 16 * nkpts * nvir * nvir_sc
    bytes, and each pair uses a 16 * nkpts**2 * nvir**2 byte buffer.
    '''
    occ, vir = bloch_projectors(mp)
    nkpts, nvir = vir.shape[:2]
    nocc = occ.shape[2]
    geometry = SupercellGeometry(mp._kscf.cell, mp.kmesh)
    ka = np.arange(nkpts)

    out = np.zeros((nkpts,) * 3 + (nocc, nocc, nvir, nvir), dtype=np.complex128)
    strong, weak = _pair_blocks(mp, t2)
    for i, j, t, ca, cb in strong + weak:
        tab = einsum('kap,pq,lbq->klab', vir @ ca, t, vir @ cb)
        tab *= nkpts
        oij = einsum('xm,yn->xymn', occ[i], occ[j])
        for ki in range(nkpts):
            for kj in range(nkpts):
                kb = geometry.cell_sub[geometry.cell_add[ki, kj], ka]
                out[ki, kj] += oij[ki, kj][None, :, :, None, None] * tab[ka, kb][:, None, None]
    return out


def _occ_overlap_term(t1, a1, b1, t2, a2, b2):
    direct = lib.dot(lib.dot(a1.T, a2), t2) @ lib.dot(b2.T, b1)
    exchange = lib.dot(lib.dot(b1.T, a2), t2) @ lib.dot(b2.T, a1)
    return 2 * np.sum(t1 * direct) - np.sum(t1.T * exchange)


def _gamma1_intermediates(mp, t2=None):
    '''Unrelaxed MP2 doo and dvv per k-point, matching kmp2._gamma1_intermediates.

    The occupied block couples strong pairs that share their first LO. That
    first LO is placed in the reference cell, so only stored pairs are read.
    A weak pair is decoupled, so it contributes only to the diagonal of that
    block, through its own amplitudes. The virtual block is a sum of
    single-pair terms. The distant pairs add the density that
    ``mp.pair_data`` accumulated from their dipole-model amplitudes.
    '''
    occ, vir = bloch_projectors(mp)
    nkpts = vir.shape[0]
    nlo_per_cell = mp.nlo_per_cell

    strong, weak = _pair_blocks(mp, t2)
    dvv_ref = 0
    for _, _, t, ca, cb in strong + weak:
        tca = lib.dot(t.T, lib.dot(ca.T, ca))
        tcb = lib.dot(lib.dot(cb.T, ca), t)
        dvv_ref = dvv_ref + 2 * cb @ tca @ t @ cb.T - ca @ t @ tcb @ cb.T

    by_first = [[] for _ in range(nlo_per_cell)]
    for i, j, t, ca, cb in strong:
        by_first[i].append((j, t, ca, cb))
    weak_by_first = [[] for _ in range(nlo_per_cell)]
    for i, j, t, ca, cb in weak:
        weak_by_first[i].append((j, t, ca, cb))
    doo = 0
    for row, weak_row in zip(by_first, weak_by_first):
        f = np.zeros((mp.nlo, mp.nlo))
        for j1, t1, a1, b1 in row:
            for j2, t2_, a2, b2 in row:
                f[j1, j2] = _occ_overlap_term(t1, a1, b1, t2_, a2, b2)
        for j, t, ca, cb in weak_row:
            f[j, j] += _occ_overlap_term(t, ca, cb, t, ca, cb)
        doo = doo + einsum('Ikm,IJ,Jkn->kmn', occ.conj(), f, occ)
    data = mp.pair_data
    if data.dist_dvv is not None:
        doo = doo + einsum('Ikm,I,Ikn->kmn', occ.conj(), data.dist_doo, occ)
        dvv_ref = dvv_ref + data.dist_dvv

    dvv = einsum('kaA,AB,kbB->kab', vir, dvv_ref, vir.conj())
    return -doo * nkpts, dvv * nkpts


def make_rdm1(mp, t2=None, kind='compact'):
    '''Unrelaxed MP2 one-particle density per k-point, in the KMP2.make_rdm1 layout.

    Needs ``mp.keep_pair_data = True`` before ``mp.kernel()``. Returns a list
    of nkpts arrays in the active MO basis of ``mp._kscf``, occupied block
    first. All k-points have the same number of orbitals, so
    ``kind='compact'`` and ``kind='padded'`` give the same result. The same
    pairs contribute as in :func:`to_canonical_t2`, and no dense t2 is built.

    With ``mp.kappa``, this is the density of the regularized amplitudes. It is
    not the derivative of the kappa-MP2 energy, which has further terms from
    the regularizer.

    Memory: the Bloch projectors (16 * nkpts * nvir * nvir_sc bytes), one
    nvir_sc x nvir_sc and one nlo x nlo real matrix. The occupied block costs
    one overlap product for every two stored pairs that share their first LO.
    '''
    if kind not in ('compact', 'padded'):
        raise ValueError("The 'kind' argument should be either 'compact' or 'padded'")
    doo, dvv = _gamma1_intermediates(mp, t2)
    nocc, nvir = doo.shape[1], dvv.shape[1]
    dm1 = []
    for oo, vv in zip(doo, dvv):
        d = np.zeros((nocc + nvir,) * 2, dtype=np.complex128)
        d[:nocc, :nocc] = oo + np.eye(nocc)
        d[nocc:, nocc:] = vv
        dm1.append(d + d.conj().T)
    return dm1


def _make_supercell_rdm1(mp, t2=None):
    '''make_rdm1 in the supercell active MO basis, as MP2.make_rdm1(with_frozen=False).'''
    occ, vir = bloch_projectors(mp)
    nocc = occ.shape[2]
    occ_sc = mp.split_mo_coeff()[1]
    lo_to_occ_sc = lib.dot(mp.lo_coeff.T, lib.dot(mp.s1e, occ_sc))
    dm_sc = 0
    for k, dm in enumerate(make_rdm1(mp, t2)):
        proj = np.zeros((dm.shape[0], occ_sc.shape[1] + vir.shape[2]), dtype=np.complex128)
        proj[:nocc, :occ_sc.shape[1]] = lib.dot(occ[:, k].conj().T, lo_to_occ_sc)
        proj[nocc:, occ_sc.shape[1]:] = vir[k]
        dm_sc = dm_sc + proj.conj().T @ dm @ proj
    return dm_sc.real


def make_fno(mp, thresh=1e-6, pct_occ=None, nvir_act=None, t2=None):
    '''Frozen natural orbitals of the supercell, as molecular MP2.make_fno.

    PySCF has no k-point make_fno, so this follows pyscf.mp.mp2.make_fno for
    the Gamma-point supercell ``mp._scf``. The virtual density comes from
    :func:`make_rdm1`, so the same pairs contribute, and it needs
    ``mp.keep_pair_data = True`` as well.

    Returns:
        frozen : ndarray of supercell MO indices to freeze
        no_coeff : (nao_sc, nmo_sc) ndarray of semicanonical NOs in the supercell AO basis
    '''
    dm_sc = _make_supercell_rdm1(mp, t2)
    sc = lib.view(mp, mp2.MP2)
    sc.mol, sc._scf, sc.mo_coeff = mp.mol, mp._scf, mp.mo_coeff
    sc.make_rdm1 = lambda t2=None, with_frozen=False: dm_sc
    return mp2.make_fno(sc, thresh=thresh, pct_occ=pct_occ, nvir_act=nvir_act)
