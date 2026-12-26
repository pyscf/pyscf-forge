#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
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
#

"""kappa-regularized k-point MP2 (Lee and Head-Gordon, JCTC 2018, 14, 5203).

Each MP2 denominator 1/Delta is replaced by (1 - exp(-kappa Delta))^2 / Delta,
with Delta = e_a + e_b - e_i - e_j. Large kappa recovers MP2. The integrals,
frozen orbitals and k-point padding come from PySCF KMP2, so only the energy
denominators differ from PySCF.
"""
from __future__ import annotations

import numbers

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.lib.parameters import LARGE_DENOM
from pyscf.pbc.df import df, mdf
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.mp import kmp2

from .xc import check_kappa

SERIES_X = 1e-4
NEG_DENOM_TOL = 1e-8
OCC_TOL = 1e-8
KPT_TOL = 1e-6
IMAG_TOL = 1e-10


def as_real(x, name):
    """Return a real float, refusing a non-negligible imaginary part."""
    if np.iscomplexobj(x):
        if abs(x.imag) >= IMAG_TOL:
            raise RuntimeError(f'{name} has a non-negligible imaginary part: {x}')
        x = x.real
    return float(x)


def check_frozen(frozen):
    """Refuse negative frozen counts and indices, and booleans.

    PySCF KMP2 counts a negative index as an occupied orbital but removes the
    virtual orbital that NumPy indexing selects. It reads True as 1 and a
    boolean mask as a list of indices.
    """
    if frozen is None:
        return
    groups = [frozen] if isinstance(frozen, (numbers.Integral, np.bool_)) else frozen
    if any(np.asarray(group).dtype == bool for group in groups):
        raise ValueError(f'frozen must be a count or orbital indices, not booleans, got {frozen!r}.')
    if any(np.any(np.asarray(group) < 0) for group in groups):
        raise ValueError(
            f'frozen must not contain negative counts or orbital indices, got {frozen!r}.')


def has_fractional_occ(mo_occ):
    """Whether any orbital is neither empty nor doubly occupied."""
    return any(
        np.any((abs(np.asarray(occ)) > OCC_TOL) & (abs(np.asarray(occ) - 2) > OCC_TOL))
        for occ in mo_occ)


def check_time_reversal_only(kpts, name):
    """Refuse a KPoints object reduced by space-group operations."""
    if len(kpts.ops) != 1 or not kpts.ops[0].is_eye:
        raise NotImplementedError(
            f'{name} supports KPoints reduced by time-reversal symmetry only; build them '
            'with cell.make_kpts(kmesh, time_reversal_symmetry=True).')


def momentum_conservation(cell, kpts):
    """Return ``kconserv[ki, ka, kj] = kb`` with ki - ka + kj - kb a reciprocal lattice vector.

    The map follows the coordinates of ``kpts``, so any ordering of a uniform
    mesh works. PySCF ``get_kconserv`` assumes the ordering of
    ``cell.make_kpts`` and points unmatched triples to k-point 0.
    """
    kpts = np.asarray(kpts, dtype=float).reshape(-1, 3)
    if len(kpts) == 0:
        raise ValueError('kpts must contain at least one k-point.')
    scaled = cell.get_scaled_kpts(kpts)
    offsets = scaled - scaled[0]
    differences = offsets[:, None] - offsets
    difference_index = np.zeros(differences.shape[:2], dtype=int)
    matches = np.zeros_like(difference_index)
    for k, offset in enumerate(offsets):
        gap = differences - offset
        hit = np.all(abs(gap - np.rint(gap)) < KPT_TOL, axis=-1)
        difference_index[hit] = k
        matches += hit
    if matches.max() > 1:
        raise ValueError(
            'kpts contains k-points that are equal up to a reciprocal lattice vector; '
            'k-point MP2 needs each k-point once.')
    if matches.min() == 0:
        raise ValueError(
            'kpts is not closed under momentum conservation: some ki - ka + kj is not in '
            'the list. k-point MP2 needs a complete uniform mesh, which may be shifted.')
    minus = difference_index[0]
    return difference_index[difference_index][:, :, minus]


def _drop_placeholder_orbitals(kmf):
    """Remove the zero columns that stand for linearly dependent functions in ``kmf.mo_coeff``.

    PySCF KSCF pads the orbitals of every k-point up to ``nao`` with zero columns
    at energy 1e30, which PySCF KMP2 does not handle. ``kmf`` is not changed.
    """
    valid = [np.any(np.asarray(c) != 0, axis=0) for c in kmf.mo_coeff]
    if all(np.all(v) for v in valid):
        return kmf
    kmf = kmf.copy()
    kmf.mo_coeff, kmf.mo_energy, kmf.mo_occ = (
        [np.asarray(x)[..., v] for x, v in zip(xs, valid)]
        for xs in (kmf.mo_coeff, kmf.mo_energy, kmf.mo_occ))
    return kmf


def closed_shell_kmf(kmf, name):
    """Check that ``kmf`` has 0/2 occupations and return it ready for k-point MP2.

    The result is on the full Brillouin zone and has no placeholder orbitals.
    """
    if has_fractional_occ(kmf.mo_occ):
        raise RuntimeError(
            f'{name} needs orbital occupations of 0 or 2, but the reference has '
            'fractional occupations.')
    if isinstance(kmf.kpts, KPoints):
        check_time_reversal_only(kmf.kpts, name)
        kmf = kmf.to_khf()
    return _drop_placeholder_orbitals(kmf)


def configure_kmp2(pt):
    """Give a PySCF KMP2 object an order-independent momentum map and complete integrals.

    The 3-index (L|ov) route leaves out the negative part of the 2D Coulomb
    metric and the plane-wave part of MDF, which is a subclass of GDF. Both use
    ``with_df.ao2mo``.
    """
    cell = pt._scf.cell
    kconserv = momentum_conservation(cell, pt.kpts)
    if not np.array_equal(kconserv, pt.khelper.kconserv):
        pt.khelper.kconserv = kconserv
        pt.khelper.build_symm_map()
    if cell.dimension == 2 or isinstance(pt._scf.with_df, mdf.MDF):
        pt.with_df_ints = False
    return pt


def _check_delta(delta):
    """Refuse inverted denominators; treat round-off negatives as zero."""
    delta = np.asarray(delta, dtype=float)
    if delta.size and delta.min() < -NEG_DENOM_TOL:
        raise RuntimeError(
            f'kappa-MP2 found a negative orbital-energy denominator ({delta.min():.3g} Ha); '
            'the kappa regularizer diverges exponentially for an inverted reference.')
    return np.maximum(delta, 0.0)


def kappa_g(delta, kappa):
    """(1 - exp(-kappa Delta))^2 / Delta, finite (zero) at Delta = 0."""
    delta = _check_delta(delta)
    x = kappa * delta
    small = x <= SERIES_X
    xs = np.where(small, x, 0.0)
    series = kappa**2 * delta * (1.0 - xs + (7.0 / 12.0) * xs**2 - 0.25 * xs**3)
    big = np.where(small, 1.0, delta)
    return np.where(small, series, (-np.expm1(-np.where(small, 1.0, x))) ** 2 / big)


def kappa_amp_factor(delta, kappa):
    """(1 - exp(-kappa Delta)) / Delta, so t2 = -conj((ia|jb)) * factor."""
    delta = _check_delta(delta)
    x = kappa * delta
    small = x <= SERIES_X
    xs = np.where(small, x, 0.0)
    series = kappa * (1.0 - 0.5 * xs + xs**2 / 6.0 - xs**3 / 24.0)
    big = np.where(small, 1.0, delta)
    return np.where(small, series, -np.expm1(-np.where(small, 1.0, x)) / big)


def _pair_denominators(pt, mo_energy):
    """e_a(ka) - e_i(ki) for all k-point pairs.

    Padded orbitals carry zero integrals and get a huge denominator, as in
    PySCF.
    """
    nocc, nkpts = pt.nocc, pt.nkpts
    occ_idx, vir_idx = kmp2.padding_k_idx(pt, kind='split')
    dia = np.full((nkpts, nkpts, nocc, pt.nmo - nocc), LARGE_DENOM)
    for ki in range(nkpts):
        for ka in range(nkpts):
            idx = np.ix_(occ_idx[ki], vir_idx[ka])
            dia[ki, ka][idx] = (mo_energy[ka][None, nocc:] - mo_energy[ki][:nocc, None])[idx]
    return dia


def _check_memory(pt, with_df_ints, with_t2):
    """Raise MemoryError if the arrays of kappa-MP2 exceed ``pt.max_memory``.

    This is the estimate of the PySCF KMP2 kernel without occupied blocking,
    which holds the same arrays.
    """
    nocc, nkpts = pt.nocc, pt.nkpts
    nvir = pt.nmo - nocc
    mem_usage = nkpts * (nocc * nvir)**2 * 16 / 1e6
    if with_df_ints:
        with_df = pt._scf.with_df
        naux = with_df.get_naoaux() if with_df.auxcell is None else with_df.auxcell.nao_nr()
        mem_usage += nkpts**2 * naux * nocc * nvir * 16 / 1e6
    if with_t2:
        mem_usage += nkpts**3 * (nocc * nvir)**2 * 16 / 1e6
    mem_avail = pt.max_memory - lib.current_memory()[0]
    if mem_usage > mem_avail:
        raise MemoryError('Insufficient memory! kappa-MP2 memory usage %d MB (currently available %d MB)'
                          % (mem_usage, mem_avail))


class KappaKMP2(lib.StreamObject):
    """Restricted k-point kappa-MP2, the regularized form of :class:`pyscf.pbc.mp.KMP2`.

    ``kernel(with_t2=False)`` returns ``(e_corr, t2)`` and sets ``e_corr``,
    ``e_corr_os``, ``e_corr_ss`` and ``t2``. It has no ``e_tot``, density matrix
    or other KMP2 methods. Works with GDF/RSDF (3-index Lov) references, and uses
    ``with_df.ao2mo`` for FFTDF, MDF and 2D cells. ``mf.kpts`` is a complete
    uniform mesh in any order, or a KPoints object reduced by time-reversal
    symmetry only. Amplitudes are indexed by the k-points of the full Brillouin
    zone.
    """
    _keys = {'mol', 'kappa', 'frozen', 'e_corr', 'e_corr_os', 'e_corr_ss', 't2'}

    def __init__(self, mf, kappa, frozen=None):
        if kappa is None:
            raise ValueError('KappaKMP2 needs a kappa; use pyscf.pbc.mp.KMP2 for plain MP2.')
        check_frozen(frozen)
        self._scf = mf
        self.mol = mf.mol
        self.kappa = check_kappa(kappa)
        self.frozen = frozen
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.max_memory = mf.max_memory
        self.e_corr = self.e_corr_os = self.e_corr_ss = self.t2 = None

    def _new_kmp2(self):
        check_frozen(self.frozen)
        kmf = closed_shell_kmf(self._scf, self.__class__.__name__)
        pt = configure_kmp2(kmp2.KMP2(kmf, frozen=self.frozen))
        pt.verbose = self.verbose
        pt.stdout = self.stdout
        pt.max_memory = self.max_memory
        return pt

    def kernel(self, with_t2=False):
        kappa = check_kappa(self.kappa)
        pt = self._new_kmp2()
        mo_coeff, mo_energy = kmp2._add_padding(pt, pt.mo_coeff, pt.mo_energy)
        nocc, nkpts = pt.nocc, pt.nkpts
        nvir = pt.nmo - nocc
        kpts = pt.kpts
        kconserv = pt.khelper.kconserv
        with_df = pt._scf.with_df
        with_df_ints = (pt.with_df_ints and isinstance(with_df, df.GDF)
                        and not isinstance(with_df, mdf.MDF))
        _check_memory(pt, with_df_ints, with_t2)
        if with_df_ints:
            Lov = kmp2._init_mp_df_eris(pt)
        dia = _pair_denominators(pt, mo_energy)

        oovv = np.zeros((nkpts, nocc, nocc, nvir, nvir), dtype=np.result_type(*mo_coeff))
        t2 = None
        if with_t2:
            t2 = np.zeros((nkpts, nkpts, nkpts, nocc, nocc, nvir, nvir), dtype=complex)
        direct = exchange = 0.0
        for ki in range(nkpts):
            for kj in range(nkpts):
                for ka in range(nkpts):
                    kb = kconserv[ki, ka, kj]
                    if with_df_ints:
                        oovv[ka] = lib.einsum('Lia,Ljb->ijab', Lov[ki, ka], Lov[kj, kb]) / nkpts
                    else:
                        orbs = (mo_coeff[ki][:, :nocc], mo_coeff[ka][:, nocc:],
                                mo_coeff[kj][:, :nocc], mo_coeff[kb][:, nocc:])
                        ovov = with_df.ao2mo(
                            orbs, (kpts[ki], kpts[ka], kpts[kj], kpts[kb]), compact=False)
                        oovv[ka] = ovov.reshape(nocc, nvir, nocc, nvir).transpose(0, 2, 1, 3) / nkpts
                for ka in range(nkpts):
                    kb = kconserv[ki, ka, kj]
                    delta = dia[ki, ka][:, None, :, None] + dia[kj, kb][None, :, None, :]
                    weighted = kappa_g(delta, kappa) * oovv[ka].conj()
                    direct -= np.sum(weighted * oovv[ka])
                    exchange -= np.sum(weighted * oovv[kb].transpose(0, 1, 3, 2))
                    if with_t2:
                        t2[ki, kj, ka] = -oovv[ka].conj() * kappa_amp_factor(delta, kappa)

        self.t2 = t2
        self.e_corr_os = as_real(direct / nkpts, 'kappa-MP2 e_corr_os')
        self.e_corr_ss = as_real((direct - exchange) / nkpts, 'kappa-MP2 e_corr_ss')
        self.e_corr = self.e_corr_os + self.e_corr_ss
        logger.note(self, 'E(%s) = %.15g  kappa = %g',
                    self.__class__.__name__, self.e_corr, kappa)
        return self.e_corr, self.t2
