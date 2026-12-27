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

import math
import numbers

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.df import df, mdf
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.mp import kmp2

from .xc import check_kappa

SERIES_X = 1e-4
NEG_DENOM_TOL = 1e-8
OCC_TOL = 1e-8
KPT_TOL = 1e-6
IMAG_TOL = 1e-10
_CONTRACT_CHUNK_ELEMS = 262_144


def as_real(x, name):
    """Return a real float, refusing a non-negligible imaginary part."""
    if np.iscomplexobj(x):
        if abs(x.imag) >= IMAG_TOL:
            raise RuntimeError(f'{name} has a non-negligible imaginary part: {x}')
        x = x.real
    return float(x)


def check_frozen(frozen):
    """Refuse negative frozen counts and indices, booleans, and non-integers.

    PySCF KMP2 counts a negative index as an occupied orbital but removes the
    virtual orbital that NumPy indexing selects. It reads True as 1 and a
    boolean mask as a list of indices.
    """
    if frozen is None:
        return
    if isinstance(frozen, (bool, np.bool_)):
        raise ValueError(f'frozen must be a count or orbital indices, not booleans, got {frozen!r}.')
    if isinstance(frozen, numbers.Integral):
        if int(frozen) < 0:
            raise ValueError(
                f'frozen must not contain negative counts or orbital indices, got {frozen!r}.')
        return
    if not isinstance(frozen, (list, tuple, np.ndarray)):
        raise ValueError(
            f'frozen must be an integer count or integer orbital indices, got {frozen!r}.')
    for group in frozen:
        arr = np.asarray(group)
        if arr.dtype == bool:
            raise ValueError(
                f'frozen must be a count or orbital indices, not booleans, got {frozen!r}.')
        if arr.size > 0 and not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                f'frozen must be an integer count or integer orbital indices, got {frozen!r}.')
        if arr.size > 0 and np.any(arr < 0):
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


def _check_delta_min(delta):
    delta = np.asarray(delta, dtype=float)
    if not delta.size:
        return delta, None
    dmin = float(delta.min())
    if dmin < -NEG_DENOM_TOL:
        raise RuntimeError(
            f'kappa-MP2 found a negative orbital-energy denominator ({dmin:.3g} Ha); '
            'the kappa regularizer diverges exponentially for an inverted reference.')
    if dmin < 0.0:
        return np.maximum(delta, 0.0), 0.0
    return delta, dmin


def _check_delta(delta):
    """Refuse inverted denominators; treat round-off negatives as zero."""
    return _check_delta_min(delta)[0]


def _kappa_g_series(delta, kappa):
    x = kappa * delta
    return (kappa * kappa) * delta * (1.0 - x + (7.0 / 12.0) * x * x - 0.25 * x * x * x)


def _kappa_amp_series(delta, kappa):
    x = kappa * delta
    return kappa * (1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0)


def kappa_g(delta, kappa):
    """(1 - exp(-kappa Delta))^2 / Delta, finite (zero) at Delta = 0."""
    kappa = check_kappa(kappa)
    delta, dmin = _check_delta_min(delta)
    if dmin is None:
        return np.empty(delta.shape, dtype=float)
    if delta.ndim == 0:
        d = float(delta)
        x = kappa * d
        if x <= SERIES_X:
            val = (kappa * kappa) * d * (1.0 - x + (7.0 / 12.0) * x * x - 0.25 * x * x * x)
        else:
            e = np.expm1(-x)
            val = (e * e) / d
        return np.asarray(val, dtype=float)
    if dmin * kappa > SERIES_X:
        out = np.empty_like(delta, dtype=float)
        np.multiply(delta, -kappa, out=out)
        np.expm1(out, out=out)
        np.square(out, out=out)
        np.divide(out, delta, out=out)
        return out
    small = (delta * kappa) <= SERIES_X
    if np.all(small):
        return _kappa_g_series(delta, kappa)
    out = np.empty_like(delta, dtype=float)
    big = ~small
    db = delta[big]
    eb = np.expm1(-kappa * db)
    out[big] = (eb * eb) / db
    out[small] = _kappa_g_series(delta[small], kappa)
    return out


def kappa_amp_factor(delta, kappa):
    """(1 - exp(-kappa Delta)) / Delta, so t2 = -conj((ia|jb)) * factor."""
    kappa = check_kappa(kappa)
    delta, dmin = _check_delta_min(delta)
    if dmin is None:
        return np.empty(delta.shape, dtype=float)
    if delta.ndim == 0:
        d = float(delta)
        x = kappa * d
        if x <= SERIES_X:
            val = kappa * (1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0)
        else:
            val = -np.expm1(-x) / d
        return np.asarray(val, dtype=float)
    if dmin * kappa > SERIES_X:
        out = np.empty_like(delta, dtype=float)
        np.multiply(delta, -kappa, out=out)
        np.expm1(out, out=out)
        np.negative(out, out=out)
        np.divide(out, delta, out=out)
        return out
    small = (delta * kappa) <= SERIES_X
    if np.all(small):
        return _kappa_amp_series(delta, kappa)
    out = np.empty_like(delta, dtype=float)
    big = ~small
    db = delta[big]
    out[big] = -np.expm1(-kappa * db) / db
    out[small] = _kappa_amp_series(delta[small], kappa)
    return out


def _kappa_weights(delta, kappa, with_amp):
    if not with_amp:
        return kappa_g(delta, kappa), None
    delta, dmin = _check_delta_min(delta)
    if dmin is None:
        empty = np.empty(delta.shape, dtype=float)
        return empty, empty.copy()
    if delta.ndim > 0 and dmin * kappa > SERIES_X:
        e = np.empty_like(delta, dtype=float)
        np.multiply(delta, -kappa, out=e)
        np.expm1(e, out=e)
        np.negative(e, out=e)
        af = np.divide(e, delta)
        np.multiply(af, e, out=e)
        return e, af
    return kappa_g(delta, kappa), kappa_amp_factor(delta, kappa)


def _kmp2_occ_block_size(no_i, no_j, nv_a, nv_b, naux, is_diag, itemsize, mem_bytes):
    """Largest number of occupied orbitals per tile that fits in 70% of ``mem_bytes``.

    A tile of n x n occupied orbitals needs n**2 * per_pair bytes for the
    (ia|jb) blocks and n * per_occ bytes for the 3-index slices contracted into
    them, and n is the positive root of n**2 * per_pair + n * per_occ = budget.
    ``naux`` is 0 when the integrals come from ``with_df.ao2mo``.
    """
    if not math.isfinite(mem_bytes):
        return max(no_i, no_j)
    if mem_bytes <= 0:
        return 1
    budget = 0.7 * mem_bytes
    n_buf = 2 if is_diag else 3
    per_pair = max(n_buf * nv_a * nv_b * itemsize, 1)
    nv_slices = nv_a + nv_b if is_diag else nv_a + nv_b + max(nv_a, nv_b)
    per_occ = naux * nv_slices * itemsize
    blk = int(2 * budget / (per_occ + math.sqrt(per_occ**2 + 4 * per_pair * budget)))
    return max(1, min(max(no_i, no_j), blk))


def _accumulate_kmp2_tile(
    ki, kj, ka, kb, i0, j0, g_ab, g_ba, eo_i, eo_j, ev_ab,
    va0, vb0, kappa, same_tile, t2,
):
    is_diag = ka == kb
    with_t2 = t2 is not None
    ni, nv_a, nj, nv_b = g_ab.shape
    g_ab_ij = g_ab.transpose(0, 2, 1, 3)
    g_ba_ij = None if g_ba is None else g_ba.transpose(0, 2, 1, 3)
    sub = max(1, int(math.isqrt(_CONTRACT_CHUNK_ELEMS // max(nv_a * nv_b, 1))))

    direct = 0.0
    exch = 0.0
    for ii0, ii1 in lib.prange(0, ni, sub):
        jj_start = ii0 if same_tile else 0
        i_sl = slice(i0 + ii0, i0 + ii1)
        for jj0, jj1 in lib.prange(jj_start, nj, sub):
            same_sub = same_tile and (ii0 == jj0)
            mirror = (ki != kj) or (not same_sub)
            mult = 2.0 if mirror else 1.0
            j_sl = slice(j0 + jj0, j0 + jj1)
            ab = g_ab_ij[ii0:ii1, jj0:jj1]
            delta = (
                ev_ab[None, None, :, :]
                - eo_i[i_sl, None, None, None]
                - eo_j[None, j_sl, None, None]
            )
            w, af = _kappa_weights(delta, kappa, with_t2)
            ab_w = ab * w
            if is_diag:
                d_blk = -np.vdot(ab, ab_w).real
                x_blk = -np.vdot(ab_w, ab.swapaxes(-1, -2)).real
                if with_t2:
                    amp_ab = -ab.conj() * af
                    t2[ki, kj, ka, i_sl, j_sl, va0:, va0:] = amp_ab
                    if mirror:
                        t2[kj, ki, ka, j_sl, i_sl, va0:, va0:] = amp_ab.transpose(1, 0, 3, 2)
            else:
                if same_tile:
                    bat = g_ab_ij[jj0:jj1, ii0:ii1].swapaxes(0, 1)
                else:
                    bat = g_ba_ij[ii0:ii1, jj0:jj1].swapaxes(-1, -2)
                if same_sub:
                    d_blk = -2.0 * np.vdot(ab, ab_w).real
                    x_blk = -2.0 * np.vdot(ab_w, bat).real
                else:
                    d_blk = -(np.vdot(ab, ab_w).real + np.vdot(bat, bat * w).real)
                    x_blk = -2.0 * np.vdot(ab_w, bat).real
                if with_t2:
                    amp_ab = -ab.conj() * af
                    t2[ki, kj, ka, i_sl, j_sl, va0:, vb0:] = amp_ab
                    if same_sub:
                        t2[ki, ki, kb, i_sl, i_sl, vb0:, va0:] = amp_ab.transpose(1, 0, 3, 2)
                    else:
                        amp_ba_t = -bat.conj() * af
                        t2[ki, kj, kb, i_sl, j_sl, vb0:, va0:] = amp_ba_t.swapaxes(-1, -2)
                        if mirror:
                            t2[kj, ki, kb, j_sl, i_sl, vb0:, va0:] = amp_ab.transpose(1, 0, 3, 2)
                            t2[kj, ki, ka, j_sl, i_sl, va0:, vb0:] = amp_ba_t.swapaxes(0, 1)
            direct += mult * d_blk
            exch += mult * x_blk
    return direct, exch


class KappaKMP2(lib.StreamObject):
    """Restricted k-point kappa-MP2, the regularized form of :class:`pyscf.pbc.mp.KMP2`.

    ``kernel(with_t2=False)`` returns ``(e_corr, t2)`` and sets ``e_corr``,
    ``e_corr_os``, ``e_corr_ss`` and ``t2``. Occupied orbitals are blocked to
    fit ``max_memory``. It has no ``e_tot``, density matrix or other KMP2
    methods. Works with GDF/RSDF (3-index Lov) references, and uses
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
        if with_df_ints:
            Lov = kmp2._init_mp_df_eris(pt)
        fao2mo = with_df.ao2mo

        nonzero_o, nonzero_v = kmp2.padding_k_idx(pt, kind='split')
        eo = [mo_energy[k][:nocc][nonzero_o[k]] for k in range(nkpts)]
        ev = [mo_energy[k][nocc:][nonzero_v[k]] for k in range(nkpts)]
        v_start = [nvir - len(ev[k]) for k in range(nkpts)]
        if not with_df_ints:
            orbo = [mo_coeff[k][:, :len(eo[k])] for k in range(nkpts)]
            orbv = [mo_coeff[k][:, nocc + v_start[k]:] for k in range(nkpts)]

        dtype = np.result_type(*mo_coeff)
        t2 = (np.zeros((nkpts, nkpts, nkpts, nocc, nocc, nvir, nvir), dtype=complex)
              if with_t2 else None)
        mem_bytes = max(self.max_memory - lib.current_memory()[0], 0.0) * 1e6
        inv_nkpts = 1.0 / nkpts
        direct = exchange = 0.0

        for ki in range(nkpts):
            no_i = len(eo[ki])
            if no_i == 0:
                continue
            for kj in range(ki, nkpts):
                no_j = len(eo[kj])
                if no_j == 0:
                    continue
                same_kij = ki == kj
                for ka in range(nkpts):
                    kb = int(kconserv[ki, ka, kj])
                    if ka > kb:
                        continue
                    nv_a, nv_b = len(ev[ka]), len(ev[kb])
                    if nv_a == 0 or nv_b == 0:
                        continue
                    is_diag = ka == kb
                    va0, vb0 = v_start[ka], v_start[kb]
                    ev_ab = ev[ka][:, None] + ev[kb][None, :]

                    if with_df_ints:
                        lov_ia = Lov[ki, ka][:, :no_i, va0:]
                        lov_jb = Lov[kj, kb][:, :no_j, vb0:]
                        naux = naux_ab = lov_ia.shape[0]
                        itemsize = lov_ia.dtype.itemsize
                        if not is_diag:
                            lov_ib = Lov[ki, kb][:, :no_i, vb0:]
                            lov_ja = Lov[kj, ka][:, :no_j, va0:]
                            naux_ba = lov_ib.shape[0]
                            naux = max(naux_ab, naux_ba)
                    else:
                        naux = 0
                        itemsize = dtype.itemsize

                    blk = _kmp2_occ_block_size(
                        no_i, no_j, nv_a, nv_b, naux, is_diag, itemsize, mem_bytes,
                    )

                    for i0, i1 in lib.prange(0, no_i, blk):
                        ni = i1 - i0
                        j_start = i0 if same_kij else 0
                        need_a2 = (not is_diag) and (not same_kij or i1 < no_j)
                        if with_df_ints:
                            a1 = np.ascontiguousarray(lov_ia[:, i0:i1, :]).reshape(
                                naux_ab, ni * nv_a
                            ).T
                            if need_a2:
                                a2 = np.ascontiguousarray(lov_ib[:, i0:i1, :]).reshape(
                                    naux_ba, ni * nv_b
                                ).T
                        for j0, j1 in lib.prange(j_start, no_j, blk):
                            nj = j1 - j0
                            same_tile = same_kij and (i0 == j0)
                            if with_df_ints:
                                b1 = np.ascontiguousarray(lov_jb[:, j0:j1, :]).reshape(
                                    naux_ab, nj * nv_b
                                )
                                g_ab = lib.dot(a1, b1, alpha=inv_nkpts).reshape(
                                    ni, nv_a, nj, nv_b
                                )
                                del b1
                                if is_diag or same_tile:
                                    g_ba = None
                                else:
                                    b2 = np.ascontiguousarray(lov_ja[:, j0:j1, :]).reshape(
                                        naux_ba, nj * nv_a
                                    )
                                    g_ba = lib.dot(a2, b2, alpha=inv_nkpts).reshape(
                                        ni, nv_b, nj, nv_a
                                    )
                                    del b2
                            else:
                                orbs_ab = (
                                    orbo[ki][:, i0:i1], orbv[ka],
                                    orbo[kj][:, j0:j1], orbv[kb],
                                )
                                g_ab = fao2mo(
                                    orbs_ab, (kpts[ki], kpts[ka], kpts[kj], kpts[kb]),
                                    compact=False,
                                ).reshape(ni, nv_a, nj, nv_b)
                                g_ab *= inv_nkpts
                                if is_diag or same_tile:
                                    g_ba = None
                                else:
                                    orbs_ba = (
                                        orbo[ki][:, i0:i1], orbv[kb],
                                        orbo[kj][:, j0:j1], orbv[ka],
                                    )
                                    g_ba = fao2mo(
                                        orbs_ba, (kpts[ki], kpts[kb], kpts[kj], kpts[ka]),
                                        compact=False,
                                    ).reshape(ni, nv_b, nj, nv_a)
                                    g_ba *= inv_nkpts
                            d_t, x_t = _accumulate_kmp2_tile(
                                ki, kj, ka, kb, i0, j0, g_ab, g_ba, eo[ki], eo[kj], ev_ab,
                                va0, vb0, kappa, same_tile, t2,
                            )
                            direct += d_t
                            exchange += x_t
                            del g_ab, g_ba

        self.t2 = t2
        self.e_corr_os = as_real(direct / nkpts, 'kappa-MP2 e_corr_os')
        self.e_corr_ss = as_real((direct - exchange) / nkpts, 'kappa-MP2 e_corr_ss')
        self.e_corr = self.e_corr_os + self.e_corr_ss
        logger.note(self, 'E(%s) = %.15g  kappa = %g',
                    self.__class__.__name__, self.e_corr, kappa)
        return self.e_corr, self.t2
