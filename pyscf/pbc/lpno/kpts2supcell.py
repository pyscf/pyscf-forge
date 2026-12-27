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

"""Translation-symmetric supercell orbitals from k-point orbitals.

The phase matrix and the supercell-to-k transform are those of
``pyscf.pbc.lno.tools``.
"""

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.lno.tools import get_k2s_phase, s2k_mo_coeff
from pyscf.pbc.lpno.tools import guess_frozen
from pyscf.pbc.tools import k2gamma


def get_cell_permutation(kmesh, T, nao_per_cell):
    '''AO index permutation for cell translation by T lattice vectors.

    Returns perm such that C_shifted = C[perm, :] gives the AO coefficients
    translated by T unit cells.
    '''
    kmesh = np.asarray(kmesh)
    grid = lib.cartesian_prod([np.arange(k) for k in kmesh])
    shifted = (grid + grid[T]) % kmesh
    dst = np.ravel_multi_index(tuple(shifted.T), tuple(kmesh))
    return (dst[:, None] * nao_per_cell + np.arange(nao_per_cell)).ravel()


def real_lo_coeff(lo_coeff, tol=1e-8):
    """Return ``lo_coeff`` as a real array, or raise if it is complex or not finite."""
    lo_coeff = np.asarray(lo_coeff)
    if not np.all(np.isfinite(lo_coeff)):
        raise ValueError('lo_coeff has elements that are not finite.')
    if np.iscomplexobj(lo_coeff):
        imag = abs(lo_coeff.imag).max()
        if imag > tol:
            raise ValueError(
                f'lo_coeff must be real, but its imaginary part is up to {imag:.1e}. '
                'The integrals and amplitudes assume real supercell orbitals.')
        lo_coeff = np.asarray(lo_coeff.real, order='C')
    return lo_coeff


def check_frozen_per_kpt(frozen_per_kpt, nocc):
    """Raise unless freezing ``frozen_per_kpt`` bands leaves an occupied band to localize."""
    if frozen_per_kpt < 0 or frozen_per_kpt >= nocc:
        raise ValueError(
            f'frozen_per_kpt={frozen_per_kpt} is out of range for nocc={nocc}.')


def check_translation_invariant_fock(mo_coeff, mo_energy, s_ao, kmesh, nao_per_cell, tol=1e-6):
    """Raise unless ``sum_p |p> e_p <p|`` over supercell orbitals commutes with translations."""
    kmesh = np.asarray(kmesh)
    s_mo = lib.dot(s_ao, mo_coeff)
    eye = np.eye(mo_coeff.shape[1])
    for step in np.eye(3, dtype=int)[kmesh > 1]:
        T = int(np.ravel_multi_index(step, kmesh))
        perm = get_cell_permutation(kmesh, T, nao_per_cell)
        trans = lib.dot(mo_coeff.T, s_mo[perm])
        err = max(abs(lib.dot(trans, trans.T) - eye).max(),
                  abs(lib.dot(trans * mo_energy, trans.T) - np.diag(mo_energy)).max())
        if err > tol:
            raise ValueError(
                'The active supercell orbitals or their energies are not invariant under '
                f'lattice translations (error {err:.1e}). Freeze whole Bloch bands, or every '
                'orbital of a degenerate set.')


def check_translation_symmetric_lo(lo_coeff, kmesh, nao_per_cell, tol=1e-6):
    """Raise unless the orbitals of every cell are the cell-0 orbitals translated to it."""
    ncells = int(np.prod(kmesh))
    nlo = lo_coeff.shape[1]
    if nlo % ncells:
        raise ValueError(
            f'lo_coeff has {nlo} orbitals, which is not a multiple of the '
            f'{ncells} cells in kmesh {list(kmesh)}.')
    nlo_per_cell = nlo // ncells
    ref = lo_coeff[:, :nlo_per_cell]
    for T in range(1, ncells):
        perm = get_cell_permutation(kmesh, T, nao_per_cell)
        err = abs(lo_coeff[perm, T*nlo_per_cell:(T+1)*nlo_per_cell] - ref).max()
        if err > tol:
            raise ValueError(
                f'lo_coeff is not translation-symmetric: the orbitals of cell {T} '
                f'differ from the translated cell-0 orbitals by up to {err:.1e}. '
                'KPNOMP2 and kdOSVMP2 build OSVs and integrals in cell 0 and '
                'translate them, so these orbitals would give a wrong energy with '
                'no other error. Build lo_coeff with make_lo_kpipek(cell, kmf, kpts, '
                'kmesh). Supercell Pipek-Mezey or Boys localization and reordering '
                'orbitals by cell do not keep this symmetry.')


def _check_time_reversal_only(kpts):
    """Raise unless every k-point maps to the IBZ by identity or time reversal."""
    if not all(kpts.ops[op].is_eye for op in np.unique(kpts.stars_ops_bz)):
        raise NotImplementedError(
            'Localized orbitals need k-points reduced by time-reversal symmetry only. '
            'Build them with cell.make_kpts(kmesh, time_reversal_symmetry=True).')


def full_bz_orbitals(kpts, mo_coeff, mo_energy, mo_occ):
    """Return (kpts, mo_coeff, mo_energy, mo_occ) on the full BZ.

    kpts is a symmetry-reduced KPoints object or a plain (nkpts, 3) array,
    which is taken to be the full BZ already.
    """
    if not isinstance(kpts, KPoints):
        return (np.asarray(kpts).reshape(-1, 3), list(mo_coeff), list(mo_energy),
                list(mo_occ))
    return (np.asarray(kpts.kpts), list(kpts.transform_mo_coeff(mo_coeff)),
            list(kpts.transform_mo_energy(mo_energy)),
            list(kpts.transform_mo_occ(mo_occ)))


def make_translation_symmetric_lo(cell, kmf, kpts, kmesh):
    """Build translation-symmetric supercell occupied LOs from Bloch orbitals."""
    if isinstance(kpts, KPoints):
        _check_time_reversal_only(kpts)
    kpts_arr, mo_coeff, _, mo_occ = full_bz_orbitals(
        kpts, kmf.mo_coeff, kmf.mo_energy, kmf.mo_occ)
    cocc_k = [c[:, occ > 0] for c, occ in zip(mo_coeff, mo_occ)]

    nkpts = len(kpts_arr)
    nao = cell.nao_nr()
    nocc_cell = cell.nelectron // 2
    cocc_k = np.asarray(cocc_k)
    phase = get_k2s_phase(cell, kpts_arr, kmesh)
    ncell = phase.shape[0]
    csc = np.einsum('Sk,kmn->Smkn', phase, cocc_k).reshape(
        ncell * nao, nkpts * nocc_cell)
    tvec = k2gamma.translation_vectors_for_kmesh(cell, kmesh)
    u = np.zeros((nkpts * nocc_cell, ncell * nocc_cell), dtype=complex)
    for ik, k in enumerate(kpts_arr):
        for ir, t in enumerate(tvec):
            ph = np.exp(-1j * np.dot(k, t)) / np.sqrt(nkpts)
            for n in range(nocc_cell):
                u[ik * nocc_cell + n, ir * nocc_cell + n] = ph
    w = csc @ u
    assert abs(w.imag).max() < 1e-8
    return np.asarray(w.real, order='C')


def _realize_selfpaired(cell, kpt, c):
    """Return a real S-orthonormal basis of span(c) at a TR-invariant k-point."""
    if np.linalg.norm(c.imag) < 1e-10:
        return c
    s = cell.pbc_intor('int1e_ovlp', kpts=np.reshape(kpt, (1, 3)))[0]
    s = s.real
    nvec = c.shape[1]
    m = np.hstack([c.real, c.imag])
    w = m.T @ s @ m
    e, v = np.linalg.eigh(w)
    idx = np.argsort(e)[::-1][:nvec]
    if e[idx[-1]] < 1e-10 * e[idx[0]]:
        raise RuntimeError(f'TRS realization failed: rank-deficient span at k-point {kpt}')
    q = (m @ v[:, idx]) / np.sqrt(e[idx])
    fid = np.linalg.norm(q.T @ (s @ c)) ** 2 / nvec
    if abs(fid - 1.0) > 1e-8:
        raise RuntimeError(f'TRS realization failed: span fidelity {fid:.12f} != 1 at k-point {kpt}')
    return q.astype(c.dtype)


def enforce_trs_gauge(cell, kpts, mo):
    """Rotate per-k MO blocks to the time-reversal gauge C(-k) = C(k)*."""
    kpts = np.asarray(kpts)
    mo = np.array(mo, copy=True)
    frac = cell.get_scaled_kpts(kpts)

    def key(f):
        return tuple(np.round(np.round(f % 1.0, 8) % 1.0, 6))

    index = {key(f): i for i, f in enumerate(frac)}
    fixed = np.zeros(len(kpts), bool)
    for i in range(len(kpts)):
        if fixed[i]:
            continue
        j = index.get(key(-frac[i]))
        if j is None:
            raise RuntimeError(f'TRS partner of k-point {i} not in mesh')
        if j == i:
            mo[i] = _realize_selfpaired(cell, kpts[i], mo[i])
        else:
            mo[j] = mo[i].conj()
            fixed[j] = True
        fixed[i] = True
    return mo


def make_lo_kpipek(cell, kmf, kpts, kmesh, frozen_per_kpt=None, verbose=0):
    """Generate localized occupied orbitals in the supercell using periodic Pipek-Mezey (kpipek).

    k-points on the full BZ are first rotated to the gauge C(-k) = C(k)* that
    ``KPMReal`` needs. The stability analysis is skipped for a single valence
    band: when every k-point is time-reversal invariant, that band has no
    rotation parameters and the solver fails on the empty trial vector. The
    localization restarts from each instability up to 20 times, then warns and
    returns the last orbitals.

    Args:
        cell : pbc.gto.Cell
        kmf : pbc.scf.KRHF
        kpts : KPoints or ndarray of shape (nkpts, 3)
        kmesh : list or tuple of 3 ints [nx, ny, nz]
        frozen_per_kpt : int, optional
            Number of core orbitals frozen per k-point. If None, PySCF's
            `chemcore` count for the unit cell. It skips cores that a
            pseudopotential or ECP already removes, and freezes nothing on
            Li and Be, so pass 1 per Li or Be atom to freeze their 1s.
        verbose : int, optional
            Verbosity level for localization. Default 0.

    Returns:
        lo_coeff : ndarray of shape (nao_supercell, nlo)
            Localized occupied orbital coefficients in the supercell AO basis.
        kfrozen : int
            Total number of frozen core orbitals across the supercell.
    """
    from pyscf.pbc.lo import kpipek

    if isinstance(kpts, KPoints):
        _check_time_reversal_only(kpts)
        nkpts = kpts.nkpts
        kpts_bz = kpts.kpts
    else:
        kpts_bz = np.asarray(kpts)
        nkpts = len(kpts_bz)

    if frozen_per_kpt is None:
        frozen_per_kpt = guess_frozen(cell)
    nocc = cell.nelectron // 2
    check_frozen_per_kpt(frozen_per_kpt, nocc)
    kfrozen = frozen_per_kpt * nkpts
    mo_val = np.asarray([kmf.mo_coeff[k][:, frozen_per_kpt:nocc]
                         for k in range(len(kmf.mo_coeff))])

    if not isinstance(kpts, KPoints) or len(kpts) == kpts.nkpts:
        mo_val = enforce_trs_gauge(cell, kpts_bz, mo_val)

    mlo = kpipek.KPMReal(cell, mo_val, kpts)
    mlo.verbose = verbose
    mlo.kernel()
    if mo_val.shape[-1] > 1:
        max_restart = 20
        mo, stable = mlo.stability(return_status=True)
        for _ in range(max_restart):
            if stable:
                break
            mlo.kernel(mo)
            mo, stable = mlo.stability(return_status=True)
        if not stable:
            logger.warn(cell, 'kpipek localization is still unstable after %d restarts.',
                        max_restart)

    orbloc = mlo.get_wannier_function()
    im_norm = float(np.linalg.norm(orbloc.imag))
    if im_norm > 1e-4:
        raise RuntimeError(f"Gauge-broken localization: Wannier imag norm {im_norm:.3e} > 1e-4")

    return orbloc.real, kfrozen
