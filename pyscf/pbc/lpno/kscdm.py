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

"""Gauge-free periodic SCDM-k Wannier localization.

Implements Selected Columns of the Density Matrix for periodic systems
(Damle, Lin & Ying, J. Comput. Phys. 334, 1, 2017) in a Gaussian AO basis.
"""

import numpy as np
import scipy.linalg

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.lpno.tools import guess_frozen
from pyscf.pbc.lpno.kpts2supcell import (
    _check_time_reversal_only,
    full_bz_orbitals,
    get_k2s_phase,
)


def _default_scdm_mesh(cell, max_grids=12000):
    """Choose a compact even real-space grid mesh over the primitive unit cell."""
    lengths = np.linalg.norm(cell.lattice_vectors(), axis=1)
    mesh = [int(np.clip(2 * int(np.ceil(length / 0.8)), 16, 24)) for length in lengths]
    while int(np.prod(mesh)) > max_grids:
        imax = int(np.argmax(mesh))
        if mesh[imax] <= 8:
            break
        mesh[imax] = max(8, mesh[imax] - 2)
    return tuple(mesh)


def _resolve_mesh(cell, mesh):
    if mesh is None:
        return _default_scdm_mesh(cell)
    if np.ndim(mesh) == 0:
        n = int(mesh)
        grid_mesh = (n, n, n)
    else:
        grid_mesh = tuple(int(m) for m in mesh)
    if len(grid_mesh) != 3 or any(m <= 0 for m in grid_mesh):
        raise ValueError(f'mesh must be a positive int or 3 positive ints, got {mesh!r}')
    return grid_mesh


def _build_anchor_grid(cell, mesh):
    """Build candidate unit-cell coordinates: uniform grid plus wrapped nuclear sites."""
    grid_coords = cell.get_uniform_grids(mesh)
    a = cell.lattice_vectors()
    inv_a = np.linalg.inv(a)
    atom_frac = (cell.atom_coords() @ inv_a) % 1.0
    atom_coords = atom_frac @ a
    return np.vstack([grid_coords, atom_coords])


def make_lo_kscdm(cell, kmf, kpts, kmesh, frozen_per_kpt=None, verbose=0, mesh=None):
    """Generate localized occupied orbitals in the supercell using periodic SCDM-k.

    Selects ``nval`` real-space columns at Gamma by column-pivoted QR (weighted
    by the valence density fraction when core orbitals are frozen), then
    projects and symmetrically orthonormalizes the active valence Bloch
    orbitals onto those columns at every k-point in the full Brillouin zone.
    Because the polar factor at each k-point is invariant under arbitrary per-k
    unitary gauge changes and preserves time-reversal conjugation, the
    resulting Wannier functions are deterministic, real, orthonormal, and
    translation-symmetric without iterative optimization.

    Args:
        cell : pbc.gto.Cell
        kmf : pbc.scf.KRHF
        kpts : KPoints or ndarray of shape (nkpts, 3)
        kmesh : list or tuple of 3 ints [nx, ny, nz]
        frozen_per_kpt : int, optional
            Number of core orbitals frozen per k-point. If None, PySCF's
            `chemcore` count for the unit cell via `guess_frozen(cell)`. It
            skips cores that a pseudopotential or ECP already removes, and
            freezes nothing on Li and Be, so pass 1 per Li or Be atom to
            freeze their 1s.
        verbose : int, optional
            Verbosity level for logging. Default 0.
        mesh : int or sequence of 3 ints, optional
            Real-space uniform grid dimensions in the primitive cell used for
            anchor column selection. If None, chosen automatically from the
            lattice vectors.

    Returns:
        lo_coeff : ndarray of shape (nao_supercell, nlo)
            Real, translation-symmetric localized occupied orbital coefficients
            in the supercell AO basis.
        kfrozen : int
            Total number of frozen core orbitals across the supercell.
    """
    log = logger.new_logger(cell, verbose)

    if isinstance(kpts, KPoints):
        _check_time_reversal_only(kpts)

    kpts_bz, mo_coeff, _, mo_occ = full_bz_orbitals(
        kpts, kmf.mo_coeff, kmf.mo_energy, kmf.mo_occ)
    nkpts = len(kpts_bz)
    if int(np.prod(kmesh)) != nkpts:
        raise ValueError(
            f'kmesh {list(kmesh)} implies {int(np.prod(kmesh))} k-points, '
            f'but got {nkpts}.')

    scaled_k = cell.get_scaled_kpts(kpts_bz)
    scaled_k = scaled_k - np.round(scaled_k)
    k_norms = np.linalg.norm(scaled_k, axis=1)
    anchor = int(np.argmin(k_norms))
    if k_norms[anchor] > 1e-6:
        raise NotImplementedError(
            'SCDM-k localization requires a Gamma-inclusive k-point mesh.')

    for occ in mo_occ:
        occ_arr = np.asarray(occ)
        if not np.all((np.abs(occ_arr) <= 1e-8) | (np.abs(occ_arr - 2.0) <= 1e-8)):
            raise NotImplementedError(
                'SCDM-k localization requires closed-shell integer occupations '
                '(0 or 2); smeared or fractional occupations are not supported.')

    nocc_set = {int(np.count_nonzero(np.asarray(occ) > 1.0)) for occ in mo_occ}
    if len(nocc_set) != 1:
        raise NotImplementedError(
            'SCDM-k localization requires a constant number of occupied bands '
            'across k-points.')
    nocc = nocc_set.pop()

    if frozen_per_kpt is None:
        frozen_per_kpt = int(guess_frozen(cell))
    frozen_per_kpt = int(frozen_per_kpt)
    if frozen_per_kpt < 0 or frozen_per_kpt >= nocc:
        raise ValueError(
            f'frozen_per_kpt={frozen_per_kpt} is out of range for nocc={nocc}.')

    kfrozen = frozen_per_kpt * nkpts
    nval = nocc - frozen_per_kpt
    nao = cell.nao_nr()
    mo_val = [c[:, frozen_per_kpt:nocc] for c in mo_coeff]

    grid_mesh = _resolve_mesh(cell, mesh)
    coords = _build_anchor_grid(cell, grid_mesh)

    ao_anchor = cell.pbc_eval_gto('GTOval', coords, kpt=kpts_bz[anchor])
    psi_val = ao_anchor @ mo_val[anchor]

    if frozen_per_kpt > 0:
        psi_core = ao_anchor @ mo_coeff[anchor][:, :frozen_per_kpt]
        rho_val = np.sum(np.abs(psi_val) ** 2, axis=1)
        rho_core = np.sum(np.abs(psi_core) ** 2, axis=1)
        denom = rho_val + rho_core
        f_val = np.where(denom > 0.0, rho_val / np.maximum(denom, 1e-30), 0.0)
        psi_qr = (psi_val * f_val[:, None]).conj().T
    else:
        psi_qr = psi_val.conj().T

    _, _, piv = scipy.linalg.qr(psi_qr, pivoting=True)
    sel_coords = coords[piv[:nval]]

    ao_sel = cell.pbc_eval_gto('GTOval', sel_coords, kpts=kpts_bz)
    c_tilde = np.empty((nkpts, nao, nval), dtype=np.complex128)
    min_cond = np.inf
    for ik in range(nkpts):
        m = (ao_sel[ik] @ mo_val[ik]).conj().T
        u, s, vh = scipy.linalg.svd(m)
        if s[0] == 0.0 or s[-1] / s[0] < 1e-10:
            raise RuntimeError(
                f'SCDM-k projection matrix is nearly singular at k-point {ik} '
                f'(sigma_min/sigma_max = {s[-1] / max(s[0], 1e-30):.3e}).')
        min_cond = min(min_cond, float(s[-1] / s[0]))
        c_tilde[ik] = mo_val[ik] @ (u @ vh)

    phase = get_k2s_phase(cell, kpts_bz, kmesh)
    w_sc = lib.einsum('Rk,kmn,Tk->RmTn', phase, c_tilde, phase.conj()).reshape(
        nkpts * nao, nkpts * nval)

    im_norm = float(np.linalg.norm(w_sc.imag))
    log.info(
        'SCDM-k localization: mesh=%s nval=%d frozen_per_kpt=%d '
        'min(s_min/s_max)=%.3f im_norm=%.3e',
        grid_mesh, nval, frozen_per_kpt, min_cond, im_norm)
    if min_cond < 1e-4:
        log.warn('SCDM-k projection matrix is poorly conditioned '
                 '(min sigma_min/sigma_max = %.3e).', min_cond)
    if im_norm > 1e-4:
        raise RuntimeError(
            f'Gauge-broken localization: Wannier imag norm {im_norm:.3e} > 1e-4')

    return np.asarray(w_sc.real, dtype=np.float64, order='C'), kfrozen
