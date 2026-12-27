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

"""Periodic PAO construction and translated domain helpers."""

from functools import reduce

import numpy as np
from pyscf import lib
from pyscf.lib import logger

from pyscf.pbc.lno.tools import zdotCNtoR
from pyscf.pbc.lpno.domain import get_bp_domain
from pyscf.pbc.lpno.kpair_domain import (
    BlockToeplitzOSVTable,
    PeriodicPairIndex,
    collapse_pair_mask_to_ref,
)
from pyscf.pbc.lpno.kpts2supcell import get_k2s_phase
from pyscf.pbc.lpno.kref import BlockToeplitzMatrix, SupercellGeometry, kspace_to_ref_blocks
from pyscf.pbc.lpno.osv import get_osv1
from pyscf.pbc.lpno.tools import RaggedTensor1D, safe_eigh
from pyscf.pbc.tools import k2gamma


def _stable_unique(values):
    """Return the unique integers in first-seen order."""
    values = np.asarray(values, dtype=np.int32).ravel()
    if values.size == 0:
        return values
    seen = set()
    out = []
    for value in values:
        ivalue = int(value)
        if ivalue in seen:
            continue
        seen.add(ivalue)
        out.append(ivalue)
    return np.asarray(out, dtype=np.int32)


def _domain_size_stats(sizes):
    sizes = np.asarray(sizes, dtype=np.int32).ravel()
    if sizes.size == 0:
        return {
            "count": 0,
            "min": 0,
            "max": 0,
            "avg": 0.0,
        }
    return {
        "count": int(sizes.size),
        "min": int(np.min(sizes)),
        "max": int(np.max(sizes)),
        "avg": float(np.mean(sizes)),
    }


def _validate_doi_options(doi_thr, metric, grid_level, tie_rel=2e-3, tie_abs=1e-6):
    if not isinstance(metric, str) or metric not in ("shell_max", "frob"):
        raise ValueError(
            f"unknown pbc_pao_doi_metric {metric!r}; choose 'shell_max' or 'frob'"
        )
    if (isinstance(doi_thr, bool)
            or not isinstance(doi_thr, (int, float, np.integer, np.floating))
            or not np.isfinite(float(doi_thr))
            or float(doi_thr) < 0.0):
        raise ValueError(
            f"pbc_pao_doi_thresh must be a finite non-negative number, got {doi_thr!r}"
        )
    if (isinstance(grid_level, bool)
            or not isinstance(grid_level, (int, np.integer))
            or not (0 <= int(grid_level) <= 9)):
        raise ValueError(
            f"pbc_pao_doi_grid_level must be an integer in [0, 9], got {grid_level!r}"
        )
    if (isinstance(tie_rel, bool)
            or not np.isfinite(float(tie_rel))
            or float(tie_rel) < 0.0):
        raise ValueError(f"tie_rel must be a finite non-negative number, got {tie_rel!r}")
    if (isinstance(tie_abs, bool)
            or not np.isfinite(float(tie_abs))
            or float(tie_abs) < 0.0):
        raise ValueError(f"tie_abs must be a finite non-negative number, got {tie_abs!r}")
    return float(doi_thr), metric, int(grid_level), float(tie_rel), float(tie_abs)


def _cell_atom_subshells(cell):
    """Map each primitive-cell atom to its individual contracted AO subshells."""
    natm_cell = cell.natm
    ao_loc = cell.ao_loc_nr()
    atom_subshells = [[] for _ in range(natm_cell)]
    for ib in range(cell.nbas):
        ia = int(cell.bas_atom(ib))
        p0, p1 = int(ao_loc[ib]), int(ao_loc[ib + 1])
        nctr = int(cell.bas_nctr(ib))
        deg = (p1 - p0) // nctr
        for c in range(nctr):
            s0 = p0 + c * deg
            atom_subshells[ia].append((s0, s0 + deg, deg))
    return atom_subshells


def _build_becke_grid(cell, grid_level):
    from pyscf.pbc.dft import gen_grid

    grids = gen_grid.BeckeGrids(cell)
    grids.level = grid_level
    grids.prune = gen_grid.nwchem_prune
    grids.build()
    return grids.coords, grids.weights


def _reduce_unnormalized_pao_density(
    rho_raw, norm2, atom_subshells, metric, norm_thr
):
    ncell, ngrid = rho_raw.shape[:2]
    natm_cell = len(atom_subshells)
    thr2 = float(norm_thr) ** 2
    if metric == "frob":
        rho_atom = np.zeros((ncell, ngrid, natm_cell), dtype=np.float64)
        for ia, subshells in enumerate(atom_subshells):
            for s0, s1, deg in subshells:
                s_norm2 = float(np.sum(norm2[s0:s1]))
                if s_norm2 < deg * thr2 or s_norm2 <= 0.0:
                    continue
                rho_atom[:, :, ia] += (deg / s_norm2) * rho_raw[:, :, s0:s1].sum(axis=2)
        return rho_atom, None

    active = []
    for ia, subshells in enumerate(atom_subshells):
        for s0, s1, deg in subshells:
            s_norm2 = float(np.sum(norm2[s0:s1]))
            if s_norm2 < deg * thr2 or s_norm2 <= 0.0:
                continue
            active.append((ia, s0, s1, s_norm2))
    rho_shell = np.empty((ncell, ngrid, len(active)), dtype=np.float64)
    shell_atom = []
    for idx, (ia, s0, s1, s_norm2) in enumerate(active):
        rho_shell[:, :, idx] = rho_raw[:, :, s0:s1].sum(axis=2) / s_norm2
        shell_atom.append(ia)
    return rho_shell, shell_atom


def _fft_correlate(f_lo_2d, rho_virt, kmesh, qshape, ngrid):
    """Compute sqrt(sum_S int w |phi_i(r+S)|^2 rho_m(r+S-R) dr) via 3D rfftn."""
    ncell = int(np.prod(kmesh))
    nq = int(np.prod(qshape))
    nlo = f_lo_2d.shape[2]
    nvirt = rho_virt.shape[2]
    if nvirt == 0:
        return np.zeros((nlo, ncell, 0), dtype=np.float64)
    f_virt = np.fft.rfftn(
        rho_virt.reshape(*kmesh, ngrid, nvirt), axes=(0, 1, 2)
    ).reshape(nq, ngrid, nvirt)
    doi2_q = np.matmul(np.swapaxes(f_lo_2d, 1, 2), f_virt.conj())
    doi2 = np.fft.irfftn(
        doi2_q.reshape(*qshape, nlo, nvirt), s=kmesh, axes=(0, 1, 2)
    ).reshape(ncell, nlo, nvirt)
    return np.sqrt(np.maximum(doi2, 0.0)).transpose(1, 0, 2)


def select_doi_domains(atom_scores, thresh, tie_rel=2e-3, tie_abs=1e-6):
    """Select per-LO supercell atom domains from DOI scores with bounded tie closure."""
    nlo, _ = atom_scores.shape
    domains = []
    for i in range(nlo):
        s = atom_scores[i]
        keep = s >= thresh
        if not np.any(keep):
            sel = np.asarray([int(np.argmax(s))], dtype=np.int32)
        else:
            if tie_rel > 0.0 or tie_abs > 0.0:
                s_min = float(np.min(s[keep]))
                tol = max(tie_abs, tie_rel * s_min)
                keep = s >= (s_min - tol)
            sel = np.flatnonzero(keep).astype(np.int32)
        domains.append(sel)
    return domains


def _eval_ao_k(cell, coords, kpts):
    kpts_arr = np.asarray(kpts, dtype=np.float64).reshape(-1, 3)
    ao_k = np.asarray(
        cell.pbc_eval_gto("GTOval", coords, kpts=kpts_arr),
        dtype=np.complex128,
    )
    if ao_k.ndim == 2:
        ao_k = ao_k[None, :, :]
    return kpts_arr, ao_k


def _orbital_density(psi):
    if np.iscomplexobj(psi):
        return psi.real * psi.real + psi.imag * psi.imag
    return psi * psi


def doi_scores_kspace(
    cell,
    kpts,
    kmesh,
    lo_coeff,
    nlo_per_cell,
    p_k_raw,
    norm2_cell,
    metric="shell_max",
    grid_level=0,
    norm_thr=1e-4,
    phase=None,
):
    """Compute periodic PAO DOI atom scores.

    Strictly SO(3)-invariant for spherical (pure) Gaussian AOs (``cell.cart=False``);
    Cartesian shells (``cell.cart=True``, ``l >= 2``) are not SO(3)-invariant.
    The k-to-R phase transform is O(N_k^2) and the 3D FFT cross-correlation is
    O(N_k log N_k), evaluated on the primitive-cell Becke grid without building
    a supercell.
    """
    _, metric, grid_level, _, _ = _validate_doi_options(0.0, metric, grid_level)
    kmesh = tuple(int(m) for m in kmesh)
    ncell = int(np.prod(kmesh))
    nao = cell.nao_nr()
    natm_cell = cell.natm
    nlo_per_cell = int(nlo_per_cell)

    coords, weights = _build_becke_grid(cell, grid_level)
    ngrid = len(weights)
    kpts_arr, ao_k = _eval_ao_k(cell, coords, kpts)
    if phase is None:
        phase = get_k2s_phase(cell, kpts_arr, kmesh)

    lo_ref = np.asarray(lo_coeff)[:, :nlo_per_cell]
    lo_ref_k = lib.dot(
        phase.conj().T, lo_ref.reshape(ncell, nao * nlo_per_cell)
    ).reshape(ncell, nao, nlo_per_cell)
    psi_lo_k = np.matmul(ao_k, lo_ref_k)
    psi_pao_k = np.matmul(ao_k, p_k_raw)

    phi_sc = lib.dot(
        phase, psi_lo_k.reshape(ncell, ngrid * nlo_per_cell)
    ).reshape(ncell, ngrid, nlo_per_cell)
    if np.iscomplexobj(lo_ref):
        rho_lo = _orbital_density(phi_sc)
    else:
        phi_real = phi_sc.real
        rho_lo = phi_real * phi_real

    chi_raw_sc = lib.dot(
        phase, psi_pao_k.reshape(ncell, ngrid * nao)
    ).real.reshape(ncell, ngrid, nao)
    chi_raw_sc *= 1.0 / np.sqrt(ncell)
    rho_raw = chi_raw_sc * chi_raw_sc

    w_rho_lo = (rho_lo * weights[None, :, None]).reshape(*kmesh, ngrid, nlo_per_cell)
    f_lo = np.fft.rfftn(w_rho_lo, axes=(0, 1, 2))
    qshape = f_lo.shape[:3]
    nq = int(np.prod(qshape))
    f_lo_2d = f_lo.reshape(nq, ngrid, nlo_per_cell)

    atom_subshells = _cell_atom_subshells(cell)
    rho_virt, shell_atom = _reduce_unnormalized_pao_density(
        rho_raw, norm2_cell, atom_subshells, metric, norm_thr
    )
    doi_virt = _fft_correlate(f_lo_2d, rho_virt, kmesh, qshape, ngrid)

    if metric == "frob":
        return doi_virt.reshape(nlo_per_cell, ncell * natm_cell)
    doi_smax = np.zeros((nlo_per_cell, ncell, natm_cell), dtype=np.float64)
    for s_idx, ia in enumerate(shell_atom):
        doi_smax[:, :, ia] = np.maximum(
            doi_smax[:, :, ia], doi_virt[:, :, s_idx]
        )
    return doi_smax.reshape(nlo_per_cell, ncell * natm_cell)


def doi_atom_domains_kspace(
    cell,
    kpts,
    kmesh,
    lo_coeff,
    nlo_per_cell,
    p_k_raw,
    norm2_cell,
    doi_thr=3e-3,
    metric="shell_max",
    grid_level=0,
    norm_thr=1e-4,
    tie_rel=2e-3,
    tie_abs=1e-6,
    phase=None,
):
    """Build per-LO supercell atom domains via periodic PAO DOI.

    Uses an O(N_k^2) k-to-R phase transform and an O(N_k log N_k) 3D FFT
    cross-correlation on the primitive-cell Becke grid.
    """
    doi_thr, metric, grid_level, tie_rel, tie_abs = _validate_doi_options(
        doi_thr, metric, grid_level, tie_rel, tie_abs
    )
    atom_scores = doi_scores_kspace(
        cell,
        kpts,
        kmesh,
        lo_coeff,
        nlo_per_cell,
        p_k_raw,
        norm2_cell,
        metric=metric,
        grid_level=grid_level,
        norm_thr=norm_thr,
        phase=phase,
    )
    return select_doi_domains(atom_scores, doi_thr, tie_rel=tie_rel, tie_abs=tie_abs)


def doi_scores_supercell(
    cell,
    kpts,
    kmesh,
    lo_coeff,
    nlo_per_cell,
    pao_coeff_raw=None,
    norm2_sc=None,
    vir_coeff=None,
    s1e=None,
    metric="shell_max",
    grid_level=0,
    norm_thr=1e-4,
    phase=None,
):
    """Compute periodic PAO DOI atom scores from supercell virtuals.

    Strictly SO(3)-invariant for spherical (pure) Gaussian AOs (``cell.cart=False``);
    Cartesian shells (``cell.cart=True``, ``l >= 2``) are not SO(3)-invariant.
    """
    _, metric, grid_level, _, _ = _validate_doi_options(0.0, metric, grid_level)
    kmesh = (1, 1, 1) if kmesh is None else tuple(int(m) for m in kmesh)
    ncell = int(np.prod(kmesh))
    nao = cell.nao_nr()
    natm_cell = cell.natm
    nlo_per_cell = int(nlo_per_cell)

    vir_s = None
    if pao_coeff_raw is None:
        if vir_coeff is None or s1e is None:
            raise ValueError(
                "doi_scores_supercell requires (pao_coeff_raw, norm2_sc) "
                "or (vir_coeff, s1e)"
            )
        vir_coeff = np.asarray(vir_coeff)
        vir_s = lib.dot(vir_coeff.T.conj(), s1e)
        norm2_sc = np.sum(np.abs(vir_s) ** 2, axis=0).real
        pao_is_complex = np.iscomplexobj(vir_coeff) or np.iscomplexobj(vir_s)
    else:
        pao_coeff_raw = np.asarray(pao_coeff_raw)
        if norm2_sc is None:
            raise ValueError("norm2_sc is required when pao_coeff_raw is supplied")
        norm2_sc = np.asarray(norm2_sc, dtype=np.float64)
        pao_is_complex = np.iscomplexobj(pao_coeff_raw)

    coords, weights = _build_becke_grid(cell, grid_level)
    ngrid = len(weights)
    if kpts is None:
        kpts = np.zeros((1, 3), dtype=np.float64)
    kpts_arr, ao_k = _eval_ao_k(cell, coords, kpts)
    if phase is None:
        phase = get_k2s_phase(cell, kpts_arr, kmesh)
    phase_h = np.ascontiguousarray(phase.conj().T)

    lo_ref = np.asarray(lo_coeff)[:, :nlo_per_cell]
    lo_ref_k = lib.dot(
        phase_h, lo_ref.reshape(ncell, nao * nlo_per_cell)
    ).reshape(ncell, nao, nlo_per_cell)
    psi_lo_k = np.matmul(ao_k, lo_ref_k)
    phi_sc = lib.dot(
        phase, psi_lo_k.reshape(ncell, ngrid * nlo_per_cell)
    ).reshape(ncell, ngrid, nlo_per_cell)
    if np.iscomplexobj(lo_ref):
        rho_lo = _orbital_density(phi_sc)
    else:
        phi_real = phi_sc.real
        rho_lo = phi_real * phi_real

    w_rho_lo_t = np.ascontiguousarray(
        (rho_lo * weights[None, :, None]).reshape(ncell * ngrid, nlo_per_cell).T
    )

    atom_subshells = _cell_atom_subshells(cell)
    atom_scores = np.zeros((nlo_per_cell, ncell, natm_cell), dtype=np.float64)

    for cell_r in range(ncell):
        c0 = cell_r * nao
        c1 = c0 + nao
        if vir_s is not None:
            pao_r = np.ascontiguousarray(lib.dot(vir_coeff, vir_s[:, c0:c1]))
        else:
            pao_r = np.ascontiguousarray(pao_coeff_raw[:, c0:c1])
        pao_r_k = lib.dot(
            phase_h, pao_r.reshape(ncell, nao * nao)
        ).reshape(ncell, nao, nao)
        psi_r_k = np.matmul(ao_k, pao_r_k)
        chi_r_sc = lib.dot(
            phase, psi_r_k.reshape(ncell, ngrid * nao)
        ).reshape(ncell, ngrid, nao)
        if pao_is_complex:
            rho_r = _orbital_density(chi_r_sc)
        else:
            chi_real = chi_r_sc.real
            rho_r = chi_real * chi_real

        rho_virt_r, shell_atom = _reduce_unnormalized_pao_density(
            rho_r, norm2_sc[c0:c1], atom_subshells, metric, norm_thr
        )
        nvirt_r = rho_virt_r.shape[2]
        if nvirt_r == 0:
            continue
        doi2_r = lib.dot(w_rho_lo_t, rho_virt_r.reshape(ncell * ngrid, nvirt_r))
        doi_r = np.sqrt(np.maximum(doi2_r, 0.0))
        if metric == "frob":
            atom_scores[:, cell_r, :] = doi_r
        else:
            for s_idx, ia in enumerate(shell_atom):
                atom_scores[:, cell_r, ia] = np.maximum(
                    atom_scores[:, cell_r, ia], doi_r[:, s_idx]
                )

    return atom_scores.reshape(nlo_per_cell, ncell * natm_cell)


def doi_atom_domains_supercell(
    cell,
    kpts,
    kmesh,
    lo_coeff,
    nlo_per_cell,
    pao_coeff_raw=None,
    norm2_sc=None,
    vir_coeff=None,
    s1e=None,
    doi_thr=3e-3,
    metric="shell_max",
    grid_level=0,
    norm_thr=1e-4,
    tie_rel=2e-3,
    tie_abs=1e-6,
    phase=None,
):
    """Build per-LO supercell atom domains from supercell virtual PAOs."""
    doi_thr, metric, grid_level, tie_rel, tie_abs = _validate_doi_options(
        doi_thr, metric, grid_level, tie_rel, tie_abs
    )
    atom_scores = doi_scores_supercell(
        cell,
        kpts,
        kmesh,
        lo_coeff,
        nlo_per_cell,
        pao_coeff_raw=pao_coeff_raw,
        norm2_sc=norm2_sc,
        vir_coeff=vir_coeff,
        s1e=s1e,
        metric=metric,
        grid_level=grid_level,
        norm_thr=norm_thr,
        phase=phase,
    )
    return select_doi_domains(atom_scores, doi_thr, tie_rel=tie_rel, tie_abs=tie_abs)


def make_normalized_pao(mos, s1e, norm_thr=1e-4):
    """Return the normalized PAOs outside the span of ``mos`` and the AO-to-PAO index map.

    ``mos`` are orthonormal. PAOs with norms of at most ``norm_thr`` are
    discarded, and their entries in the map are -1.
    """
    nao = mos.shape[0]
    paos = np.eye(nao) - mos @ (mos.T.conj() @ s1e)
    norm = np.sqrt(lib.einsum('ui,uv,vi->i', paos.conj(), s1e, paos))
    pao_idx = np.where(norm > norm_thr)[0]
    ao2pao = np.full(nao, -1, dtype=np.int32)
    ao2pao[pao_idx] = np.arange(len(pao_idx))
    return paos[:, pao_idx] / norm[pao_idx], ao2pao


def reference_atom_domains(
    mol,
    occ_coeff,
    nlo_per_cell,
    mode="full",
    s1e=None,
    bp_thr=0.999,
    q_thr=None,
    principal_thr=0.99,
    kmesh=None,
    doi_thr=3e-3,
    doi_metric="shell_max",
    doi_grid_level=0,
    kpts=None,
    p_k_raw=None,
    norm2_cell=None,
    pao_coeff_raw=None,
    norm2_sc=None,
    vir_coeff=None,
    norm_thr=1e-4,
    phase=None,
):
    """Build reference-cell atom domains for periodic PAO construction.

    ``mol`` is the supercell and ``s1e`` its AO overlap. If ``kmesh`` is given,
    ``mol`` is the unit cell and ``s1e`` holds the ``(ncell, nao, nao)`` blocks
    ``<mu, R | nu, 0>``. The domains index supercell atoms in both cases.
    """
    mode = "full" if mode is None else str(mode).lower()
    nlo_per_cell = int(nlo_per_cell)
    if nlo_per_cell <= 0:
        raise ValueError("nlo_per_cell must be positive")
    if np.asarray(occ_coeff).shape[1] < nlo_per_cell:
        raise ValueError("occ_coeff must include every reference-cell orbital")

    if mode == "doi":
        if (p_k_raw is not None and norm2_cell is not None
                and kpts is not None and kmesh is not None):
            return doi_atom_domains_kspace(
                mol,
                kpts,
                kmesh,
                occ_coeff,
                nlo_per_cell,
                p_k_raw,
                norm2_cell,
                doi_thr=doi_thr,
                metric=doi_metric,
                grid_level=doi_grid_level,
                norm_thr=norm_thr,
                phase=phase,
            )
        if ((pao_coeff_raw is not None and norm2_sc is not None)
                or (vir_coeff is not None and s1e is not None)):
            return doi_atom_domains_supercell(
                mol,
                kpts,
                kmesh,
                occ_coeff,
                nlo_per_cell,
                pao_coeff_raw=pao_coeff_raw,
                norm2_sc=norm2_sc,
                vir_coeff=vir_coeff,
                s1e=s1e,
                doi_thr=doi_thr,
                metric=doi_metric,
                grid_level=doi_grid_level,
                norm_thr=norm_thr,
                phase=phase,
            )
        raise ValueError(
            "mode='doi' requires (p_k_raw, norm2_cell, kpts, kmesh), "
            "(pao_coeff_raw, norm2_sc), or (vir_coeff, s1e)"
        )

    if kmesh is not None:
        mol = SupercellGeometry(mol, kmesh)
        if s1e is not None:
            s1e = BlockToeplitzMatrix(s1e, mol.cell_sub)
        elif mode != "full":
            raise ValueError("s1e is required with kmesh")

    if mode == "full":
        full_domain = np.arange(mol.natm, dtype=np.int32)
        return [full_domain.copy() for _ in range(nlo_per_cell)]

    if mode == "bp":
        domains = get_bp_domain(
            mol,
            np.asarray(occ_coeff)[:, :nlo_per_cell],
            s1e=s1e,
            bp_thr=bp_thr,
            q_thr=q_thr,
        )
        return [_stable_unique(domain) for domain in domains]

    if mode == "principal":
        return _principal_atom_domains(
            mol,
            np.asarray(occ_coeff)[:, :nlo_per_cell],
            s1e=s1e,
            principal_thr=principal_thr,
            q_thr=q_thr,
        )

    raise ValueError(f"unknown PAO domain mode {mode!r}")


def _principal_atom_domains(
    mol,
    mos,
    s1e=None,
    principal_thr=0.99,
    q_thr=None,
    atmlst=None,
):
    """Return per-orbital atom domains by cumulative Mulliken population.

    Atoms are added in order of decreasing population until the cumulative
    fraction reaches ``principal_thr``. Any atom whose fraction is at least
    ``q_thr`` is kept as well.
    """
    if not (0.0 < float(principal_thr) <= 1.0):
        raise ValueError("principal_thr must be in (0, 1]")
    if q_thr is not None and not (0.0 <= float(q_thr) <= 1.0):
        raise ValueError("q_thr must be in [0, 1] for principal domains")
    if s1e is None:
        s1e = mol.pbc_intor("int1e_ovlp")
    if atmlst is None:
        atmlst = np.arange(mol.natm, dtype=np.int32)
    else:
        atmlst = np.asarray(atmlst, dtype=np.int32)

    mos = np.asarray(mos)
    if mos.ndim == 1:
        mos = mos.reshape(-1, 1)
    if mos.ndim != 2:
        raise ValueError("mos must be a 1D or 2D coefficient array")
    nao, nmo = mos.shape
    if nao != mol.nao:
        raise ValueError("mos row count must match mol.nao")

    aoslices = mol.aoslice_by_atom()[:, 2:]
    domains = []
    eps = np.finfo(float).eps
    for i in range(nmo):
        orb = mos[:, i]
        gross_pop = orb * (s1e @ orb.conj())
        atom_pop = np.abs(np.asarray([
            gross_pop[slice(*aoslices[atom])].sum()
            for atom in atmlst
        ], dtype=np.result_type(gross_pop, float))).real
        total = float(atom_pop.sum())
        if total <= eps:
            domains.append(np.asarray([atmlst[0]], dtype=np.int32))
            continue

        weights = atom_pop / total
        order = np.argsort(-weights, kind="mergesort")
        selected = []
        cumulative = 0.0
        for idx in order:
            keep_for_cumulative = cumulative < principal_thr
            keep_for_floor = q_thr is not None and weights[idx] >= q_thr
            if not keep_for_cumulative and not keep_for_floor:
                continue
            selected.append(int(atmlst[idx]))
            cumulative += float(weights[idx])
        if not selected:
            selected.append(int(atmlst[order[0]]))
        domains.append(np.asarray(selected, dtype=np.int32))
    return domains


class PeriodicPAO:
    """Supercell PAOs with atom domains defined in the reference cell.

    When ``kmf`` is supplied (and no virtual orbitals are frozen), PAOs and
    their overlap and Fock operators are built in k-space and stored as O(N_k)
    reference-cell block-Toeplitz tables. The PAOs are AOs projected on the
    virtual Bloch orbitals, which removes the core and active occupied
    orbitals and any linearly dependent functions that the KSCF dropped. Domains for orbitals in other cells are the
    reference-cell domains translated by the lattice vector between cells.

    ``mol`` is the supercell. The k-space construction reads only its atoms and
    AO offsets, so a ``SupercellGeometry`` is enough. ``supercell_ref`` is a
    function returning the supercell ``(vir_coeff, s1e)``, called only when the
    PAOs are projected on the supercell canonical virtual orbitals.
    """

    def __init__(
        self,
        mol,
        occ_coeff,
        nlo_per_cell,
        nlo,
        cell_sub,
        vir_coeff=None,
        vir_energy=None,
        ref_atom_domains=None,
        s1e=None,
        norm_thr=1e-4,
        kmf=None,
        kmesh=None,
        supercell_ref=None,
    ):
        self.mol = mol
        self._supercell_ref = supercell_ref
        self._s1e = s1e
        self.nlo_per_cell = int(nlo_per_cell)
        self.nlo = int(nlo)
        self.pair_index = PeriodicPairIndex(nlo_per_cell, nlo, cell_sub)
        self.ncell = self.pair_index.ncell
        self.norm_thr = norm_thr

        if mol.natm % self.ncell != 0:
            raise ValueError("number of atoms must be a multiple of ncell")
        self.natm_per_cell = mol.natm // self.ncell

        self._use_toeplitz = False
        self.p_k_norm = None
        self._p_k_raw = None
        self._pao_norm2 = None
        self.ao2pao_cell_map = None
        self.npao_cell = 0
        self._s_pao_0 = None
        self._f_pao_0 = None
        self._p_ao_0 = None
        self._s_k_pao = None
        self._f_k_pao = None
        self._phase = None
        self._vir_coeff_ref = None
        self._vir_s1e_T = None
        self._pao_coeff_dense = None
        self._pao2vir_coeff_dense = None
        self._pao_ovlp_dense = None
        self._pao_fock_dense = None

        use_kspace = False
        if kmf is not None:
            nkpts = len(kmf.kpts)
            nvir = sum(np.count_nonzero(np.asarray(occ) <= 1e-10) for occ in kmf.mo_occ)
            use_kspace = (nkpts == self.ncell
                          and (vir_coeff is None or vir_coeff.shape[1] == nvir))

        if use_kspace:
            self._init_kspace(kmf, kmesh, vir_coeff, norm_thr)
        else:
            self._init_supercell(mol, occ_coeff, vir_coeff, vir_energy, norm_thr)

        self.ref_atom_domains = self._init_ref_atom_domains(ref_atom_domains)

    @property
    def s1e(self):
        if self._s1e is None:
            if self._supercell_ref is None:
                self._s1e = self.mol.pbc_intor("int1e_ovlp")
            else:
                self._s1e = self._supercell_ref()[1]
        return self._s1e

    def _init_kspace(self, kmf, kmesh, vir_coeff, norm_thr):
        cell = kmf.cell
        kpts = kmf.kpts
        nkpts = self.ncell
        nao_cell = cell.nao_nr()
        if kmesh is None:
            kmesh = k2gamma.kpts_to_kmesh(cell, kpts)
        phase = get_k2s_phase(cell, kpts, kmesh)
        s_k = kmf.get_ovlp()

        p_tilde_k = []
        norm2 = np.zeros(nao_cell, dtype=np.float64)
        for k in range(nkpts):
            vir_mask = np.asarray(kmf.mo_occ[k]) <= 1e-10
            c_vir_k = np.asarray(kmf.mo_coeff[k])[:, vir_mask]
            pk = lib.dot(c_vir_k, lib.dot(c_vir_k.conj().T, s_k[k]))
            p_tilde_k.append(pk)
            norm2 += np.einsum("mp,mn,np->p", pk.conj(), s_k[k], pk).real / nkpts

        norms = np.sqrt(np.maximum(norm2, 0.0))
        keep = norms >= norm_thr
        npao_cell = int(np.count_nonzero(keep))
        ao2pao_cell = np.full(nao_cell, -1, dtype=np.int32)
        ao2pao_cell[keep] = np.arange(npao_cell, dtype=np.int32)

        p_k_norm = np.asarray(
            [pk[:, keep] / norms[keep] for pk in p_tilde_k],
            dtype=np.complex128,
        )
        s_k_pao = np.empty((nkpts, npao_cell, npao_cell), dtype=np.complex128)
        f_k_pao = np.empty((nkpts, npao_cell, npao_cell), dtype=np.complex128)
        for k in range(nkpts):
            pk = p_k_norm[k]
            s_pk = lib.dot(s_k[k], pk)
            s_k_pao[k] = lib.dot(pk.conj().T, s_pk)
            vir_mask = np.asarray(kmf.mo_occ[k]) <= 1e-10
            c_vir_k = np.asarray(kmf.mo_coeff[k])[:, vir_mask]
            e_vir_k = np.asarray(kmf.mo_energy[k], dtype=np.float64)[vir_mask]
            vk = lib.dot(c_vir_k.conj().T, s_pk)
            f_k_pao[k] = lib.dot(vk.conj().T * e_vir_k, vk)

        self._s_pao_0 = kspace_to_ref_blocks(s_k_pao, phase)
        self._f_pao_0 = kspace_to_ref_blocks(f_k_pao, phase)
        self._p_ao_0 = kspace_to_ref_blocks(p_k_norm, phase)
        self._s_k_pao = s_k_pao
        self._f_k_pao = f_k_pao
        self._phase = phase

        self._use_toeplitz = True
        self.p_k_norm = p_k_norm
        self._p_k_raw = np.asarray(p_tilde_k, dtype=np.complex128)
        self._pao_norm2 = norm2
        self.nao_cell = nao_cell
        self.npao_cell = npao_cell
        self.ao2pao_cell_map = ao2pao_cell
        self.npao = nkpts * npao_cell
        self.pruned_nao = int(nkpts * (nao_cell - npao_cell))

        ao2pao_map = np.full(nkpts * nao_cell, -1, dtype=np.int32)
        for c in range(nkpts):
            cell_map = np.where(
                ao2pao_cell >= 0, c * npao_cell + ao2pao_cell, -1
            )
            ao2pao_map[c * nao_cell:(c + 1) * nao_cell] = cell_map
        self.ao2pao_map = ao2pao_map
        self.pao_parent_ao = np.where(self.ao2pao_map >= 0)[0]
        self.atom_to_pao = self._build_atom_to_pao()
        self.npao_per_cell = self._count_paos_by_cell()

        if vir_coeff is not None:
            self._vir_coeff_ref = vir_coeff

    def _init_supercell(self, mol, occ_coeff, vir_coeff, vir_energy, norm_thr):
        """Build dense PAOs from the active virtuals, or outside ``occ_coeff`` without them.

        The active virtuals can span less than the complement of ``occ_coeff``.
        AOs are therefore pruned and normalized by their norm in that span.
        """
        s1e = self.s1e
        if vir_coeff is None:
            self._pao_coeff_dense, self.ao2pao_map = make_normalized_pao(
                occ_coeff, s1e, norm_thr=norm_thr)
            self._pao_ovlp_dense = reduce(
                lib.dot, (self._pao_coeff_dense.T.conj(), s1e, self._pao_coeff_dense))
        else:
            vir_s = lib.dot(vir_coeff.T.conj(), s1e)
            norm = np.linalg.norm(vir_s, axis=0)
            pao_idx = np.where(norm > norm_thr)[0]
            self.ao2pao_map = np.full(norm.size, -1, dtype=np.int32)
            self.ao2pao_map[pao_idx] = np.arange(pao_idx.size)
            pao2vir = vir_s[:, pao_idx] / norm[pao_idx]
            self._pao2vir_coeff_dense = pao2vir
            self._pao_coeff_dense = lib.dot(vir_coeff, pao2vir)
            self._pao_ovlp_dense = lib.dot(pao2vir.T.conj(), pao2vir)
            if vir_energy is not None:
                self._pao_fock_dense = lib.dot(pao2vir.T.conj() * vir_energy, pao2vir)
        self.pao_parent_ao = np.where(self.ao2pao_map >= 0)[0]
        self.npao = self._pao_coeff_dense.shape[1]
        self.atom_to_pao = self._build_atom_to_pao()
        self.npao_per_cell = self._count_paos_by_cell()
        self.pruned_nao = int(s1e.shape[0] - self.npao)

    @property
    def pao_coeff(self):
        if self._pao_coeff_dense is not None:
            return self._pao_coeff_dense
        return self.get_pao_coeff(np.arange(self.npao, dtype=np.int32))

    @property
    def pao2vir_coeff(self):
        if self._pao2vir_coeff_dense is not None:
            return self._pao2vir_coeff_dense
        if (self._vir_s1e_T is None and self._vir_coeff_ref is None
                and self._supercell_ref is None):
            return None
        return self.get_pao2vir_coeff(np.arange(self.npao, dtype=np.int32))

    @property
    def pao_ovlp(self):
        if self._pao_ovlp_dense is not None:
            return self._pao_ovlp_dense
        idx = np.arange(self.npao, dtype=np.int32)
        return self.get_pao_ovlp(idx, idx)

    @property
    def pao_fock(self):
        if self._pao_fock_dense is not None:
            return self._pao_fock_dense
        if self._f_pao_0 is None:
            return None
        idx = np.arange(self.npao, dtype=np.int32)
        return self.get_pao_fock(idx, idx)

    def _build_atom_to_pao(self):
        atom_to_pao = []
        for p0, p1 in self.mol.aoslice_by_atom()[:, 2:]:
            pao_idx = self.ao2pao_map[p0:p1]
            atom_to_pao.append(np.asarray(pao_idx[pao_idx >= 0], dtype=np.int32))
        return atom_to_pao

    def _count_paos_by_cell(self):
        counts = np.zeros(self.ncell, dtype=np.int32)
        for atom, pao_idx in enumerate(self.atom_to_pao):
            counts[self.atom_cell(atom)] += len(pao_idx)
        return counts

    def _init_ref_atom_domains(self, ref_atom_domains):
        if ref_atom_domains is None:
            full_domain = np.arange(self.mol.natm, dtype=np.int32)
            return [full_domain.copy() for _ in range(self.nlo_per_cell)]
        if len(ref_atom_domains) != self.nlo_per_cell:
            raise ValueError(
                "ref_atom_domains must have one entry per reference-cell LO")
        return [
            np.asarray(domain, dtype=np.int32).copy()
            for domain in ref_atom_domains
        ]

    def atom_ref_cell(self, atom_idx):
        atom_idx = int(atom_idx)
        if not (0 <= atom_idx < self.mol.natm):
            raise ValueError(
                f"atom index {atom_idx} outside [0, {self.mol.natm})")
        return atom_idx % self.natm_per_cell, atom_idx // self.natm_per_cell

    def atom_cell(self, atom_idx):
        return self.atom_ref_cell(atom_idx)[1]

    def translate_atom(self, atom_idx, target_cell):
        atom_ref, atom_cell = self.atom_ref_cell(atom_idx)
        shifted_cell = self.pair_index.relative_cell(
            atom_cell, self.pair_index.inverse_cell(target_cell))
        return int(shifted_cell * self.natm_per_cell + atom_ref)

    def translated_atom_domain(self, i_ref, target_cell):
        if not (0 <= int(i_ref) < self.nlo_per_cell):
            raise ValueError(
                f"reference LO index {i_ref} outside [0, {self.nlo_per_cell})")
        atoms = [
            self.translate_atom(atom, target_cell)
            for atom in self.ref_atom_domains[int(i_ref)]
        ]
        return _stable_unique(atoms)

    def atom_pao_indices(self, atom_idx):
        return self.atom_to_pao[int(atom_idx)]

    def pao_domain_from_atoms(self, atom_domain):
        chunks = [self.atom_pao_indices(atom) for atom in atom_domain]
        chunks = [chunk for chunk in chunks if len(chunk)]
        if not chunks:
            return np.zeros(0, dtype=np.int32)
        return _stable_unique(np.concatenate(chunks))

    def translated_pao_domain(self, i_ref, target_cell):
        atoms = self.translated_atom_domain(i_ref, target_cell)
        return self.pao_domain_from_atoms(atoms)

    def orbital_pao_domain(self, global_lo_idx):
        lo_ref, cell_idx = self.pair_index.ref_cell(global_lo_idx)
        return self.translated_pao_domain(lo_ref, cell_idx)

    def pair_pao_domain(self, i_ref, j_global):
        domain_i = self.translated_pao_domain(i_ref, 0)
        domain_j = self.orbital_pao_domain(j_global)
        return _stable_unique(np.concatenate((domain_i, domain_j)))

    def orbital_domain_sizes(self):
        return np.asarray([
            len(self.translated_pao_domain(i_ref, 0))
            for i_ref in range(self.nlo_per_cell)
        ], dtype=np.int32)

    def pair_domain_sizes(self, pair_mask=None):
        if pair_mask is None:
            pair_mask = np.ones((self.nlo_per_cell, self.nlo), dtype=bool)
        else:
            pair_mask = self.pair_index.validate_ref_pair_mask(
                pair_mask, label="PAO pair domain").copy()
        sizes = [
            len(self.pair_pao_domain(i_ref, j_global))
            for i_ref in range(self.nlo_per_cell)
            for j_global in range(self.nlo)
            if pair_mask[i_ref, j_global]
        ]
        return np.asarray(sizes, dtype=np.int32)

    def pair_domain_size_summary(self, pair_mask=None):
        return _domain_size_stats(self.pair_domain_sizes(pair_mask))

    def get_pao_idx(self, global_lo_idx):
        """Return the PAO domain for a global localized occupied orbital."""
        return self.orbital_pao_domain(global_lo_idx)

    def get_pao_coeff(self, pao_idx=None):
        if not self._use_toeplitz:
            if pao_idx is None:
                return self._pao_coeff_dense
            return self._pao_coeff_dense[:, pao_idx]
        if pao_idx is None:
            pao_idx = np.arange(self.npao, dtype=np.int32)
        else:
            pao_idx = np.asarray(pao_idx, dtype=np.int32)
        if pao_idx.size == 0:
            return np.zeros((self.ncell * self.nao_cell, 0), dtype=np.float64)
        c_pao, l_pao = divmod(pao_idx, self.npao_cell)
        dR = self.pair_index.cell_sub[:, c_pao]
        blocks = self._p_ao_0[dR, :, l_pao[None, :]]
        return np.ascontiguousarray(
            blocks.transpose(0, 2, 1).reshape(self.ncell * self.nao_cell, pao_idx.size)
        )

    def project_ao_rows(self, rows, pao_idx):
        """Return ``rows @ get_pao_coeff(pao_idx)`` without forming the PAO coefficients."""
        rows = np.asarray(rows)
        if not self._use_toeplitz:
            return lib.dot(rows, self.get_pao_coeff(pao_idx))
        c_pao, l_pao = divmod(np.asarray(pao_idx, dtype=np.int32), self.npao_cell)
        cells, where = np.unique(c_pao, return_inverse=True)
        cell_sub = self.pair_index.cell_sub
        shifted = rows.reshape(-1, self.ncell, self.nao_cell)[:, cell_sub[:, cell_sub[0, cells]]]
        projected = lib.dot(
            shifted.transpose(0, 2, 1, 3).reshape(-1, self.ncell * self.nao_cell),
            self._p_ao_0.reshape(-1, self.npao_cell),
        )
        return projected.reshape(rows.shape[0], cells.size, self.npao_cell)[:, where, l_pao]

    def get_pao2vir_coeff(self, pao_idx=None):
        if not self._use_toeplitz:
            if self._pao2vir_coeff_dense is None:
                raise RuntimeError("pao2vir_coeff needs vir_coeff at construction")
            if pao_idx is None:
                return self._pao2vir_coeff_dense
            return self._pao2vir_coeff_dense[:, pao_idx]
        if self._vir_s1e_T is None:
            if self._supercell_ref is not None:
                self._vir_coeff_ref = self._supercell_ref()[0]
            if self._vir_coeff_ref is None:
                raise RuntimeError("pao2vir_coeff needs vir_coeff at construction")
            self._vir_s1e_T = lib.dot(self._vir_coeff_ref.T.conj(), self.s1e)
        return lib.dot(self._vir_s1e_T, self.get_pao_coeff(pao_idx))

    def get_orbital_pao2vir_coeff(self, global_lo_idx):
        return self.get_pao2vir_coeff(self.get_pao_idx(global_lo_idx))

    def get_pao_ovlp(self, pao_idx_i, pao_idx_j=None):
        if pao_idx_j is None:
            pao_idx_j = pao_idx_i
        if not self._use_toeplitz:
            return self._pao_ovlp_dense[np.ix_(pao_idx_i, pao_idx_j)]
        idx_i = np.asarray(pao_idx_i, dtype=np.int32)
        idx_j = np.asarray(pao_idx_j, dtype=np.int32)
        ci, li = divmod(idx_i, self.npao_cell)
        cj, lj = divmod(idx_j, self.npao_cell)
        dR = self.pair_index.cell_sub[ci[:, None], cj[None, :]]
        return self._s_pao_0[dR, li[:, None], lj[None, :]]

    def get_orbital_pao_ovlp(self, i_global, j_global=None):
        idx_i = self.get_pao_idx(i_global)
        idx_j = idx_i if j_global is None else self.get_pao_idx(j_global)
        return self.get_pao_ovlp(idx_i, idx_j)

    def get_pao_fock(self, pao_idx_i, pao_idx_j=None):
        if pao_idx_j is None:
            pao_idx_j = pao_idx_i
        if not self._use_toeplitz:
            if self._pao_fock_dense is None:
                raise RuntimeError(
                    "pao_fock needs vir_coeff and vir_energy at construction")
            return self._pao_fock_dense[np.ix_(pao_idx_i, pao_idx_j)]
        idx_i = np.asarray(pao_idx_i, dtype=np.int32)
        idx_j = np.asarray(pao_idx_j, dtype=np.int32)
        ci, li = divmod(idx_i, self.npao_cell)
        cj, lj = divmod(idx_j, self.npao_cell)
        dR = self.pair_index.cell_sub[ci[:, None], cj[None, :]]
        return self._f_pao_0[dR, li[:, None], lj[None, :]]

    def get_orbital_pao_fock(self, i_global, j_global=None):
        idx_i = self.get_pao_idx(i_global)
        idx_j = idx_i if j_global is None else self.get_pao_idx(j_global)
        return self.get_pao_fock(idx_i, idx_j)

    def domain_summary(self):
        domain_sizes = self.orbital_domain_sizes()
        return {
            "ncell": self.ncell,
            "natm_per_cell": self.natm_per_cell,
            "npao": self.npao,
            "pruned_nao": self.pruned_nao,
            "npao_per_cell": self.npao_per_cell.copy(),
            "ref_domain_sizes": domain_sizes,
            "pair_domain_size_summary": self.pair_domain_size_summary(),
        }


class PeriodicPAOBasisOSV:
    """Periodic OSVs whose coefficient rows are local PAO-domain functions."""

    def __init__(self, eris, occ_energy, pao, osv_param=None, verbose=None):
        if osv_param is None:
            osv_param = {}
        self.pao = pao
        self.occ_energy = np.asarray(occ_energy)
        self.nlo_per_cell = int(osv_param.get(
            "nlo_per_cell", getattr(pao, "nlo_per_cell", 0)))
        self.nocc = int(osv_param.get("nlo", getattr(pao, "nlo", 0)))
        if self.nlo_per_cell <= 0 or self.nocc <= 0:
            raise ValueError("nlo_per_cell and nlo must be positive")
        if self.nocc % self.nlo_per_cell != 0:
            raise ValueError("nlo must be a multiple of nlo_per_cell")
        if self.occ_energy.shape[0] < self.nocc:
            raise ValueError("occ_energy must include every occupied orbital")

        self.ncell = self.nocc // self.nlo_per_cell
        self.lindep_thr = osv_param.get("lindep_thr", 1e-6)
        log = logger.new_logger(eris, verbose)
        e, u = self._build(eris, osv_param, log)

        self.nosv = [x.shape[1] for x in u]
        self.u = RaggedTensor1D().init_from_data(u)
        self.e = RaggedTensor1D().init_from_data(e)
        self.S = None
        self.F = None
        self._u_hat_k = None

    def _get_u_hat_k(self):
        if self._u_hat_k is None:
            nkpts = self.ncell
            npao_cell = self.pao.npao_cell
            phase_conj_t = np.ascontiguousarray(self.pao._phase.conj().T)
            u_hat = []
            for i in range(self.nlo_per_cell):
                ui = self.u[i]
                nosv_i = ui.shape[1]
                ci, li = divmod(self.pao.get_pao_idx(i), npao_cell)
                u_full = np.zeros((nkpts, npao_cell, nosv_i), dtype=np.float64)
                u_full[ci, li, :] = ui
                u_hat.append(
                    lib.dot(phase_conj_t, u_full.reshape(nkpts, -1)).reshape(
                        nkpts, npao_cell, nosv_i
                    )
                )
            self._u_hat_k = u_hat
        return self._u_hat_k

    def _build_kspace_osv_table(self, op_k, diag_blocks, ref_mask):
        pair_index = self.pao.pair_index
        table = BlockToeplitzOSVTable(pair_index, self.nosv)
        npc = self.nlo_per_cell
        nkpts = self.ncell
        for i in range(npc):
            table.set_ref_block(i, i, diag_blocks[i])
        u_hat = self._get_u_hat_k()
        op_u = [
            np.matmul(op_k, u_hat[j_ref])
            for j_ref in range(npc)
        ]
        phase_conj = np.ascontiguousarray(self.pao._phase.conj()) * np.sqrt(nkpts)
        for i in range(npc):
            ui_h = np.swapaxes(u_hat[i].conj(), 1, 2)
            for j_ref in range(i, npc):
                j_cells = [
                    c for c in range(nkpts)
                    if ref_mask[i, c * npc + j_ref]
                    and (i != j_ref or c != 0)
                    and not table.has_ref_block(i, c * npc + j_ref)
                ]
                if not j_cells:
                    continue
                blk_k = np.matmul(ui_h, op_u[j_ref])
                blk_r = lib.dot(
                    phase_conj[j_cells], blk_k.reshape(nkpts, -1)
                ).real.reshape(len(j_cells), self.nosv[i], self.nosv[j_ref])
                for idx_c, c in enumerate(j_cells):
                    j = c * npc + j_ref
                    if not table.has_ref_block(i, j):
                        table.set_ref_block(i, j, np.ascontiguousarray(blk_r[idx_c]))
        return table

    def _build(self, eris, osv_param, log):
        param = {
            "Tocc": osv_param.get("thresh", None),
            "Pocc": osv_param.get("pct_occ", None),
            "kappa": osv_param.get("kappa", None),
        }
        ref_es = []
        ref_us = []
        log.info(
            "Building PAO-basis OSVs for %d reference-cell orbitals",
            self.nlo_per_cell,
        )
        eigh_cache = {}

        def _get_domain_eigh(i_ref):
            pao_idx = self.pao.get_pao_idx(i_ref)
            key = pao_idx.tobytes()
            cached = eigh_cache.get(key)
            if cached is None:
                epao, xcano = safe_eigh(
                    self.pao.get_orbital_pao_fock(i_ref),
                    self.pao.get_orbital_pao_ovlp(i_ref),
                    self.lindep_thr,
                )
                cached = eigh_cache[key] = (epao, xcano, pao_idx)
            return cached

        if (hasattr(eris, "stream_pao_k")
                and getattr(self.pao, "_use_toeplitz", False)):
            nkpts = self.ncell
            npao_cell = self.pao.npao_cell
            phase_conj_t = np.ascontiguousarray(eris.phase.conj().T)
            epao_list = []
            xcano_list = []
            vii_list = []
            domain_groups = {}
            for i_ref in range(self.nlo_per_cell):
                epao, xcano, pao_idx = _get_domain_eigh(i_ref)
                epao_list.append(epao)
                xcano_list.append(xcano)
                vii_list.append(
                    np.zeros((xcano.shape[1], xcano.shape[1]), dtype=np.float64)
                )
                key = pao_idx.tobytes()
                if key not in domain_groups:
                    ci, li = divmod(pao_idx, npao_cell)
                    ncano = xcano.shape[1]
                    x_full = np.zeros((nkpts, npao_cell, ncano), dtype=np.float64)
                    x_full[ci, li, :] = xcano
                    x_hat = lib.dot(
                        phase_conj_t, x_full.reshape(nkpts, -1)
                    ).reshape(nkpts, npao_cell, ncano)
                    x_hat_2d = np.ascontiguousarray(
                        x_hat.transpose(2, 0, 1).reshape(ncano, nkpts * npao_cell)
                    )
                    domain_groups[key] = (x_hat_2d, [i_ref])
                else:
                    domain_groups[key][1].append(i_ref)

            for _, q, _, b_k in eris.stream_pao_k(self.pao):
                nauxq = b_k.shape[3]
                if npao_cell == 0 or nauxq == 0:
                    continue
                kikj = eris.kikj_by_q[q]
                ki_for_kj = np.empty(nkpts, dtype=np.intp)
                ki_for_kj[kikj[:, 1]] = kikj[:, 0]
                b_reord = b_k[ki_for_kj]
                for x_hat_2d, orbs in domain_groups.values():
                    ncano = x_hat_2d.shape[0]
                    b_grp = np.ascontiguousarray(
                        b_reord[:, orbs, :, :].transpose(0, 2, 1, 3)
                    ).reshape(nkpts * npao_cell, len(orbs) * nauxq)
                    ivl_grp = lib.dot(x_hat_2d, b_grp).reshape(ncano, len(orbs), nauxq)
                    for g_idx, i_ref in enumerate(orbs):
                        ivl = ivl_grp[:, g_idx, :]
                        vii_list[i_ref] += (
                            lib.dot(ivl.real, ivl.real.T)
                            + lib.dot(ivl.imag, ivl.imag.T)
                        )

            for i_ref in range(self.nlo_per_cell):
                e1, u1_pcpao = get_osv1(
                    self.occ_energy[i_ref],
                    epao_list[i_ref],
                    vii_list[i_ref],
                    **param,
                )
                ref_es.append(e1)
                ref_us.append(lib.dot(xcano_list[i_ref], u1_pcpao))
        elif (hasattr(eris, "stream_pao_q")
                and getattr(self.pao, "_use_toeplitz", False)):
            epao_list = []
            xcano_list = []
            dom_cl = []
            vii_list = []
            npao_cell = self.pao.npao_cell
            for i_ref in range(self.nlo_per_cell):
                epao, xcano, pao_idx = _get_domain_eigh(i_ref)
                epao_list.append(epao)
                xcano_list.append(xcano)
                dom_cl.append(divmod(pao_idx, npao_cell))
                vii_list.append(
                    np.zeros((xcano.shape[1], xcano.shape[1]), dtype=np.float64)
                )

            for _, _, q_phase, b_q in eris.stream_pao_q(self.pao):
                for i_ref in range(self.nlo_per_cell):
                    ci, li = dom_cl[i_ref]
                    u_ph = xcano_list[i_ref] * q_phase[ci, None]
                    b_dom = b_q[ci, i_ref, li, :]
                    ivl = lib.dot(u_ph.T, b_dom)
                    vii_list[i_ref] += (
                        lib.dot(ivl.real, ivl.real.T)
                        + lib.dot(ivl.imag, ivl.imag.T)
                    )

            for i_ref in range(self.nlo_per_cell):
                e1, u1_pcpao = get_osv1(
                    self.occ_energy[i_ref],
                    epao_list[i_ref],
                    vii_list[i_ref],
                    **param,
                )
                ref_es.append(e1)
                ref_us.append(lib.dot(xcano_list[i_ref], u1_pcpao))
        else:
            for i_ref in range(self.nlo_per_cell):
                epao, xcano, _ = _get_domain_eigh(i_ref)
                pao2vir = self.pao.get_orbital_pao2vir_coeff(i_ref)
                if pao2vir.shape[1] != xcano.shape[0]:
                    raise ValueError(
                        "PAO projector/domain size mismatch for orbital "
                        f"{i_ref}: projector has {pao2vir.shape[1]} PAOs, "
                        f"orthogonalizer has {xcano.shape[0]} rows"
                    )
                projector = lib.dot(pao2vir, xcano)
                ivLR, ivLI = eris.get_projected_blk(i_ref, projector)
                vii = np.empty((xcano.shape[1], xcano.shape[1]))
                zdotCNtoR(ivLR, ivLI, ivLR.T, ivLI.T, cR=vii)

                e1, u1_pcpao = get_osv1(
                    self.occ_energy[i_ref], epao, vii, **param)
                ref_es.append(e1)
                ref_us.append(lib.dot(xcano, u1_pcpao))

        es = []
        us = []
        for _cell in range(self.ncell):
            for i_ref in range(self.nlo_per_cell):
                es.append(ref_es[i_ref].copy())
                us.append(ref_us[i_ref].copy())
        return es, us

    def get_canonical_projector(self, global_lo_idx):
        """Return this orbital's OSVs in the canonical virtual basis."""
        return lib.dot(
            self.pao.get_orbital_pao2vir_coeff(global_lo_idx),
            self.u[global_lo_idx],
        )

    def project_ao_rows(self, i, rows):
        """Contract ``rows`` over supercell AOs with the OSVs of orbital ``i``."""
        return lib.dot(self.pao.project_ao_rows(rows, self.pao.get_pao_idx(i)), self.u[i])

    def get_ovlp(self, pair_mask=None, force_update=False):
        if self.S is not None and not force_update:
            return self.S
        pair_index = self.pao.pair_index
        ref_mask = collapse_pair_mask_to_ref(pair_index, pair_mask)
        if getattr(self.pao, "_use_toeplitz", False) and self.pao._s_k_pao is not None:
            diag_blocks = [np.eye(self.nosv[i]) for i in range(self.nlo_per_cell)]
            self.S = self._build_kspace_osv_table(self.pao._s_k_pao, diag_blocks, ref_mask)
            return self.S
        s_osv = BlockToeplitzOSVTable(pair_index, self.nosv)
        for i in range(self.nlo_per_cell):
            s_osv.set_ref_block(i, i, np.eye(self.nosv[i]))
            uiT = self.u[i].T.conj()
            for j in np.where(ref_mask[i])[0]:
                j = int(j)
                if j == i or s_osv.has_ref_block(i, j):
                    continue
                s_pao = self.pao.get_orbital_pao_ovlp(i, j)
                s_osv.set_ref_block(i, j, reduce(lib.dot, (uiT, s_pao, self.u[j])))
        self.S = s_osv
        return self.S

    def get_fock(self, pair_mask=None, force_update=False):
        if self.F is not None and not force_update:
            return self.F
        pair_index = self.pao.pair_index
        ref_mask = collapse_pair_mask_to_ref(pair_index, pair_mask)
        if getattr(self.pao, "_use_toeplitz", False) and self.pao._f_k_pao is not None:
            diag_blocks = [np.diag(self.e[i]) for i in range(self.nlo_per_cell)]
            self.F = self._build_kspace_osv_table(self.pao._f_k_pao, diag_blocks, ref_mask)
            return self.F
        f_osv = BlockToeplitzOSVTable(pair_index, self.nosv)
        for i in range(self.nlo_per_cell):
            f_osv.set_ref_block(i, i, np.diag(self.e[i]))
            uiT = self.u[i].T.conj()
            for j in np.where(ref_mask[i])[0]:
                j = int(j)
                if j == i or f_osv.has_ref_block(i, j):
                    continue
                f_pao = self.pao.get_orbital_pao_fock(i, j)
                f_osv.set_ref_block(i, j, reduce(lib.dot, (uiT, f_pao, self.u[j])))
        self.F = f_osv
        return self.F
