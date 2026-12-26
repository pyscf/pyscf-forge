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

"""Supercell quantities of the k-point local MP2 methods without a supercell SCF.

Every translation-invariant supercell matrix ``A[(R, p), (S, q)]`` depends on
the cell difference ``R - S`` only, so it is stored as the ``(ncell, p, q)``
blocks ``A[(R - S, p), (0, q)]``.
"""

from functools import cached_property

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.df.df import GDF
from pyscf.pbc.df.mdf import MDF
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.lno.tools import k2s_scf
from pyscf.pbc.lpno.ao2mo import has_frozen_virtuals
from pyscf.pbc.lpno.base import is_unitary_rotation
from pyscf.pbc.lpno.kpts2supcell import (
    check_translation_invariant_fock,
    check_translation_symmetric_lo,
    full_bz_orbitals,
    get_k2s_phase,
    real_lo_coeff,
    s2k_mo_coeff,
)
from pyscf.pbc.tools import k2gamma


def _expand_trs_mf(kmf):
    """Expand a symmetry-reduced KSCF to the full BZ."""
    from pyscf.pbc import scf
    if not isinstance(kmf.kpts, KPoints):
        return kmf
    kpts_bz, mo_coeff, mo_energy, mo_occ = full_bz_orbitals(
        kmf.kpts, kmf.mo_coeff, kmf.mo_energy, kmf.mo_occ)
    mf_bz = scf.KRHF(kmf.cell, kpts=kpts_bz).density_fit(auxbasis=kmf.with_df.auxbasis)
    mf_bz.mo_coeff = mo_coeff
    mf_bz.mo_energy = mo_energy
    mf_bz.mo_occ = mo_occ
    mf_bz.e_tot = kmf.e_tot
    mf_bz.converged = kmf.converged
    mf_bz.max_memory = kmf.max_memory
    mf_bz.with_df = kmf.with_df
    mf_bz.kpts = kpts_bz
    return mf_bz


def _drop_placeholder_orbitals(kmf):
    """Remove the zero columns that stand for linearly dependent functions in ``kmf.mo_coeff``.

    KSCF fills the orbitals of every k-point up to ``nao``, so the k-points
    only seem to have the same number of orbitals. ``kmf`` is not changed.
    """
    valid = [np.any(np.asarray(c) != 0, axis=0) for c in kmf.mo_coeff]
    if all(np.all(v) for v in valid):
        return kmf
    kmf = kmf.copy()
    kmf.mo_coeff, kmf.mo_energy, kmf.mo_occ = (
        [np.asarray(x)[..., v] for x, v in zip(xs, valid)]
        for xs in (kmf.mo_coeff, kmf.mo_energy, kmf.mo_occ))
    return kmf


def check_density_fitting(kmf):
    """Raise unless ``kmf`` holds the GDF or RSDF integrals of a 3D cell."""
    with_df = getattr(kmf, 'with_df', None)
    if not isinstance(with_df, GDF) or isinstance(with_df, MDF):
        raise TypeError('k-point local MP2 needs a KSCF object with GDF or RSDF integrals, '
                        f'got with_df = {type(with_df).__name__}.')
    if kmf.cell.dimension != 3:
        raise NotImplementedError(
            f'k-point local MP2 supports cell.dimension = 3 only, got {kmf.cell.dimension}. '
            'Use a 3D cell with vacuum for slabs and wires.')
    if with_df._cderi is None:
        raise RuntimeError('DF integrals not found. Rerun the KSCF with density fitting.')


def check_kpoint_reference(kmf, kmesh):
    """Raise unless ``kmf`` is closed-shell on the ordered Gamma-centered mesh ``kmesh``.

    The cell of a supercell orbital and the k-point of a Bloch orbital share
    one index order, that of ``cell.make_kpts(kmesh)``. Shifts by reciprocal
    lattice vectors are allowed.
    """
    kpts = np.asarray(kmf.kpts).reshape(-1, 3)
    grid = lib.cartesian_prod([np.arange(n) for n in kmesh]) / np.asarray(kmesh)
    ordered = len(grid) == len(kpts)
    if ordered:
        diff = kmf.cell.get_scaled_kpts(kpts) - grid
        ordered = abs(diff - diff.round()).max() < 1e-6
    if not ordered:
        raise ValueError(
            f'The {len(kpts)} k-points are not the Gamma-centered mesh {list(kmesh)} in the '
            'order of cell.make_kpts(kmesh). Pass the kmesh argument if it was inferred.')
    if len(kmf.mo_occ) != len(kpts):
        raise NotImplementedError('k-point local MP2 needs a restricted closed-shell reference.')
    nocc = set()
    for occ in kmf.mo_occ:
        occ = np.asarray(occ)
        if np.any(np.minimum(abs(occ), abs(occ - 2)) > 1e-8):
            raise NotImplementedError(
                'k-point local MP2 needs occupations of 0 or 2 at every k-point.')
        nocc.add(np.count_nonzero(occ > 1))
    if len(nocc) != 1:
        raise NotImplementedError(
            'k-point local MP2 needs the same number of occupied bands at every k-point.')


def kspace_to_ref_blocks(a_k, phase):
    """Real-space blocks ``A[(R, p), (0, q)]`` of the k-diagonal operator ``a_k``."""
    blocks = np.einsum('Rk,kpq->Rpq', phase, np.asarray(a_k)).real
    return np.ascontiguousarray(blocks) / np.sqrt(phase.shape[0])


class SupercellGeometry:
    """Atoms, AO offsets and lattice of the k-mesh supercell, without its basis or integrals.

    Cells, atoms and AOs are ordered as in ``pyscf.pbc.tools.super_cell(cell, kmesh)``.

    Attributes:
        translations : (ncell, 3) ndarray
            Lattice translation of each cell in Bohr.
        cell_sub, cell_add : (ncell, ncell) int ndarray
            Index of the cell ``a - b`` and ``a + b``, modulo the supercell.
        a : (3, 3) ndarray
            Supercell lattice vectors in Bohr.
    """

    def __init__(self, cell, kmesh):
        self.unit_cell = cell
        self.kmesh = np.asarray(kmesh, dtype=int)
        self.ncell = int(np.prod(self.kmesh))
        self.translations = k2gamma.translation_vectors_for_kmesh(cell, self.kmesh)
        grid = lib.cartesian_prod([np.arange(n) for n in self.kmesh])
        self.cell_sub = self._cell_index(grid[:, None] - grid)
        self.cell_add = self._cell_index(grid[:, None] + grid)
        self.a = np.einsum('i,ij->ij', self.kmesh, cell.lattice_vectors())
        self.natm = self.ncell * cell.natm
        self.nao = self.ncell * cell.nao_nr()

    def _cell_index(self, grid):
        return np.ravel_multi_index(tuple(np.moveaxis(grid % self.kmesh, -1, 0)), self.kmesh)

    def lattice_vectors(self):
        return self.a

    def atom_coords(self):
        coords = self.translations.reshape(-1, 1, 3) + self.unit_cell.atom_coords()
        return coords.reshape(-1, 3)

    def aoslice_by_atom(self):
        cell = self.unit_cell
        nbas, nao = cell.nbas, cell.nao_nr()
        shift = np.arange(self.ncell)[:, None, None] * np.array([nbas, nbas, nao, nao])
        return (shift + cell.aoslice_by_atom()).reshape(-1, 4)


class BlockToeplitzMatrix:
    """Supercell matrix held as ``blocks[R - S]``. Supports ``A @ x`` and ``A[np.ix_(p, q)]``."""

    def __init__(self, blocks, cell_sub):
        self.blocks = np.asarray(blocks)
        self.cell_sub = np.asarray(cell_sub)
        self.ncell, self.nrow, self.ncol = self.blocks.shape
        if self.cell_sub.shape != (self.ncell, self.ncell):
            raise ValueError(
                f'{self.ncell} blocks do not match cell_sub of shape {self.cell_sub.shape}')

    @property
    def shape(self):
        return self.ncell * self.nrow, self.ncell * self.ncol

    def __matmul__(self, x):
        x = np.asarray(x)
        x_cell = x.reshape(self.ncell, self.ncol, -1)
        out = 0
        for shift, block in enumerate(self.blocks):
            out = out + np.matmul(block, x_cell[self.cell_sub[:, shift]])
        return out.reshape((self.shape[0],) + x.shape[1:])

    def __getitem__(self, idx):
        rows, cols = idx
        row_cell, p = np.divmod(rows, self.nrow)
        col_cell, q = np.divmod(cols, self.ncol)
        return self.blocks[self.cell_sub[row_cell, col_cell], p, q]


class KPointReferenceMixin:
    """Occupied-space data of a k-point local MP2 driver, computed from its KSCF object.

    ``_scf``, ``mol``, ``cell``, ``mo_coeff`` and ``mo_energy`` describe the
    Gamma-point supercell and are built by ``k2s_scf`` on first access.
    ``mo_occ`` holds the k-point occupations in ascending order of energy, which
    is the order of the supercell orbitals. ``foo`` and ``check_sanity`` use
    k-space data only, unless ``_scf``, ``mo_coeff`` or ``mo_energy`` has been
    assigned or built. They then use the supercell attributes, so an assigned
    value takes effect. A supercell SCF object given by the user is used for all
    of them.
    """

    _kspace_reference = False

    def _init_kpoint_reference(self, kmf, lo_coeff, kmesh=None):
        """Set the k-point attributes and return ``lo_coeff`` as a real array."""
        check_density_fitting(kmf)
        kmf = _drop_placeholder_orbitals(_expand_trs_mf(kmf))
        if kmesh is None:
            kmesh = k2gamma.kpts_to_kmesh(kmf.cell, kmf.kpts)
        self._kscf = kmf
        self.kpts = kmf.kpts
        self.kmesh = np.asarray(kmesh, dtype=int)
        check_kpoint_reference(kmf, self.kmesh)
        lo_coeff = real_lo_coeff(lo_coeff)
        check_translation_symmetric_lo(lo_coeff, self.kmesh, kmf.cell.nao_nr())
        self.nlo = lo_coeff.shape[1]
        self.nlo_per_cell = self.nlo // len(kmf.kpts)
        self._cell_sub = SupercellGeometry(kmf.cell, self.kmesh).cell_sub
        return lo_coeff

    def _set_kspace_reference(self):
        """Replace the attributes that ``MP2.__init__`` copied from the KSCF object."""
        self._discard('_scf', 'mol', 'mo_coeff', 'mo_energy', 'mo_occ')
        self._kspace_reference = True

    def _discard(self, *names):
        for name in names:
            self.__dict__.pop(name, None)

    def _has_supercell(self, *names):
        """Whether any of the supercell attributes ``names`` has been assigned or built."""
        return not self._kspace_reference or any(name in self.__dict__ for name in names)

    def reset(self, mol=None):
        """Discard cached reference attributes without building the supercell.

        ``mol`` is a new unit cell, which is passed to ``_kscf.reset``. Run the
        KSCF again and set ``lo_coeff`` before the next ``kernel()``. Without
        ``mol``, the KSCF object and its density-fitting tensor are kept. If the
        user gave a supercell SCF object, that object is reset with ``mol``.
        """
        if self._kspace_reference:
            self._discard('_scf', 'mol', '_k_mo_order')
            if mol is not None:
                self._kscf.reset(mol)
        else:
            super().reset(mol)
        self._discard('cell', 'mo_coeff', 'mo_energy', 'mo_occ', '_ovlp_k')
        self._s1e = None
        self._foo = None
        return self

    @cached_property
    def _scf(self):
        mf = k2s_scf(self._kscf, kmesh=self.kmesh)
        nmo = sum(len(e) for e in self._kscf.mo_energy)
        if mf.mo_energy.size != nmo:
            raise RuntimeError(
                f'The supercell has {mf.mo_energy.size} orbitals, but the k-points have {nmo}. '
                'The KSCF dropped linearly dependent functions in another way than '
                'pyscf.scf.hf.overlap_zero_eigenvalue_threshold.')
        return mf

    @cached_property
    def mol(self):
        return self._scf.mol

    @cached_property
    def cell(self):
        return self._scf.cell

    @cached_property
    def mo_coeff(self):
        return self._scf.mo_coeff

    @cached_property
    def mo_energy(self):
        return self._scf.mo_energy

    @cached_property
    def _k_mo_order(self):
        energy = np.concatenate([np.asarray(e).real for e in self._kscf.mo_energy])
        return np.argsort(energy, kind='stable')

    @cached_property
    def mo_occ(self):
        if '_scf' in self.__dict__:
            return self._scf.mo_occ
        occ = np.concatenate([np.asarray(occ) for occ in self._kscf.mo_occ])
        return occ[self._k_mo_order]

    @cached_property
    def _ovlp_k(self):
        return np.asarray(self._kscf.get_ovlp())

    def has_overridden_orbitals(self):
        """Whether the supercell orbitals or energies differ from those of the KSCF object."""
        if 'mo_coeff' in self.__dict__:
            scf = self.__dict__.get('_scf')
            if scf is None or self.mo_coeff is not scf.mo_coeff:
                return True
        if not self._has_supercell('mo_energy'):
            return False
        energy = np.concatenate([np.asarray(e).real for e in self._kscf.mo_energy])
        return (np.shape(self.mo_energy) != energy.shape
                or abs(self.mo_energy - np.sort(energy)).max() > 1e-6)

    def get_e_hf(self):
        """HF energy of the reference SCF per unit cell."""
        return self._kscf.e_tot

    def _k_phase(self):
        return get_k2s_phase(self._kscf.cell, self._kscf.kpts, self.kmesh)

    def _active_occ_k(self):
        """Coefficients and energies of the active occupied Bloch orbitals at each k-point."""
        kmf = self._kscf
        active = np.empty(self._k_mo_order.size, dtype=bool)
        active[self._k_mo_order] = self.get_split_mask()[1]
        offsets = np.cumsum([len(e) for e in kmf.mo_energy])[:-1]
        return [(np.asarray(c)[:, m], np.asarray(e).real[m])
                for c, e, m in zip(kmf.mo_coeff, kmf.mo_energy,
                                   np.split(active, offsets))]

    def _lo_ref_k(self):
        """Bloch transform ``(nkpts, nao, nlo_per_cell)`` of the reference-cell LOs."""
        return s2k_mo_coeff(self._kscf.cell, self._kscf.kpts,
                            self.lo_coeff[:, :self.nlo_per_cell], kmesh=self.kmesh)

    @property
    def foo(self):
        if self._foo is None:
            if self._has_supercell('_scf', 'mo_coeff', 'mo_energy'):
                return super().foo
            self._foo = self._kspace_foo()
        return self._foo

    def _kspace_foo(self):
        phase = self._k_phase()
        nkpts = phase.shape[1]
        npc = self.nlo_per_cell
        foo_k = np.empty((nkpts, npc, npc), dtype=np.complex128)
        for k, (lo, (occ, energy)) in enumerate(
                zip(self._lo_ref_k(), self._active_occ_k())):
            u = lib.dot(lib.dot(lo.conj().T, self._ovlp_k[k]), occ)
            foo_k[k] = lib.dot(u * energy, u.conj().T)
        foo_ref = nkpts * kspace_to_ref_blocks(foo_k, phase)
        return foo_ref[self._cell_sub].transpose(0, 2, 1, 3).reshape(self.nlo, self.nlo)

    def check_sanity(self):
        """Raise unless the reference and ``lo_coeff`` meet the assumptions of the method.

        ``lo_coeff`` must be real, orthonormal and translation-symmetric, and
        span the active occupied orbitals. Frozen virtual orbitals and
        overridden orbital energies must keep the translation symmetry.
        An unconverged KSCF reference and unknown attributes only warn.
        """
        lib.StreamObject.check_sanity(self)
        if not self._kscf.converged:
            logger.warn(self, 'The KSCF reference is not converged.')
        nao = self._kscf.cell.nao_nr()
        check_density_fitting(self._kscf)
        check_kpoint_reference(self._kscf, self.kmesh)
        self.lo_coeff = real_lo_coeff(self.lo_coeff)
        shape = (len(self._cell_sub) * nao, self.nlo)
        if self.lo_coeff.shape != shape:
            raise ValueError(f'lo_coeff has shape {self.lo_coeff.shape}, expected {shape}.')
        check_translation_symmetric_lo(self.lo_coeff, self.kmesh, nao)
        if has_frozen_virtuals(self) or self.has_overridden_orbitals():
            for coeff, energy in list(zip(self.split_mo_coeff(), self.split_mo_energy()))[1:3]:
                check_translation_invariant_fock(coeff, energy, self.s1e, self.kmesh, nao)
        if self._has_supercell('_scf', 'mo_coeff'):
            super().check_sanity()
            return
        lo_k = np.sqrt(len(self._kscf.kpts)) * self._lo_ref_k()
        for k, (occ, _) in enumerate(self._active_occ_k()):
            if not is_unitary_rotation(occ, lo_k[k], self._ovlp_k[k]):
                msg = ('localized orbitals are not unitary rotations of active occupied '
                       f'orbitals at k-point {k}, or are not orthonormal.')
                logger.new_logger(self).error(msg)
                raise RuntimeError(msg)
