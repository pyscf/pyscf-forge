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

"""Deterministic selection of interpolation points on a periodic FFT grid."""

import numpy as np
from scipy.spatial import cKDTree

from pyscf import __config__, lib
from pyscf.pbc.symm import geom

CHOLESKY_TOL = getattr(__config__, 'pbc_isdf_cholesky_tol', 1e-12)


def _voronoi(cell, coords):
    """Nearest atom including all images that can minimize the distance."""
    a = cell.lattice_vectors()
    inv = np.linalg.inv(a)
    # Fractional rounding gives an upper bound on the nearest distance.
    # Project that ball on each dual vector to bound the image indices.
    corners = lib.cartesian_prod([(-.5, .5)] * 3)
    radius = np.linalg.norm(corners @ a, axis=1).max()
    bounds = np.ceil(radius * np.linalg.norm(inv, axis=0)).astype(int)
    shifts = lib.cartesian_prod([np.arange(-m, m + 1) for m in bounds])
    centers = cell.get_scaled_atom_coords() % 1
    images = (shifts[:, None, :] + centers).reshape(-1, 3) @ a
    return cKDTree(images).query((coords @ inv % 1) @ a)[1] % cell.natm


def _grid_symmetry(cell, mesh):
    """Space group operations acting as permutations of grid indices."""
    mesh = np.asarray(mesh)
    rotations, translations = [], []
    for op in geom.search_space_group_ops(cell):
        rot = op.rot * mesh[:, None] / mesh
        trans = op.trans * mesh
        if (np.array_equal(rot, np.rint(rot)) and
                np.all(abs(trans - np.rint(trans)) <= geom.SYMPREC * mesh)):
            rotations.append(rot.astype(int))
            translations.append(np.rint(trans).astype(int))

    rotations = np.asarray(rotations)
    translations = np.asarray(translations)

    def orbit(i):
        xyz = rotations @ np.array(np.unravel_index(i, mesh)) + translations
        return np.unique(np.ravel_multi_index(xyz.T, mesh, mode='wrap'))

    return orbit


def _pivot(ao, indices, target, orbit):
    """Pivot G(g,h) = sum_k |AO_k(g) AO_k(h)^H|^2 one orbit at a time."""
    n = min(len(indices), int(np.ceil(target)))
    if n == 0:
        return []
    diag = np.sum(np.sum(abs(ao)**2, axis=2)**2, axis=0)
    tol = CHOLESKY_TOL * diag.max()
    factor = np.empty((n, len(diag)))
    selected = []
    rank = 0
    while rank < n and diag.max() > tol:
        group = orbit(indices[diag.argmax()])
        selected.extend(group)
        # A symmetry orbit may span several atomic Voronoi cells.
        for i in np.flatnonzero(np.isin(indices, group)):
            if diag[i] <= tol:
                continue
            col = np.sum(abs(ao @ ao[:, i, :, None].conj())**2, axis=0).ravel()
            prev = factor[:rank]
            col -= prev[:, i] @ prev
            col /= np.sqrt(diag[i])
            factor[rank] = col
            diag -= col**2
            diag[i] = 0
            rank += 1
            if rank == n:
                break
    return selected


def select_points(cell, mesh, coords, ao, ratio, partition):
    orbit = _grid_symmetry(cell, mesh)
    if partition == 'global':
        selected = _pivot(ao, np.arange(len(coords)), ratio * cell.nao, orbit)
    else:
        owners = _voronoi(cell, coords)
        selected = []
        for atom, (_, _, start, end) in enumerate(cell.aoslice_by_atom()):
            idx = np.flatnonzero(owners == atom)
            selected.extend(_pivot(ao[:, idx], idx, ratio * (end - start), orbit))
    if not selected:
        raise ValueError('No independent AO products on the FFT grid')
    return np.unique(selected)
