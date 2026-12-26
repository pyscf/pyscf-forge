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

"""Boughton-Pulay atom domains and minimum-image vectors."""

import numpy as np

from pyscf import lib
from pyscf.pbc.lpno.tools import ao_index_by_atom, list_to_array


def get_bp_domain(mol, mos, s1e=None, bp_thr=0.999,
                  q_thr=None, atmlst=None):
    """BP domains based on the magnitude of partial Mulliken charges, which can be negative.

    Atoms are added by distance from the center, one shell of equally distant atoms at
    a time, so that symmetry-equivalent orbitals get equivalent domains.

    ``s1e`` is an array or any object that supports ``s1e @ x`` and ``s1e[np.ix_(p, q)]``.
    """
    if s1e is None:
        s1e = mol.pbc_intor('int1e_ovlp')
    if q_thr is None:
        q_thr = min(0.05, 5*(1-bp_thr))
    if atmlst is None:
        atmlst = np.arange(mol.natm)

    mos = np.asarray(mos)
    if mos.ndim == 1:
        mos = mos.reshape(-1, 1)
    assert mos.ndim == 2
    nao, nmo = mos.shape
    assert nao == mol.nao

    coords = mol.atom_coords()[atmlst]
    lattice = mol.lattice_vectors()
    aoslices = mol.aoslice_by_atom()[:, 2:]
    bp_atmlst = []

    for i in range(nmo):
        orbi = mos[:, i]
        s_orbi = s1e @ orbi
        GOP = orbi * s_orbi.conj()

        q = abs(np.asarray([GOP[slice(*aoslices[a])].sum() for a in atmlst]))

        center_id = np.argmax(q)
        _atms = atmlst[q > q_thr]
        if _atms.size == 0:
            _atms = atmlst[[center_id]]
        av = _compute_av(mol, s1e, _atms, s_orbi)

        if av < bp_thr:
            r12 = minimum_image_vectors(coords - coords[center_id], lattice)
            dist = np.linalg.norm(r12, axis=1)
            order = np.argsort(dist, kind='stable')
            shells = np.split(order, np.flatnonzero(np.diff(dist[order]) > 1e-4) + 1)
            for shell in shells:
                new_atms = np.setdiff1d(atmlst[shell], _atms)
                if new_atms.size == 0:
                    continue
                _atms = np.append(_atms, new_atms)
                av = _compute_av(mol, s1e, _atms, s_orbi)
                if av >= bp_thr:
                    break
        bp_atmlst.append(_atms)

    return list_to_array(bp_atmlst)


def _compute_av(mol, s1e, atmlst, s_mo, lindep_thr=1e-6):
    """Compute the BP value ``v^H S^+ v`` of an orbital from ``s_mo = s1e @ mo``.

    The pseudoinverse of the overlap ``S`` of the AOs on ``atmlst`` drops the
    eigenvectors with eigenvalues of at most ``lindep_thr``.
    """
    ao_idx = ao_index_by_atom(mol, atmlst)
    e, u = np.linalg.eigh(s1e[np.ix_(ao_idx, ao_idx)])
    keep = e > lindep_thr
    v = lib.dot(u[:, keep].conj().T, s_mo[ao_idx][:, None])
    return np.sum(abs(v)**2 / e[keep, None])


def minimum_image_vectors(vectors, lattice, tol=1e-4):
    """Shortest periodic images of Cartesian ``vectors`` of shape ``(..., 3)``.

    Rounding fractional coordinates alone can miss the shortest image in a
    skewed cell, so all lattice shifts that could shorten the rounded vectors
    are searched. Images whose lengths agree within ``tol`` are tied. A tie is
    broken by a rule that gives ``v`` and ``-v`` the same line.
    """
    inv_lattice = np.linalg.inv(lattice)
    frac = np.asarray(vectors) @ inv_lattice
    folded = (frac - np.rint(frac)) @ lattice
    length = np.linalg.norm(folded, axis=-1)
    if length.size == 0:
        return folded
    nmax = (length.max() * np.linalg.norm(inv_lattice, axis=0) + 0.5).astype(int)
    shifts = lib.cartesian_prod([np.arange(-n, n+1) for n in nmax]) @ lattice
    for shift in shifts:
        length = np.minimum(length, np.linalg.norm(folded + shift, axis=-1))

    images = np.zeros_like(folded)
    best = np.full(length.shape, -1.0)
    for shift in shifts:
        image = folded + shift
        tied = np.linalg.norm(image, axis=-1) <= length + tol
        rank = np.where(tied, abs(image @ (1.0, 0.6180, 0.4142)), -1.0)
        better = rank > best + tol
        images[better] = image[better]
        best = np.where(better, rank, best)
    return images
