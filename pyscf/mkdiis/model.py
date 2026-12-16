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
# Author: Fang Sun <fts@ucla.edu>
#

'''
The model kernel of MK-DIIS: the Hartree response fitted in a small auxiliary basis.
'''

import numpy
from pyscf import df, lib
from pyscf.data import radii
from pyscf.data.elements import charge as elem_charge

PRESETS = {'spd': 'spd', 's': 's', 'jfit': 'def2-universal-jfit'}


class AuxHartreeModel:
    '''Hartree kernel fitted in an auxiliary basis,
    K~[dD]_mn = sum_PQ (mn|P) (J^-1)_PQ sum_ls (Q|ls) dD_ls.

    Attributes:
        kind : str
            'spd': one s, one p and one d Gaussian on every atom heavier than He and one s Gaussian on H and He,
            all with exponent theta / R_cov^2 (R_cov: covalent radius), as in TDDFT-ris.  The default.
            's': one s Gaussian per atom with the same exponent.
            Any other string is taken as a PySCF auxiliary basis, e.g. 'def2-universal-jfit', which is close to
            the exact Hartree kernel and much more expensive.
        theta : float
            Exponent scale of the 's' and 'spd' models (0.2).
        store : str
            'dense': the three-index integrals as an (naux, nao, nao) array, for the Woodbury solver.
            'tril': the lower triangle of the AO pairs as an (npair, naux) array, for the conjugate-gradient solver.
        screen : float
            With the 'tril' store, drop the shell pairs whose Gaussian-product envelope exp(-a b R^2 / (a + b)) of
            the most diffuse primitives is below this value (0 keeps all pairs).

    The Coulomb metric of a minimal auxiliary basis has a condition number of 1e7 to 1e11 on molecules, so the
    model is kept in double precision.
    '''

    def __init__(self, kind='spd', theta=0.2, lindep=1e-10, store='dense', screen=0.0):
        self.kind = PRESETS.get(kind, kind)
        self.theta = theta
        self.lindep = lindep
        self.store = store
        self.screen = screen
        self.W = self.T = None

    def build(self, mol):
        if self.kind in ('s', 'spd'):
            basis = {}
            for label, _ in mol._atom:
                z = elem_charge(label)
                alpha = self.theta / radii.COVALENT[z] ** 2
                shells = [[0, [alpha, 1.0]]]
                if self.kind == 'spd' and z > 2:
                    shells += [[1, [alpha, 1.0]], [2, [alpha, 1.0]]]
                basis[label] = shells
            auxmol = df.addons.make_auxmol(mol, basis)
        else:
            auxmol = df.addons.make_auxmol(mol, self.kind)
        nao, naux = mol.nao, auxmol.nao
        j2c = auxmol.intor('int2c2e')
        w, v = numpy.linalg.eigh(j2c)
        keep = w > self.lindep * w.max()
        self.W = (v[:, keep] / w[keep]) @ v[:, keep].T
        self.cond_j = float(w.max() / w[keep].min())
        if self.store == 'dense':
            int3c = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s1').reshape(nao, nao, naux)
            self.T = numpy.ascontiguousarray(int3c.transpose(2, 0, 1))
        else:
            self._build_tril(mol, auxmol)
        self.naux = naux
        return self

    def _build_tril(self, mol, auxmol, block=48):
        nao = mol.nao
        self.nao = nao
        self.diag = numpy.arange(nao) * (numpy.arange(nao) + 3) // 2
        self.mask = None
        if self.screen > 0:
            # Overlaps are no good here: same-centre s-p pairs have zero overlap but a dipole.
            amin = numpy.array([mol.bas_exp(i).min() for i in range(mol.nbas)])
            xyz = mol.atom_coords()[[mol.bas_atom(i) for i in range(mol.nbas)]]
            r2 = ((xyz[:, None] - xyz[None]) ** 2).sum(-1)
            env = numpy.exp(-amin[:, None] * amin[None] / (amin[:, None] + amin[None]) * r2)
            shell_of = numpy.repeat(numpy.arange(mol.nbas), numpy.diff(mol.ao_loc_nr()))
            keep = env[shell_of[:, None], shell_of[None, :]] >= self.screen
            self.mask = numpy.nonzero(keep[numpy.tril_indices(nao)])[0]
        npair = nao * (nao + 1) // 2 if self.mask is None else self.mask.size
        self.T = numpy.empty((npair, auxmol.nao))
        aloc = auxmol.ao_loc_nr()
        for k0 in range(0, auxmol.nbas, block):
            k1 = min(k0 + block, auxmol.nbas)
            blk = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s2ij',
                                   shls_slice=(0, mol.nbas, 0, mol.nbas, k0, k1))
            self.T[:, aloc[k0]:aloc[k1]] = blk if self.mask is None else blk[self.mask]
        self.npair = npair

    def _pack(self, dm):
        d = lib.pack_tril(dm + dm.T)
        d[self.diag] *= 0.5
        return d if self.mask is None else d[self.mask]

    def tvec(self, dm_total):
        '''(P|dD): the auxiliary-basis projection of a total density change.'''
        if self.store == 'dense':
            return numpy.einsum('Pmn,mn->P', self.T, dm_total)
        return self._pack(dm_total) @ self.T

    def apply(self, dm_total):
        '''K~[dD] in the AO basis.'''
        u = self.W @ self.tvec(dm_total)
        if self.store == 'dense':
            return numpy.einsum('Pmn,P->mn', self.T, u)
        v = self.T @ u
        if self.mask is not None:
            full = numpy.zeros(self.nao * (self.nao + 1) // 2)
            full[self.mask] = v
            v = full
        return lib.unpack_tril(v)

    def vo(self, mo_occ_coeff, mo_vir_coeff):
        '''(P|ai) for virtual orbitals a and occupied orbitals i (dense store).'''
        return numpy.einsum('mv,Pmo->Pvo', mo_vir_coeff, self.T @ mo_occ_coeff, optimize=True)
