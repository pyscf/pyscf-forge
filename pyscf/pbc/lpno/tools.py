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

import numpy as np
from functools import reduce
from pyscf.scf.addons import canonical_orth_
from pyscf.data.elements import chemcore
from pyscf import lib


def count_natorb_by_fraction(n, fraction):
    """Smallest number of leading natural orbitals that hold ``fraction`` of the total occupation.

    ``n`` holds nonnegative occupations in descending order. No orbital is kept
    if all of them are zero.
    """
    total = np.sum(n)
    if total == 0:
        return 0
    return min(np.count_nonzero(np.cumsum(n) < (fraction - 1e-12) * total) + 1, len(n))


def select_natorb(n, v, thresh=None, pct_occ=None, nact=None):
    nvir = v.shape[1]
    n = abs(n)
    order = np.argsort(n)[::-1]
    n, v = n[order], v[:, order]
    if nact is None:
        if pct_occ is None:
            if thresh is None:
                raise RuntimeError('No FNO thresholding variables are provided.')
            nact = np.count_nonzero(n > thresh)
        else:
            nact = count_natorb_by_fraction(n, pct_occ)
    nact = min(nact, nvir)
    vact = v[:, :nact]
    return vact


def pseudocano(vir_energy, vact):
    fvv = lib.dot(vact.T.conj()*vir_energy, vact)
    eact, v = np.linalg.eigh(fvv)
    vact = lib.dot(vact, v)
    return eact, vact


def safe_eigh(f, s, lindep_thr=1e-6):
    x = canonical_orth_(s, lindep_thr)
    forth = reduce(lib.dot, (x.T.conj(), f, x))
    e, u = np.linalg.eigh(forth)
    return e, lib.dot(x, u)


def summarize_domain(a, log, prefix, count_zero=False):
    a = np.array(a, copy=True)
    if not count_zero:
        a = a[a > 0]
    if a.size == 0:
        a = np.zeros(1)
    log.info('%s: Min %d | Max %d | Ave %d', prefix, a.min(), a.max(),
             a.mean().round().astype(int))


def guess_frozen(mol):
    '''Number of core orbitals to freeze, from PySCF's `chemcore`.

    Cores already removed by a pseudopotential or ECP are not counted again.
    '''
    return chemcore(mol)


class RaggedTensor1D:
    '''Contiguous storage for a list of tensors with different shapes.'''
    def __init__(self, shape=None, dtype=np.float64):
        if shape is not None:
            self.ntensor = len(shape)
            self.shape = shape
            self.size = np.asarray([np.prod(self.shape[i]) for i in range(self.ntensor)], dtype=int)
            self.loc = np.cumsum([0]+[self.size[i] for i in range(self.ntensor)]).astype(int)
            self.data = np.zeros(self.loc[-1], dtype=dtype)

    @property
    def dtype(self):
        return self.data.dtype

    def init_from_data(self, a):
        self.ntensor = len(a)
        self.shape = [x.shape for x in a]
        self.data = np.hstack([x.ravel() for x in a])
        self.size = np.asarray([np.prod(self.shape[i]) for i in range(self.ntensor)], dtype=int)
        self.loc = np.cumsum([0]+[self.size[i] for i in range(self.ntensor)]).astype(int)
        return self

    def __getitem__(self, index):
        return self.data[self.loc[index]:self.loc[index+1]].reshape(*self.shape[index])

    def __setitem__(self, index, val):
        if val.shape != tuple(self.shape[index]):
            raise ValueError(f'block {index} has shape {tuple(self.shape[index])}, got {val.shape}')
        self.data[self.loc[index]:self.loc[index+1]] = val.ravel()

    def copy(self):
        new = RaggedTensor1D(self.shape, self.data.dtype)
        new.data = self.data.copy()
        return new


def ao_index_by_atom(mol, atmlst):
    aoslices = mol.aoslice_by_atom()[:, 2:]
    ao_idx_lst = map(lambda x: np.arange(*x), aoslices[atmlst].reshape(-1, 2))
    ao_idx = reduce(np.union1d, ao_idx_lst)
    return ao_idx


def list_to_array(a):
    out = np.empty(len(a), dtype=object)
    out[:] = a
    return out
