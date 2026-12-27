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

"""Pair data of the periodic local MP2 methods.

A pair ``(i, j)`` has ``i`` in the reference cell and ``j`` anywhere in the
supercell. Its amplitudes are ``t[p, q]`` with the first virtual index in the
columns of ``ca`` and the second in the columns of ``cb``. Both bases are
coefficients over the supercell canonical virtual orbitals ``vir_coeff``.
"""

import numpy as np

from pyscf import lib
from pyscf.pbc.lpno.kpao_mp2 import PAO_KEYS


def _key(i, j):
    return '%d_%d' % (i, j)


def _unkey(key):
    i, j = key.split('_')
    return int(i), int(j)


def _pack_pairs(d):
    return {_key(i, j): v for (i, j), v in d.items()}


def _unpack_pairs(d):
    return {_unkey(k): v for k, v in d.items()}


def _pack_energy(e):
    if e is None:
        return None
    return {'total': np.asarray(e),
            'ss': np.asarray(getattr(e, 'e_corr_ss', e * 0.5)),
            'os': np.asarray(getattr(e, 'e_corr_os', e * 0.5))}


def _unpack_energy(d):
    if d is None:
        return None
    return lib.tag_array(d['total'], e_corr_ss=d['ss'], e_corr_os=d['os'])


class PairData(lib.StreamObject):
    '''Data a local coupled-cluster code takes from the periodic local MP2 step.

    Built by KPNOMP2 and kdOSVMP2 when ``mp.keep_pair_data = True`` and
    available as ``mp.pair_data`` after ``mp.kernel()``. Pairs are
    ``(i, j)`` with ``i`` in the reference cell and ``j`` any supercell LO.
    Arrays of shape (nlo_per_cell, nlo) are indexed the same way.

    Attributes:
        kind : 'pno' for KPNOMP2, 'osv' for kdOSVMP2
        nlo_per_cell, nlo : int
            Number of localized occupied orbitals (LOs) in the reference cell
            and in the supercell.
        kmesh : (3,) int ndarray
        cell_index : (ncell, 3) int ndarray
            Lattice translation of each cell of the supercell. LO ``j`` is
            the LO ``j % nlo_per_cell`` of cell ``j // nlo_per_cell``.
        cell_sub : (ncell, ncell) int ndarray
            ``cell_sub[a, b]`` is the cell ``a - b``.
        lo_coeff : (nao_sc, nlo) ndarray
            LOs over the supercell AOs.
        foo : (nlo, nlo) ndarray
            Fock matrix in the LO basis.
        vir_coeff : (nao_sc, nvir_sc) ndarray
            Supercell canonical virtual orbitals. Every pair basis is
            expressed over these.
        vir_energy : (nvir_sc,) ndarray
            Their orbital energies.
        params : dict
            The thresholds and modes of the run that built the data.
        mask_strong, mask_weak, mask_dist : (nlo_per_cell, nlo) bool ndarray
            The pair tiers. Strong pairs have coupled amplitudes. Weak pairs
            have semicanonical MP2 amplitudes in their own pair domain.
            Distant pairs have a dipole-model energy only. For kdOSVMP2 the
            near pairs are the strong pairs and there are no weak pairs.
        t2 : dict {(i, j): ndarray}
            Amplitudes of the strong pairs, which are ``mp.t2``. For KPNOMP2
            they are in the PNO basis of the pair and also serve as the
            starting guess of a coupled-cluster code. For kdOSVMP2 the first
            index is in the OSVs of ``i`` and the second in the OSVs of ``j``.
        pno_coeff, pno_energy : dict {(i, j): ndarray}
            KPNOMP2. PNO coefficients (nvir_sc, npno) of each strong pair and
            the semicanonical orbital energies (npno,) of those PNOs.
        osv_coeff, osv_energy : list of ndarray
            kdOSVMP2. OSV coefficients (nvir_sc, nosv) and orbital energies
            (nosv,) of every supercell LO.
        weak_t2, weak_coeff, weak_energy : dict {(i, j): ndarray}
            KPNOMP2. For each weak pair, the semicanonical amplitudes
            (npsv, npsv), the pair domain (nvir_sc, npsv) and its orbital
            energies (npsv,). A coupled-cluster code that uses a different
            strong and weak cutoff can build PNOs for a weak pair from these.
        e_semican : (nlo_per_cell, nlo) ndarray
            KPNOMP2. Semicanonical MP2 pair energy of every pair that was not
            screened as distant, strong pairs included. The diagonal pairs
            that are not compressed have none. Use it to move a pair between
            strong and weak with another cutoff. The ``e_corr_ss`` and
            ``e_corr_os`` attributes give the spin components.
        e_weak, e_dist : (nlo_per_cell, nlo) ndarray
            Energy of each weak pair, and the dipole-model energy of each
            distant pair. Both carry ``e_corr_ss`` and ``e_corr_os``.
        dist_dvv : (nvir_sc, nvir_sc) ndarray
            Unrelaxed virtual density of the dipole-model amplitudes of the
            distant pairs, over the supercell canonical virtual orbitals.
            It is the sum over the pairs (i, j) of ``2 c_j (t^T t) c_j^T``.
            None if no pair is distant.
        dist_doo : (nlo,) ndarray
            The matching occupied density. It is diagonal in the LOs, and
            ``dist_doo[j]`` is the sum over the pairs (i, j) of ``2 sum(t**2)``.

    ``pno_coeff`` (``osv_coeff``) takes 8 * nvir_sc * sum(npno) bytes over the
    strong pairs (8 * nvir_sc * sum(nosv) over the LOs), and the weak pairs
    take the same for their pair domains.
    '''

    def __init__(self, kind, nlo_per_cell, nlo):
        self.kind = kind
        self.nlo_per_cell = nlo_per_cell
        self.nlo = nlo
        self.kmesh = None
        self.cell_index = None
        self.cell_sub = None
        self.lo_coeff = None
        self.foo = None
        self.vir_coeff = None
        self.vir_energy = None
        self.params = {}
        self.mask_strong = None
        self.mask_weak = None
        self.mask_dist = None
        self.t2 = None
        self.pno_coeff = None
        self.pno_energy = None
        self.osv_coeff = None
        self.osv_energy = None
        self.weak_t2 = {}
        self.weak_coeff = {}
        self.weak_energy = {}
        self.e_semican = None
        self.e_weak = None
        self.e_dist = None
        self.dist_dvv = None
        self.dist_doo = None

    def strong_blocks(self, t2=None):
        '''Yield (i, j, t, ca, cb) for the strong pairs in ``t2`` (default ``self.t2``).'''
        if t2 is None:
            t2 = self.t2
        for (i, j), t in t2.items():
            if self.kind == 'pno':
                c = self.pno_coeff[i, j]
                yield i, j, t, c, c
            else:
                yield i, j, t, self.osv_coeff[i], self.osv_coeff[j]

    def weak_blocks(self):
        '''Yield (i, j, t, ca, cb) for the weak pairs.'''
        for (i, j), t in self.weak_t2.items():
            c = self.weak_coeff[i, j]
            yield i, j, t, c, c

    def save(self, chkfile, key='pair_data'):
        '''Write to an HDF5 chkfile, as ``lib.chkfile.dump`` does.'''
        d = {
            'kind': self.kind,
            'nlo_per_cell': self.nlo_per_cell,
            'nlo': self.nlo,
            'kmesh': self.kmesh,
            'cell_index': self.cell_index,
            'cell_sub': self.cell_sub,
            'lo_coeff': self.lo_coeff,
            'foo': self.foo,
            'vir_coeff': self.vir_coeff,
            'vir_energy': self.vir_energy,
            'params': {k: v for k, v in self.params.items() if v is not None},
            'mask_strong': self.mask_strong,
            'mask_weak': self.mask_weak,
            'mask_dist': self.mask_dist,
            't2': _pack_pairs(self.t2),
            'weak_t2': _pack_pairs(self.weak_t2),
            'weak_coeff': _pack_pairs(self.weak_coeff),
            'weak_energy': _pack_pairs(self.weak_energy),
            'e_semican': _pack_energy(self.e_semican),
            'e_weak': _pack_energy(self.e_weak),
            'e_dist': _pack_energy(self.e_dist),
            'dist_dvv': self.dist_dvv,
            'dist_doo': self.dist_doo,
        }
        none_keys = {k: True for k, v in self.params.items() if v is None}
        if none_keys:
            d['params_none'] = none_keys
        if self.kind == 'pno':
            d['pno_coeff'] = _pack_pairs(self.pno_coeff)
            d['pno_energy'] = _pack_pairs(self.pno_energy)
        else:
            d['osv_coeff'] = {str(j): c for j, c in enumerate(self.osv_coeff)}
            d['osv_energy'] = {str(j): e for j, e in enumerate(self.osv_energy)}
        lib.chkfile.dump(chkfile, key, {k: v for k, v in d.items() if v is not None})

    @classmethod
    def load(cls, chkfile, key='pair_data'):
        '''Read what :meth:`save` wrote.'''
        d = lib.chkfile.load(chkfile, key)
        if d is None:
            raise KeyError('%s has no %s' % (chkfile, key))
        kind = d['kind']
        kind = kind.decode() if isinstance(kind, bytes) else str(kind)
        self = cls(kind, int(d['nlo_per_cell']), int(d['nlo']))
        for name in ('kmesh', 'cell_index', 'cell_sub', 'lo_coeff', 'foo', 'vir_coeff',
                     'vir_energy', 'mask_strong', 'mask_weak', 'mask_dist'):
            setattr(self, name, d[name])
        self.params = {k: (v.decode() if isinstance(v, bytes)
                           else v.item() if isinstance(v, np.generic) else v)
                       for k, v in d['params'].items()}
        for k in d.get('params_none', ()):
            self.params[k] = None
        self.t2 = _unpack_pairs(d['t2'])
        self.weak_t2 = _unpack_pairs(d['weak_t2'])
        self.weak_coeff = _unpack_pairs(d['weak_coeff'])
        self.weak_energy = _unpack_pairs(d['weak_energy'])
        for name in ('e_semican', 'e_weak', 'e_dist'):
            setattr(self, name, _unpack_energy(d.get(name)))
        self.dist_dvv = d.get('dist_dvv')
        self.dist_doo = d.get('dist_doo')
        if kind == 'pno':
            self.pno_coeff = _unpack_pairs(d['pno_coeff'])
            self.pno_energy = _unpack_pairs(d['pno_energy'])
        else:
            order = sorted(d['osv_coeff'], key=int)
            self.osv_coeff = [d['osv_coeff'][j] for j in order]
            self.osv_energy = [d['osv_energy'][j] for j in order]
        return self


PARAM_KEYS = ('thresh_pno', 'thresh_pno_ene', 'thresh_osv', 'thresh_weakpair',
              'thresh_psv_lindep', 'thresh_distpair', 'thresh_foo',
              'thresh_coupling', 'dipole_mode', 'pbc_osv_mode', 'kappa',
              'compress_diagpair', 'promote_screened_pairs', *PAO_KEYS)


def new_pair_data(mp, kind):
    '''PairData holding the orbitals, mapping and settings of ``mp``.'''
    data = PairData(kind, mp.nlo_per_cell, mp.nlo)
    kmesh = np.asarray(mp.kmesh, dtype=int)
    data.kmesh = kmesh
    data.cell_index = lib.cartesian_prod([np.arange(n) for n in kmesh])
    data.cell_sub = np.asarray(mp._cell_sub, dtype=int)
    data.lo_coeff = mp.lo_coeff
    data.foo = mp.foo
    data.vir_coeff = mp.split_mo_coeff()[2]
    data.vir_energy = mp.split_mo_energy()[2]
    data.params = {k: getattr(mp, k) for k in PARAM_KEYS if hasattr(mp, k)}
    return data


def add_dist_density(mp, data):
    '''Move the density that the screening of ``mp`` accumulated into ``data``.'''
    density = mp._dist_density
    mp._dist_density = None
    if density is not None and density.npair:
        data.dist_dvv = density.virtual_density(data.vir_coeff.shape[1])
        data.dist_doo = density.occ


def finish_pair_data(mp):
    '''Attach the strong-pair amplitudes after ``mp.kernel()`` and write the chkfile.'''
    data = mp.pair_data
    if data is None:
        return
    data.t2 = mp.t2
    if mp.chkfile:
        data.save(mp.chkfile)
