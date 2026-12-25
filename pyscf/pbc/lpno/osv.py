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

"""Orbital-specific virtuals (OSVs) over the supercell canonical virtual orbitals."""

import numpy as np

from pyscf import lib
from pyscf.lib import logger

from pyscf.pbc.lno.tools import zdotCNtoR
from pyscf.pbc.lpno import tools
from pyscf.pbc.lpno.kappa import kappa_amp_factor
from pyscf.pbc.lpno.kpair_domain import BlockToeplitzOSVTable, collapse_pair_mask_to_ref
from pyscf.pbc.lpno.kpts2supcell import get_cell_permutation


def get_osv(eo, ev, dfobj, Tocc=None, Pocc=None, kappa=None):
    '''Pseudocanonical OSVs of the occupied orbitals ``0 .. len(eo) - 1``.

    Returns (eosv, uosv) where eosv[i] are OSV energies and uosv[i] are
    vir-to-OSV transformation matrices.
    '''
    nvir = ev.shape[0]
    eosv = []
    uosv = []
    for i, eo_i in enumerate(eo):
        ivLR, ivLI = dfobj.get_occ_blk(i, i + 1)
        ivLR, ivLI = ivLR[0], ivLI[0]
        vii = np.empty((nvir, nvir))
        zdotCNtoR(ivLR, ivLI, ivLR.T, ivLI.T, cR=vii)
        e1, u1 = get_osv1(eo_i, ev, vii, Tocc, Pocc, kappa=kappa)
        eosv.append(e1)
        uosv.append(u1)
    return eosv, uosv


def translate_osv(eosv_ref, uosv_ref, vir_coeff, s_ao, kmesh):
    '''OSVs of every supercell orbital from the reference-cell OSVs.

    The OSVs of cell T are ``S_T^T u``, where ``S_T`` is the overlap between
    the virtual orbitals and the virtual orbitals translated by T.
    '''
    ncell = int(np.prod(kmesh))
    nao_per_cell = vir_coeff.shape[0] // ncell
    s_vir = lib.dot(s_ao, vir_coeff)
    eosv = list(eosv_ref)
    uosv = list(uosv_ref)
    for T in range(1, ncell):
        perm = get_cell_permutation(kmesh, T, nao_per_cell)
        S_T = lib.dot(vir_coeff.T, s_vir[perm])
        eosv.extend(eosv_ref)
        uosv.extend(lib.dot(S_T.T, u) for u in uosv_ref)
    return eosv, uosv


def get_osv1(eo, ev, vii, Tocc=None, Pocc=None, kappa=None):
    evv = ev[:, None] + ev
    if kappa is None:
        tii = vii.conj() / (eo*2 - evv)
    else:
        tii = -vii.conj() * kappa_amp_factor(evv - eo*2, kappa)
    n, v = np.linalg.eigh(tii)
    vact = tools.select_natorb(n, v, thresh=Tocc, pct_occ=Pocc)
    return tools.pseudocano(ev, vact)


class OSV:
    '''Orbital-specific virtual (OSV) data container.

    ``osv_param`` holds the truncation settings ``thresh``, ``pct_occ`` and
    ``kappa``. If it also holds ``nlo_per_cell``, OSVs are built for the
    reference-cell orbitals only and translated to the other cells, which
    needs ``vir_coeff``, ``s_ao`` and ``kmesh``. ``get_ovlp`` and ``get_fock``
    need ``pair_index``.

    Attributes: nocc, nvir, nosv (list), u (RaggedTensor1D of vir-to-OSV
    transforms), e (RaggedTensor1D of OSV energies), S/F (overlap/Fock
    between OSV pairs).
    '''
    def __init__(self, osv_param, eris, occ_energy, vir_energy, verbose=None):
        log = logger.new_logger(eris, verbose)

        self.vir_energy = vir_energy
        self._pair_index = osv_param.get('pair_index')
        self._vir_coeff = osv_param.get('vir_coeff')

        e, u = self._build(eris, occ_energy, vir_energy, osv_param, log)

        self.nocc = len(u)
        self.nvir = u[0].shape[0]
        self.nosv = [x.shape[1] for x in u]
        self.u = tools.RaggedTensor1D().init_from_data(u)
        self.e = tools.RaggedTensor1D().init_from_data(e)

        self.S = None
        self.F = None

    def _build(self, eris, occ_energy, vir_energy, osv_param, log):
        param = {
            'Tocc': osv_param.get('thresh'),
            'Pocc': osv_param.get('pct_occ'),
            'kappa': osv_param.get('kappa'),
        }
        log.info('Generating OSV with parameters: %s', param)
        nlo_per_cell = osv_param.get('nlo_per_cell')
        if nlo_per_cell is None:
            return get_osv(occ_energy, vir_energy, eris, **param)
        e_ref, u_ref = get_osv(occ_energy[:nlo_per_cell], vir_energy, eris, **param)
        return translate_osv(e_ref, u_ref, osv_param['vir_coeff'],
                             osv_param['s_ao'], osv_param['kmesh'])

    def _build_ref_table(self, pair_mask, diagonal_block, weight):
        ref_mask = collapse_pair_mask_to_ref(self._pair_index, pair_mask)
        table = BlockToeplitzOSVTable(self._pair_index, self.nosv)
        for i in range(self._pair_index.nlo_per_cell):
            table.set_ref_block(i, i, diagonal_block(i))
            uiT = self.u[i].T.conj()
            if weight is not None:
                uiT = uiT * weight
            for j in np.where(ref_mask[i])[0]:
                j = int(j)
                if j == i or table.has_ref_block(i, j):
                    continue
                table.set_ref_block(i, j, lib.dot(uiT, self.u[j]))
        return table

    def project_ao_rows(self, i, rows):
        '''Contract ``rows`` over supercell AOs with the OSVs of orbital ``i``.'''
        return lib.dot(lib.dot(rows, self._vir_coeff), self.u[i])

    def get_ovlp(self, pair_mask=None, force_update=False):
        if self.S is None or force_update:
            self.S = self._build_ref_table(
                pair_mask, lambda i: np.eye(self.nosv[i]), None)
        return self.S

    def get_fock(self, pair_mask=None, force_update=False):
        if self.F is None or force_update:
            self.F = self._build_ref_table(
                pair_mask, lambda i: np.diag(self.e[i]), self.vir_energy)
        return self.F
