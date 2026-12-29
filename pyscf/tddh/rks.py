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
# Authors:
#          Qinjie Yang <qjyang21@m.fudan.edu.cn>
#          Shirong Wang <srwang20@fudan.edu.cn>
#

"""Restricted TDA for double-hybrid functionals.

References
----------
(1) Grimme, S.; Neese, F. Double-Hybrid Density Functional Theory for
    Excited Electronic States of Molecules. J. Chem. Phys. 2007, 127 (15),
    154116. https://doi.org/10.1063/1.2772854
(2) Yang, Q.; Lai, X.; Xu, X. Accurate and Robust Prediction of Vertical
    Excitation Energies with XYG3-Type Doubly Hybrid Density Functionals.
    2026. https://doi.org/10.26434/chemrxiv-2026-cx0jm
"""

import numpy as np

from pyscf import lib
from pyscf.tdscf import rhf as td_rhf

from pyscf.tddh.base import TDADHBase, TDADHFromTDABase
from pyscf.tddh.cispd import RCISpD
from pyscf.tddh.common import get_nscf_mf


def _r_nscf_tda(mf, mytd, max_memory=None):
    mask = mytd.get_frozen_mask()
    mo_coeff = mf.mo_coeff[:, mask]
    mo_occ = np.asarray(mf.mo_occ)[mask]
    occidx = np.where(mo_occ > 0)[0]
    viridx = np.where(mo_occ == 0)[0]
    orbo = mo_coeff[:, occidx]
    orbv = mo_coeff[:, viridx]

    Xs = np.asarray([xy[0] for xy in mytd.xy])
    if Xs.size == 0:
        return np.zeros(0)

    dm0 = mf.make_rdm1(mf.mo_coeff, mf.mo_occ)
    fock_ao = mf.get_fock(dm=dm0)
    fock_mo = mo_coeff.T @ fock_ao @ mo_coeff
    foo = fock_mo[np.ix_(occidx, occidx)]
    fvv = fock_mo[np.ix_(viridx, viridx)]

    if max_memory is None:
        max_memory = getattr(mf, 'max_memory', 2000)
    dmX = lib.einsum("sia,pi,qa->spq", Xs, orbo, orbv)
    vresp = mf.gen_response(singlet=mytd.singlet, hermi=0,
                            max_memory=max_memory)
    v1ao = vresp(dmX)
    res = lib.einsum("spq,pi,qa->sia", v1ao, orbo, orbv)
    AX = (lib.einsum("sib,ab->sia", Xs, fvv)
          - lib.einsum("sja,ij->sia", Xs, foo))
    res2 = AX + 2 * res
    return 2 * np.einsum("sia,sia->s", Xs, res2)


def r_tda_xdh_hyb(mf, mytd, xc=None, xdh=None, max_memory=None):
    if xc is not None:
        mf = get_nscf_mf(mf, xc)
    return _r_nscf_tda(mf, mytd, max_memory=max_memory)


class RnonSCFTDA(td_rhf.TDA):
    def __init__(self, mytd, xc=None, xcdh=None, max_memory=None):
        mf = mytd._scf
        if xc is None:
            xc = mf.xc
        mf_nscf = get_nscf_mf(mf, xc)
        super().__init__(mf_nscf)
        self._tda = mytd
        self._xc = xc
        self._xcdh = xcdh
        if max_memory is not None:
            self.max_memory = max_memory
        self.converged = mytd.converged
        self.e_tda = mytd.e
        self.e = None
        self.xy = mytd.xy

    def kernel(self):
        self.e = _r_nscf_tda(self._scf, self._tda,
                                 max_memory=self.max_memory)
        self._finalize()
        return self.e


class RTDADH_from_TDA(TDADHFromTDABase, td_rhf.TDA):
    _tda_cls = td_rhf.TDA
    _cispd_cls = RCISpD

    def _nscf_tda(self, mf_nscf, mytd):
        return _r_nscf_tda(mf_nscf, mytd,
                               max_memory=self.max_memory)


RTDAxDH_from_TDA = RTDADH_from_TDA


class RTDADH(TDADHBase, td_rhf.TDA):
    _tda_cls = td_rhf.TDA
    _cispd_cls = RCISpD

    def _nscf_tda(self, mf_nscf, mytd):
        return _r_nscf_tda(mf_nscf, mytd,
                               max_memory=self.max_memory)
