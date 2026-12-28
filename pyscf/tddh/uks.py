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

"""Unrestricted TDA for double-hybrid functionals.

References
----------
(1) Grimme, S.; Neese, F. Double-Hybrid Density Functional Theory for
    Excited Electronic States of Molecules. J. Chem. Phys. 2007, 127 (15),
    154116. https://doi.org/10.1063/1.2772854
(2) Yang, Q.; Xu, X. UTDA-xDH: Accurate Doublet-Doublet Excitation Energies
    via XYG3-Type Doubly Hybrid Density Functionals within the Unrestricted
    Tamm-Dancoff Approximation. J. Phys. Chem. Lett. 2026.
    https://doi.org/10.1021/acs.jpclett.5c04097
(3) Yang, Q.; Lai, X.; Xu, X. Accurate and Robust Prediction of Vertical
    Excitation Energies with XYG3-Type Doubly Hybrid Density Functionals.
    2026. https://doi.org/10.26434/chemrxiv-2026-cx0jm
"""

import numpy as np

from pyscf import lib
from pyscf.tdscf import uhf as td_uhf

from pyscf.tddh.base import TDADHBase, TDADHFromTDABase
from pyscf.tddh.common import get_nscf_mf
from pyscf.tddh.ucispd import UCISpD


def _u_nscf_tda(mf, mytd, max_memory=None):
    maska, maskb = mytd.get_frozen_mask()
    mo_coeff_a = mf.mo_coeff[0][:, maska]
    mo_coeff_b = mf.mo_coeff[1][:, maskb]
    mo_occ_a = np.asarray(mf.mo_occ[0])[maska]
    mo_occ_b = np.asarray(mf.mo_occ[1])[maskb]
    occidx_a = np.where(mo_occ_a > 0)[0]
    viridx_a = np.where(mo_occ_a == 0)[0]
    occidx_b = np.where(mo_occ_b > 0)[0]
    viridx_b = np.where(mo_occ_b == 0)[0]
    orbo_a = mo_coeff_a[:, occidx_a]
    orbv_a = mo_coeff_a[:, viridx_a]
    orbo_b = mo_coeff_b[:, occidx_b]
    orbv_b = mo_coeff_b[:, viridx_b]

    Xs_a = np.asarray([xy[0][0] for xy in mytd.xy])
    Xs_b = np.asarray([xy[0][1] for xy in mytd.xy])
    if Xs_a.size == 0 and Xs_b.size == 0:
        return np.zeros(0)

    dm0 = mf.make_rdm1(mf.mo_coeff, mf.mo_occ)
    fock_ao = mf.get_fock(dm=dm0)
    fock_mo_a = mo_coeff_a.T @ fock_ao[0] @ mo_coeff_a
    fock_mo_b = mo_coeff_b.T @ fock_ao[1] @ mo_coeff_b
    foo_a = fock_mo_a[np.ix_(occidx_a, occidx_a)]
    fvv_a = fock_mo_a[np.ix_(viridx_a, viridx_a)]
    foo_b = fock_mo_b[np.ix_(occidx_b, occidx_b)]
    fvv_b = fock_mo_b[np.ix_(viridx_b, viridx_b)]

    if max_memory is None:
        max_memory = getattr(mf, 'max_memory', 2000)
    dmX_a = lib.einsum("sov,pv,qo->spq", Xs_a, orbv_a, orbo_a)
    dmX_b = lib.einsum("sov,pv,qo->spq", Xs_b, orbv_b, orbo_b)
    vresp = mf.gen_response(hermi=0, max_memory=max_memory)
    v1ao = vresp(np.asarray((dmX_a, dmX_b)))
    v1a = lib.einsum("spq,qo,pv->sov", v1ao[0], orbo_a, orbv_a)
    v1b = lib.einsum("spq,qo,pv->sov", v1ao[1], orbo_b, orbv_b)

    AX_a = (v1a + lib.einsum("sov,vw->sow", Xs_a, fvv_a)
            - lib.einsum("sov,ow->swv", Xs_a, foo_a))
    AX_b = (v1b + lib.einsum("sov,vw->sow", Xs_b, fvv_b)
            - lib.einsum("sov,ow->swv", Xs_b, foo_b))
    return (np.einsum("sia,sia->s", Xs_a, AX_a)
            + np.einsum("sia,sia->s", Xs_b, AX_b))


def u_tda_xdh_hyb(mf, mytd, xc=None, xdh=None, max_memory=None):
    if xc is not None:
        mf = get_nscf_mf(mf, xc)
    return _u_nscf_tda(mf, mytd, max_memory=max_memory)


class UnonSCFTDA(td_uhf.TDA):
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
        self.e = _u_nscf_tda(self._scf, self._tda,
                                 max_memory=self.max_memory)
        self._finalize()
        return self.e


class UTDADH_from_TDA(TDADHFromTDABase, td_uhf.TDA):
    _tda_cls = td_uhf.TDA
    _cispd_cls = UCISpD

    def _nscf_tda(self, mf_nscf, mytd):
        return _u_nscf_tda(mf_nscf, mytd,
                               max_memory=self.max_memory)


UTDAxDH_from_TDA = UTDADH_from_TDA


class UTDADH(TDADHBase, td_uhf.TDA):
    _tda_cls = td_uhf.TDA
    _cispd_cls = UCISpD

    def _nscf_tda(self, mf_nscf, mytd):
        return _u_nscf_tda(mf_nscf, mytd,
                               max_memory=self.max_memory)
