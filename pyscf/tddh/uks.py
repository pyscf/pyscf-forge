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
from pyscf.dh.xccode import parse_xc_dh
from pyscf.tdscf import uhf as td_uhf

from pyscf.tddh.ucispd import UCISpD
from pyscf.tddh.common import ensure_dh_ready, get_target_mf


def _u_tda_xdh_hyb_target(mf, mytd, max_memory=None):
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
        mf = get_target_mf(mf, xc)
    return _u_tda_xdh_hyb_target(mf, mytd, max_memory=max_memory)


class UnonSCFTDA(td_uhf.TDA):
    def __init__(self, mytd, xc=None, xcdh=None, max_memory=None):
        mf = mytd._scf
        if xc is None:
            xc = mf.xc
        target = get_target_mf(mf, xc)
        super().__init__(target)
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
        self.e = _u_tda_xdh_hyb_target(self._scf, self._tda,
                                       max_memory=self.max_memory)
        self._finalize()
        return self.e


class UTDAxDH_from_TDA(td_uhf.TDA):
    def __init__(self, mytd, xc=None, xc_hyb=None,
                 CTss=None, CUss=None, CTos=None, CUos=None, lambd=1,
                 auxbasis_ri=None):
        self.__dict__.update(mytd.__dict__)
        self._tda = mytd
        self.e_tda = mytd.e
        self.e_nscftda = None
        self.e_Delta_pD = None
        self.e = None
        self.auxbasis_ri = auxbasis_ri

        mf = mytd._scf
        if not hasattr(self, 'max_memory'):
            self.max_memory = mf.max_memory
        if xc is not None:
            self.xc_dh = xc
            xc_low, xc_n, c_os, c_ss = parse_xc_dh(xc)[0]
            self.xc = xc_low
            self.xc_n = xc_n
            self.c_os = c_os
            self.c_ss = c_ss
            if xc_hyb is None:
                xc_hyb = xc_n if xc_n is not None else xc_low
            self.xc_hyb = xc_hyb
            if CTss is None:
                CTss = c_ss
            if CUss is None:
                CUss = c_ss
            if CTos is None:
                CTos = c_os
            if CUos is None:
                CUos = c_os
        else:
            self.xc_dh = None
            self.xc = mf.xc
            self.xc_n = None
            self.c_os = None
            self.c_ss = None
            self.xc_hyb = xc_hyb if xc_hyb is not None else mf.xc
            if CTss is None:
                CTss = 1.0
            if CUss is None:
                CUss = 1.0
            if CTos is None:
                CTos = 1.0
            if CUos is None:
                CUos = 1.0
        if lambd is None:
            lambd = 1
        self.cispdfactor = [CTss, CUss, CTos, CUos, lambd]

    def kernel(self, CTss=None, CUss=None, CTos=None, CUos=None, lambd=None):
        if CTss is None:
            CTss = self.cispdfactor[0]
        if CUss is None:
            CUss = self.cispdfactor[1]
        if CTos is None:
            CTos = self.cispdfactor[2]
        if CUos is None:
            CUos = self.cispdfactor[3]
        if lambd is None:
            lambd = self.cispdfactor[4]
        mf = self._tda._scf
        target = get_target_mf(mf, self.xc_hyb)
        self.e_nscftda = _u_tda_xdh_hyb_target(
            target, self._tda, max_memory=self.max_memory)
        self._cis_d = UCISpD(
            self._tda, CTss=CTss, CUss=CUss, CTos=CTos, CUos=CUos,
            lambd=lambd, auxbasis_ri=self.auxbasis_ri,
            max_memory=self.max_memory).run()
        self.e_Delta_pD = self._cis_d.e_Delta_pD
        self.e = self.e_nscftda + self.e_Delta_pD
        self._finalize()
        return self.e


class UTDADH(td_uhf.TDA):
    def __init__(self, mydh, CTss=None, CUss=None, CTos=None, CUos=None,
                 lambd=1, auxbasis_ri=None):
        mf = mydh.mf_s
        super().__init__(mf)
        self._mydh = mydh
        self._tda = None
        self.e_tda = None
        self.e_nscftda = None
        self.e_Delta_pD = None
        self.e = None
        self.xy = None
        self.converged = None
        self.max_memory = mf.max_memory
        self.chkfile = mf.chkfile
        self.auxbasis_ri = auxbasis_ri

        self.xc_dh = getattr(mydh, 'xc_dh', None)
        self.xc = mydh.xc
        self.xc_n = getattr(mydh, 'xc_n', None)
        self.c_os = getattr(mydh, 'c_os', None)
        self.c_ss = getattr(mydh, 'c_ss', None)
        self.xc_hyb = self.xc_n if self.xc_n is not None else self.xc

        if CTss is None:
            CTss = 0.0 if self.c_ss is None else self.c_ss
        if CUss is None:
            CUss = 0.0 if self.c_ss is None else self.c_ss
        if CTos is None:
            CTos = 0.0 if self.c_os is None else self.c_os
        if CUos is None:
            CUos = 0.0 if self.c_os is None else self.c_os
        if lambd is None:
            lambd = 1
        self.cispdfactor = [CTss, CUss, CTos, CUos, lambd]

    def kernel(self, x0=None, nstates=None,
               CTss=None, CUss=None, CTos=None, CUos=None, lambd=None):
        mydh = ensure_dh_ready(self._mydh)
        self._scf = mf = mydh.mf_s
        self.mol = mydh.mol
        self.max_memory = mf.max_memory
        self.chkfile = mf.chkfile
        if nstates is None:
            nstates = self.nstates
        else:
            self.nstates = nstates
        if CTss is None:
            CTss = self.cispdfactor[0]
        if CUss is None:
            CUss = self.cispdfactor[1]
        if CTos is None:
            CTos = self.cispdfactor[2]
        if CUos is None:
            CUos = self.cispdfactor[3]
        if lambd is None:
            lambd = self.cispdfactor[4]

        mytd = td_uhf.TDA(mf)
        mytd.nstates = nstates
        mytd.frozen = self.frozen
        mytd.wfnsym = self.wfnsym
        mytd.conv_tol = self.conv_tol
        mytd.max_cycle = self.max_cycle
        mytd.lindep = self.lindep
        mytd.level_shift = self.level_shift
        mytd.max_memory = self.max_memory
        mytd.verbose = self.verbose
        mytd.stdout = self.stdout
        mytd.kernel(x0=x0, nstates=nstates)
        self._tda = mytd
        self.converged = mytd.converged
        self.xy = mytd.xy
        self.e_tda = mytd.e

        target = get_target_mf(mf, self.xc_hyb)
        self.e_nscftda = _u_tda_xdh_hyb_target(
            target, mytd, max_memory=self.max_memory)
        dfobj = getattr(mydh, 'df_ri', None)
        if self.auxbasis_ri is not None:
            dfobj = None
        self._cis_d = UCISpD(
            mytd, CTss=CTss, CUss=CUss, CTos=CTos, CUos=CUos,
            lambd=lambd, dfobj=dfobj, auxbasis_ri=self.auxbasis_ri,
            max_memory=self.max_memory).run()
        self.e_Delta_pD = self._cis_d.e_Delta_pD
        self.e = self.e_nscftda + self.e_Delta_pD
        self._finalize()
        return self.e
