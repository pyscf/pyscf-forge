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
from pyscf.dh.xccode import parse_xc_dh
from pyscf.tdscf import rhf as td_rhf

from pyscf.tddh.cispd import RCISpD
from pyscf.tddh.common import ensure_dh_ready, get_target_mf


def _r_tda_xdh_hyb_target(mf, mytd, max_memory=None):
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
        mf = get_target_mf(mf, xc)
    return _r_tda_xdh_hyb_target(mf, mytd, max_memory=max_memory)


class RnonSCFTDA(td_rhf.TDA):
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
        self.e = _r_tda_xdh_hyb_target(self._scf, self._tda,
                                       max_memory=self.max_memory)
        self._finalize()
        return self.e


class RTDAxDH_from_TDA(td_rhf.TDA):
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
        self.e_nscftda = _r_tda_xdh_hyb_target(
            target, self._tda, max_memory=self.max_memory)
        self._cis_d = RCISpD(
            self._tda, CTss=CTss, CUss=CUss, CTos=CTos, CUos=CUos,
            lambd=lambd, auxbasis_ri=self.auxbasis_ri,
            max_memory=self.max_memory).run()
        self.e_Delta_pD = self._cis_d.e_Delta_pD
        self.e = self.e_nscftda + self.e_Delta_pD
        self._finalize()
        return self.e


class RTDADH(td_rhf.TDA):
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

        mytd = td_rhf.TDA(mf)
        mytd.nstates = nstates
        mytd.singlet = self.singlet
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
        self.e_nscftda = _r_tda_xdh_hyb_target(
            target, mytd, max_memory=self.max_memory)
        dfobj = getattr(mydh, 'df_ri', None)
        if self.auxbasis_ri is not None:
            dfobj = None
        self._cis_d = RCISpD(
            mytd, CTss=CTss, CUss=CUss, CTos=CTos, CUos=CUos,
            lambd=lambd, dfobj=dfobj, auxbasis_ri=self.auxbasis_ri,
            max_memory=self.max_memory).run()
        self.e_Delta_pD = self._cis_d.e_Delta_pD
        self.e = self.e_nscftda + self.e_Delta_pD
        self._finalize()
        return self.e
