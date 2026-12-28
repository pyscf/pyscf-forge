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

"""Base classes for TDA double-hybrid methods."""

import numpy as np

from pyscf.dh.xccode import parse_xc_dh
from pyscf.tddh.common import ensure_dh_ready, get_nscf_mf


class TDADHBase:
    """Shared TDA double-hybrid logic for restricted and unrestricted classes."""

    _tda_cls = None
    _cispd_cls = None

    def _nscf_tda(self, mf_nscf, mytd):
        raise NotImplementedError

    def _set_cispdfactor(self, CTss, CUss, CTos, CUos, lambd):
        if lambd is None:
            lambd = 1
        self.cispdfactor = [CTss, CUss, CTos, CUos, lambd]

    def _init_xc_from_dh(self, mydh, CTss, CUss, CTos, CUos, lambd):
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
        self._set_cispdfactor(CTss, CUss, CTos, CUos, lambd)

    def _init_xc_from_xc(self, mytd, xc, xc_hyb,
                         CTss, CUss, CTos, CUos, lambd):
        if xc is None:
            raise ValueError(
                "xc is required for TDA double-hybrid from TDA; "
                "use xc='MP2' for HF CIS(D)."
            )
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
        self._set_cispdfactor(CTss, CUss, CTos, CUos, lambd)

    def _parse_factors(self, CTss, CUss, CTos, CUos, lambd):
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
        return CTss, CUss, CTos, CUos, lambd

    def _run_cispd(self, mytd, CTss, CUss, CTos, CUos, lambd, dfobj=None):
        return self._cispd_cls(
            mytd, CTss=CTss, CUss=CUss, CTos=CTos, CUos=CUos,
            lambd=lambd, dfobj=dfobj, auxbasis_ri=self.auxbasis_ri,
            max_memory=self.max_memory).run()

    def __init__(self, mydh, CTss=None, CUss=None, CTos=None, CUos=None,
                 lambd=1, auxbasis_ri=None):
        mf = mydh.mf_s
        super().__init__(mf)
        self._dh = mydh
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
        self._init_xc_from_dh(mydh, CTss, CUss, CTos, CUos, lambd)

    def kernel(self, x0=None, nstates=None,
               CTss=None, CUss=None, CTos=None, CUos=None, lambd=None):
        mydh = ensure_dh_ready(self._dh)
        self._scf = mf = mydh.mf_s
        self.mol = mydh.mol
        self.max_memory = mf.max_memory
        self.chkfile = mf.chkfile
        if nstates is None:
            nstates = self.nstates
        else:
            self.nstates = nstates
        CTss, CUss, CTos, CUos, lambd = self._parse_factors(
            CTss, CUss, CTos, CUos, lambd)

        mytd = self._tda_cls(mf)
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

        dfobj = getattr(mydh, 'df_ri', None)
        if self.auxbasis_ri is not None:
            dfobj = None
        if self.xc_n is None and self.xc_hyb == self.xc:
            self.e_nscftda = np.array(mytd.e, copy=True)
        else:
            mf_nscf = get_nscf_mf(mf, self.xc_hyb)
            self.e_nscftda = self._nscf_tda(mf_nscf, mytd)
        self._cispd = self._run_cispd(
            mytd, CTss, CUss, CTos, CUos, lambd, dfobj=dfobj)
        self.e_Delta_pD = self._cispd.e_Delta_pD
        self.e = self.e_nscftda + self.e_Delta_pD
        self._finalize()
        return self.e


class TDADHFromTDABase(TDADHBase):
    """Shared logic for TDA double-hybrid classes starting from a TDA object."""

    def __init__(self, mytd, xc, xc_hyb=None,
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
        self._init_xc_from_xc(
            mytd, xc, xc_hyb, CTss, CUss, CTos, CUos, lambd)

    def kernel(self, CTss=None, CUss=None, CTos=None, CUos=None, lambd=None):
        CTss, CUss, CTos, CUos, lambd = self._parse_factors(
            CTss, CUss, CTos, CUos, lambd)
        mytd = self._tda
        mf = mytd._scf
        if self.xc_n is None and self.xc_hyb == self.xc:
            self.e_nscftda = np.array(mytd.e, copy=True)
        else:
            mf_nscf = get_nscf_mf(mf, self.xc_hyb)
            self.e_nscftda = self._nscf_tda(mf_nscf, mytd)
        self._cispd = self._run_cispd(
            mytd, CTss, CUss, CTos, CUos, lambd)
        self.e_Delta_pD = self._cispd.e_Delta_pD
        self.e = self.e_nscftda + self.e_Delta_pD
        self._finalize()
        return self.e
