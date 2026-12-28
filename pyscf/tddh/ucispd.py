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

from pyscf.tddh.cispd import CISpD, _u_scs_cispd


class UCISpD(CISpD):
    """Unrestricted SCS-CIS(D) correction for a CIS/TDA calculation."""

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
        self.e_tda = self._tda.e
        self.xy = self._tda.xy
        self.converged = self._tda.converged
        res = _u_scs_cispd(
            self._tda, CTss, CUss, CTos, CUos, lambd,
            dfobj=self.dfobj, auxbasis_ri=self.auxbasis_ri,
            max_memory=self.max_memory)
        return self._store_res(res)
