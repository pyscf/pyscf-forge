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
Model-kernel corrected DIIS (MK-DIIS) for RHF, RKS, UHF and UKS

    from pyscf import gto, dft, mkdiis
    mf = mkdiis.mkdiis(dft.RKS(mol, xc='b3lyp'))
    mf.kernel()

See pyscf.mkdiis.mkdiis for the method and its options.
'''

from pyscf.mkdiis.mkdiis import mkdiis, MKDIIS, MKCDIIS
from pyscf.mkdiis.model import AuxHartreeModel
