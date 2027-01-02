#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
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
#

"""Periodic kappa-regularized double hybrids and custom functionals.

kappa-MP2 damps small orbital-energy denominators (Lee and Head-Gordon,
JCTC 2018, 14, 5203), so PT2 stays finite as the gap closes.
"""

import numpy as np
from pyscf.pbc import gto, mp, scf
from pyscf.pbc.dh import KRDH, DoubleHybridFunctional, KappaKMP2

cell = gto.M(
    atom='H 0 0 0; H 0.9 0 0',
    a=np.diag([2.0, 4.0, 4.0]),
    basis='gth-dzvp',
    pseudo='gth-pade',
)
kpts = cell.make_kpts([4, 1, 1])

for kappa in (None, 1.1, 1.45):
    dh = KRDH(cell, xc='B2PLYP', kpts=kpts, kappa=kappa).run()
    print(f'B2PLYP kappa = {kappa}: E_PT2 = {dh.e_pt2:.8f}  E_tot = {dh.e_tot:.8f}')

"""A functional object holds scaling factors and kappa together."""
xc = DoubleHybridFunctional(name='my-dh', xc_scf='0.6*HF + 0.4*PBE, 0.7*PBE',
                            c_os=0.5, c_ss=0.2, c_pt2=1.0, kappa=1.45)
dh = KRDH(cell, xc=xc, kpts=kpts).run()
print(f'{xc.name}: E_tot = {dh.e_tot:.8f}')

"""KappaKMP2 also runs on any closed-shell k-point reference, like pyscf.pbc.mp.KMP2."""
kmf = scf.KRHF(cell, kpts).density_fit().run()
print(f'KMP2       E_corr = {mp.KMP2(kmf).run().e_corr:.8f}')
for kappa in (1.45, 100.0):
    print(f'KappaKMP2  E_corr = {KappaKMP2(kmf, kappa).run().e_corr:.8f}  kappa = {kappa}')
