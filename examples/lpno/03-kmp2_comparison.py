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

"""KPNO-MP2 against canonical KMP2 for LiH on a 2x2x2 k-mesh."""
import os
import numpy as np
from pyscf.pbc import gto, scf, mp as pbcmp
from pyscf.pbc.lpno import KPNOMP2, make_lo_kpipek

geom = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'geometries')
cell = gto.Cell()
cell.atom = os.path.join(geom, 'LiH.xyz')
cell.a = np.loadtxt(os.path.join(geom, 'LiH.alat'))
cell.basis = 'pobtzvp'
cell.verbose = 0
cell.build()

kmesh = [2, 2, 2]
kpts = cell.make_kpts(kmesh, time_reversal_symmetry=True)
kmf = scf.KRHF(cell, kpts).density_fit(auxbasis='weigend').run()
lo_coeff, kfrozen = make_lo_kpipek(cell, kmf, kpts, kmesh, frozen_per_kpt=1)

mp = KPNOMP2(kmf, lo_coeff, frozen=kfrozen, kmesh=kmesh)
mp.thresh_pno = 1e-8
mp.thresh_distpair = 1e-8
mp.kernel()

kmp2 = pbcmp.KMP2(kmf, frozen=kfrozen // kpts.nkpts).run()
print(f'KPNOMP2 E_corr = {mp.e_corr:.8f} Ha')
print(f'KMP2    E_corr = {kmp2.e_corr:.8f} Ha')
print(f'KPNOMP2 recovers {mp.e_corr / kmp2.e_corr * 100:.3f}% of the KMP2 correlation energy')
