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

"""kdOSVMP2 and KPNOMP2 with projected atomic orbital (PAO) virtual domains (experimental).

pbc_osv_mode is 'pao' (atom-centered domains) or 'refcell' (the default).
pbc_pao_domain_mode is 'full', 'bp' (Boughton-Pulay) or 'principal'.
pbc_pao_bp_thresh is the completeness threshold of the Boughton-Pulay domains.
"""
import os
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2, make_lo_kpipek

geom = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'geometries')
cell = gto.Cell()
cell.atom = os.path.join(geom, 'LiH.xyz')
cell.a = np.loadtxt(os.path.join(geom, 'LiH.alat'))
cell.basis = 'pobtzvp'
cell.build()

kmesh = [2, 2, 2]
kpts = cell.make_kpts(kmesh, time_reversal_symmetry=True)
kmf = scf.KRHF(cell, kpts).density_fit(auxbasis='weigend').run()
lo_coeff, kfrozen = make_lo_kpipek(cell, kmf, kpts, kmesh, frozen_per_kpt=1)

mp = kdOSVMP2(kmf, lo_coeff, frozen=kfrozen, kmesh=kmesh)
mp.thresh_osv = 1e-5
mp.pbc_osv_mode = 'pao'
mp.pbc_pao_domain_mode = 'bp'
mp.pbc_pao_bp_thresh = 0.999
mp.kernel()
print(f'kdOSVMP2 (PAO) E_corr = {mp.e_corr:.8f} Ha')

mp = KPNOMP2(kmf, lo_coeff, frozen=kfrozen, kmesh=kmesh)
mp.thresh_pno = 1e-8
mp.thresh_distpair = 1e-8
mp.pbc_pao_pair_screening = True
mp.pbc_osv_mode = 'pao'
mp.pbc_pao_domain_mode = 'bp'
mp.kernel()
print(f'KPNOMP2 (PAO) E_corr = {mp.e_corr:.8f} Ha')
