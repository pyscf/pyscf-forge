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

"""Restricted TDA for double-hybrid functionals from a TDA-DFT calculation.

Start from a conventional hybrid TDA-DFT calculation (B3LYPG for XYG3) and
apply the double-hybrid correction without running a ground-state xDH
calculation. This is faster than starting from DH, but provides only
excitation energies, not excited-state total energies.
"""

from pyscf import gto, dft, tddft
from pyscf import tddh

### Build a molecule (acetaldehyde)
mol = gto.Mole()
mol.build(
    atom='''
C   -0.00124094            0.00000000            0.46104598
C   -0.93054640            0.00000000           -0.71424991
O    1.20624568            0.00000000            0.38083840
H   -0.49162964            0.00000000            1.44957198
H   -1.57671241            0.87868017           -0.66257994
H   -1.57671241           -0.87868017           -0.66257994
H   -0.37065389            0.00000000           -1.64609256
''',
    basis='cc-pvdz',
    symmetry=True,
)

### Conventional hybrid SCF and TDA-DFT calculation
# B3LYPG should be used for XYG3 and XYGJ_OS; PBE0 for xDH_PBE0.
mf = dft.RKS(mol).density_fit()
mf.xc = 'B3LYPG'
mf.kernel()

mytd = tddft.TDA(mf)
mytd.nstates = 10
mytd.singlet = True  # set False for triplet states
mytd.kernel()

mytd_dh = tddh.RTDAxDH_from_TDA(mytd, xc='XYG3')
mytd_dh.kernel()

### Print results
mytd_dh.analyze()
mytd_dh.analyze(verbose=4)
