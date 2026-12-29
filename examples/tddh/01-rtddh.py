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

"""Restricted TDA for double-hybrid functionals: xDH and bDH examples.

First run a ground-state xDH or bDH calculation, then run the TDA calculation
on the same reference.
"""

from pyscf import gto
from pyscf.dh import DFDH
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

### xDH: XYG3
mydh = DFDH(mol, xc='XYG3').run()

### From DH: the ground-state DH total energy is available as mydh.e_tot,
### so excited-state total energies can be formed as mydh.e_tot + mytd.e
### for adiabatic excitation calculations.
mytd = tddh.RTDADH(mydh)
mytd.nstates = 5
mytd.singlet = True  # set False for triplet states
mytd.kernel()

mytd.analyze()

### bDH: B2PLYP
mydh = DFDH(mol, xc='B2PLYP').run()

### From DH: mydh.e_tot + mytd.e gives excited-state total energies.
mytd = tddh.RTDADH(mydh)
mytd.nstates = 5
mytd.singlet = True  # set False for triplet states
mytd.kernel()

mytd.analyze()

### wB2GP-PLYP
mydh = DFDH(mol, xc='wB2GP-PLYP').run()

mytd = tddh.RTDADH(mydh)
mytd.nstates = 5
mytd.singlet = True
mytd.kernel()

mytd.analyze()
