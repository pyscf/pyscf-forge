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

"""Unrestricted TDA for double-hybrid functionals with an open-shell reference."""

from pyscf import gto
from pyscf.dh import DFDH
from pyscf import tddh

### Build an open-shell molecule (CH3 doublet)
mol = gto.Mole()
mol.build(
    atom='''
C   0.00000000   0.00000000   0.00000000
H   1.07900000   0.00000000   0.00000000
H  -0.53950000   0.93430000   0.00000000
H  -0.53950000  -0.93430000   0.00000000
''',
    basis='cc-pvdz',
    spin=1,
)

### Ground-state xDH calculation
mydh = DFDH(mol, xc='XYG3').run()

### TDA calculation
mytd = tddh.UTDADH(mydh)
mytd.nstates = 10
mytd.kernel()

### Print results
mytd.analyze()
