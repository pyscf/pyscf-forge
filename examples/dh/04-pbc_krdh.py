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

"""Periodic double-hybrid DFT with k-points: LiH on a 2x2x2 k-mesh."""

from pyscf.pbc import gto
from pyscf.pbc.dh import KRDH

half_a = 4.0834 / 2
cell = gto.M(
    atom=f'Li 0 0 0; H {half_a} {half_a} {half_a}',
    a=[[0, half_a, half_a], [half_a, 0, half_a], [half_a, half_a, 0]],
    basis='gth-szv',
    pseudo='gth-pade',
)
kpts = cell.make_kpts([2, 2, 2])

for xc in ('B2PLYP', 'XYG3', 'DSD-PBEP86'):
    dh = KRDH(cell, xc=xc, kpts=kpts).run()
    print(f'{xc:12s} E_tot = {dh.e_tot:.8f}  E_DFA = {dh.e_dfa:.8f}  E_PT2 = {dh.e_pt2:.8f}'
          f'  gap = {dh.min_gap:.4f}')

"""A pair of code strings gives the SCF and the energy functional. This one is XYG3."""
xc = ('B3LYPg', '0.8033*HF - 0.0140*LDA + 0.2107*B88, 0.6789*LYP + 0.3211*MP2')
dh = KRDH(cell, xc=xc, kpts=kpts).run()
print(f'XYG3 from code strings: {dh.e_tot:.8f}')

"""Time-reversal symmetry reduces the k-points of the SCF. PT2 runs on the full mesh."""
kpts_trs = cell.make_kpts([2, 2, 2], time_reversal_symmetry=True)
dh = KRDH(cell, xc='B2PLYP', kpts=kpts_trs).run()
print(f'B2PLYP with time-reversal symmetry: {dh.e_tot:.8f}')

"""A scanner keeps the fractional k-points and gives the energy of each new cell."""
scan = KRDH(cell, xc='B2PLYP', kpts=kpts_trs).as_scanner()
for scale in (0.98, 1.0, 1.02):
    scaled = cell.set_geom_(cell.atom_coords() * scale, unit='Bohr',
                            a=cell.lattice_vectors() * scale, inplace=False)
    print(f'a = {2 * half_a * scale:.4f} A  E = {scan(scaled):.8f}')
