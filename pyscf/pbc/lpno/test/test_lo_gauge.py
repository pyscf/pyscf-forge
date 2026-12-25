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

"""Periodic classes refuse localized orbitals that are not translation-symmetric.

Supercell Pipek-Mezey orbitals of LiH [1,1,3] would put KPNOMP2 12 mHa above
KMP2 with no other error.
"""
import unittest
from pyscf import lo
from pyscf.pbc import gto, scf
from pyscf.pbc.lno.tools import k2s_scf
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2, make_lo_kpipek


class LOGauge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cell = gto.M(atom='Li 0 0 0; H 2.042 2.042 2.042',
                     a='0 2.042 2.042; 2.042 0 2.042; 2.042 2.042 0',
                     basis='sto-3g', verbose=0)
        cls.kmesh = [1, 1, 3]
        kpts = cell.make_kpts(cls.kmesh, time_reversal_symmetry=True)
        cls.kmf = scf.KRHF(cell, kpts).density_fit().run()
        cls.lo_kpipek, _ = make_lo_kpipek(cell, cls.kmf, kpts, cls.kmesh, frozen_per_kpt=0)

        kmf_bz = scf.KRHF(cell, cell.make_kpts(cls.kmesh)).density_fit().run()
        smf = k2s_scf(kmf_bz, kmesh=cls.kmesh)
        cls.lo_supercell_pm = lo.PM(smf.cell, smf.mo_coeff[:, smf.mo_occ > 0]).kernel()

        npc = cls.lo_kpipek.shape[1] // 3
        cls.lo_swapped = cls.lo_kpipek.copy()
        cls.lo_swapped[:, [npc, npc + 1]] = cls.lo_swapped[:, [npc + 1, npc]]

    def test_accepts_kpipek(self):
        for method in (KPNOMP2, kdOSVMP2):
            method(self.kmf, self.lo_kpipek, kmesh=self.kmesh)

    def test_rejects_broken_gauge(self):
        cases = {'supercell PM': self.lo_supercell_pm,
                 'orbitals swapped in cell 1': self.lo_swapped,
                 'one orbital short': self.lo_kpipek[:, :-1]}
        for method in (KPNOMP2, kdOSVMP2):
            for name, lo_coeff in cases.items():
                with self.subTest(method=method.__name__, case=name):
                    with self.assertRaises(ValueError) as ctx:
                        method(self.kmf, lo_coeff, kmesh=self.kmesh)
                    self.assertIn('lo_coeff', str(ctx.exception))

    def test_message_names_the_fix(self):
        with self.assertRaisesRegex(ValueError, r'make_lo_kpipek\(cell, kmf, kpts, kmesh\)'):
            KPNOMP2(self.kmf, self.lo_supercell_pm, kmesh=self.kmesh)


if __name__ == '__main__':
    unittest.main()
