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

"""KPNOMP2 on k-points reduced by space-group symmetry.

The driver expands the mean field to the full BZ. The localized-orbital
builders support time-reversal symmetry only and must refuse other symmetry.
"""
import unittest
import numpy as np
from pyscf.pbc import gto, scf

from pyscf.pbc.lpno import KPNOMP2, make_lo_kpipek, make_lo_kscdm
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


class SpaceGroupKpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = gto.Cell(
            atom='He 0 0 0; He 1.5 1.5 1.5', a=np.eye(3) * 3.0, basis='gth-dzvp',
            pseudo='gth-pade', verbose=0, space_group_symmetry=True,
            symmorphic=False).build()
        cls.kmesh = [1, 2, 2]
        cls.kpts_trs = cls.cell.make_kpts(cls.kmesh, time_reversal_symmetry=True)
        cls.kmf_trs = scf.KRHF(cls.cell, cls.kpts_trs).density_fit().run()
        cls.kpts_sg = cls.cell.make_kpts(
            cls.kmesh, space_group_symmetry=True, time_reversal_symmetry=True)
        cls.kmf_sg = scf.KRHF(cls.cell, cls.kpts_sg).density_fit().run()

    def test_kpno_space_group_matches_time_reversal(self):
        self.assertEqual(self.kpts_sg.nkpts_ibz, 3)
        lo = make_translation_symmetric_lo(
            self.cell, self.kmf_trs, self.kpts_trs, self.kmesh)
        e = []
        for kmf in (self.kmf_trs, self.kmf_sg):
            m = KPNOMP2(kmf, lo, kmesh=self.kmesh)
            m.thresh_pno = 1e-9
            m.thresh_distpair = 0
            e.append(m.kernel()[0])
        self.assertAlmostEqual(e[0], e[1], delta=1e-8)

    def test_lo_builders_reject_space_group(self):
        with self.assertRaises(NotImplementedError):
            make_translation_symmetric_lo(
                self.cell, self.kmf_sg, self.kpts_sg, self.kmesh)
        with self.assertRaises(NotImplementedError):
            make_lo_kpipek(self.cell, self.kmf_sg, self.kpts_sg, self.kmesh)
        with self.assertRaises(NotImplementedError):
            make_lo_kscdm(self.cell, self.kmf_sg, self.kpts_sg, self.kmesh)


if __name__ == '__main__':
    unittest.main()
