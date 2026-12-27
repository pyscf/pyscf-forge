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

"""LiH with frozen Li 1s from TRS k-points through make_lo_kpipek and KPNOMP2.

Freezing Li 1s leaves one valence band. On [1,1,2] every k-point is
time-reversal invariant, and the real Pipek-Mezey localizer has no rotation
parameters. On [1,1,3] time-reversal symmetry keeps 2 of the 3 k-points, and
KPNOMP2 expands the mean field back to all 3. With full domains both cases
must reproduce KMP2 with the same frozen core.
"""
import unittest
from pyscf.pbc import gto, scf, mp as pbcmp
from pyscf.pbc.lpno import KPNOMP2, make_lo_kpipek


class LiHTRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = gto.Cell()
        cls.cell.atom = 'Li 0 0 0; H 2.042 2.042 2.042'
        cls.cell.a = '0 2.042 2.042; 2.042 0 2.042; 2.042 2.042 0'
        cls.cell.basis = 'sto-3g'
        cls.cell.verbose = 0
        cls.cell.build()

    def _check(self, kmesh):
        cell = self.cell
        kpts = cell.make_kpts(kmesh, time_reversal_symmetry=True)
        kmf = scf.KRHF(cell, kpts).density_fit().run()
        lo_coeff, kfrozen = make_lo_kpipek(cell, kmf, kpts, kmesh, frozen_per_kpt=1)
        self.assertEqual(kfrozen, kpts.nkpts)

        m = KPNOMP2(kmf, lo_coeff, frozen=kfrozen, kmesh=kmesh)
        m.thresh_osv = 1e-9
        m.thresh_pno = 1e-9
        m.thresh_distpair = 0
        m.kernel()

        kmf_bz = scf.KRHF(cell, cell.make_kpts(kmesh)).density_fit().run()
        e_kmp2 = pbcmp.KMP2(kmf_bz, frozen=1).run().e_corr
        self.assertAlmostEqual(m.e_corr, e_kmp2, delta=1e-6)

    def test_single_band_trim_mesh(self):
        self._check([1, 1, 2])

    def test_ibz_expansion(self):
        self._check([1, 1, 3])


if __name__ == '__main__':
    unittest.main()
