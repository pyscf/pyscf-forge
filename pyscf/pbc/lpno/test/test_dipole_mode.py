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

"""dipole_mode accepts 'ewald' and 'molecular' and rejects anything else."""
import unittest
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


class DipoleMode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cell = gto.M(atom='He 0 0 0', a=np.eye(3) * 3.0, basis='gth-dzvp',
                     pseudo='gth-pade', verbose=0)
        cls.kmesh = [1, 1, 2]
        kpts = cell.make_kpts(cls.kmesh)
        cls.kmf = scf.KRHF(cell, kpts).density_fit().run()
        cls.lo_coeff = make_translation_symmetric_lo(cell, cls.kmf, kpts, cls.kmesh)

    def _run(self, method, dipole_mode):
        m = method(self.kmf, self.lo_coeff, kmesh=self.kmesh)
        m.dipole_mode = dipole_mode
        return m.kernel()[0]

    def test_known_modes_run(self):
        for method in (KPNOMP2, kdOSVMP2):
            for mode in ('ewald', 'molecular'):
                with self.subTest(method=method.__name__, mode=mode):
                    self.assertTrue(np.isfinite(self._run(method, mode)))

    def test_unknown_mode_raises(self):
        for method in (KPNOMP2, kdOSVMP2):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(ValueError, "dipole_mode 'Ewald'"):
                    self._run(method, 'Ewald')


if __name__ == '__main__':
    unittest.main()
