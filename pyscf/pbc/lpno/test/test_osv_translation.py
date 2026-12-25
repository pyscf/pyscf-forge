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

"""OSVs translated from the reference cell equal OSVs built for each orbital.

KPNOMP2 builds OSVs only for the cell-0 orbitals and translates them with
the virtual-space overlap S_T. Every translated OSV space must match the
space a direct build gives for that orbital.
"""
import unittest
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import KPNOMP2, make_lo_kpipek
from pyscf.pbc.lpno.osv import OSV


class OSVTranslation(unittest.TestCase):
    def test_translated_osv_spaces_match_direct_build(self):
        cell = gto.M(atom='Li 0 0 0; H 2.042 2.042 2.042',
                     a='0 2.042 2.042; 2.042 0 2.042; 2.042 2.042 0',
                     basis='sto-3g', verbose=0)
        kmesh = [1, 1, 3]
        kpts = cell.make_kpts(kmesh, time_reversal_symmetry=True)
        kmf = scf.KRHF(cell, kpts).density_fit().run()
        lo_coeff, _ = make_lo_kpipek(cell, kmf, kpts, kmesh, frozen_per_kpt=0)
        m = KPNOMP2(kmf, lo_coeff, kmesh=kmesh)
        eris = m.ao2mo()
        moe_lo = np.diag(m.foo)
        vir_energy = m.split_mo_energy()[2]

        param = {'thresh': 1e-4}
        direct = OSV(param, eris, moe_lo, vir_energy)
        translated = OSV({**param, **m._get_refcell_osv_param()}, eris, moe_lo, vir_energy)
        eris.close()

        self.assertGreater(m.nlo, m.nlo_per_cell)
        self.assertTrue(all(u.shape[1] < len(vir_energy) for u in direct.u),
                        'every OSV space must be a proper subspace of the virtuals')
        for j in range(m.nlo):
            with self.subTest(orbital=j):
                u_d, u_t = direct.u[j], translated.u[j]
                self.assertEqual(u_d.shape, u_t.shape)
                np.testing.assert_allclose(u_t @ u_t.T, u_d @ u_d.T, atol=1e-6)
                np.testing.assert_allclose(np.sort(translated.e[j]),
                                           np.sort(direct.e[j]), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
