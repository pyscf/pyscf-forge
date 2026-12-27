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

"""PeriodicPairIndex algebra and multi-orbital crystal pair-energy parity.

Periodic pair storage uses the reference cell only (``i`` in the reference
cell, ``j`` over the full supercell).  Self-inverse 2D cells, conjugate cells
``R`` and ``-R``, and the two ordered orientations of an off-diagonal pair are
physically distinct and must match canonical ``KMP2`` in the full-domain limit.
"""
import unittest
import numpy as np

from pyscf.pbc import gto, scf, mp as pbcmp
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2
from pyscf.pbc.lpno.kpair_domain import PeriodicPairIndex
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


def _cell_sub_from_kmesh(kmesh):
    kmesh = np.asarray(kmesh, dtype=int)
    coords = np.array(
        [(a, b, c)
         for a in range(kmesh[0])
         for b in range(kmesh[1])
         for c in range(kmesh[2])],
        dtype=int,
    )
    coord_to_index = {tuple(coord): idx for idx, coord in enumerate(coords)}
    cell_sub = np.empty((len(coords), len(coords)), dtype=int)
    for a, coord_a in enumerate(coords):
        for b, coord_b in enumerate(coords):
            coord = tuple((coord_a - coord_b) % kmesh)
            cell_sub[a, b] = coord_to_index[coord]
    return cell_sub


def _build_asymmetric_lih_cell():
    return gto.Cell(
        atom='Li 0 0 0; H 0.7 0.9 1.4',
        a=np.diag([3.4, 3.8, 4.2]),
        basis='gth-dzv',
        pseudo={'Li': 'gth-pade-q3', 'H': 'gth-pade'},
        verbose=0,
    ).build()


class PeriodicPairIndexTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = _build_asymmetric_lih_cell()

    def _run_full_domain(self, kmesh):
        kpts = self.cell.make_kpts(kmesh)
        kmf = scf.KRHF(self.cell, kpts).density_fit().run()
        e_kmp2 = pbcmp.KMP2(kmf).run().e_corr
        lo_coeff = make_translation_symmetric_lo(self.cell, kmf, kpts, kmesh)

        kdosv = kdOSVMP2(kmf, lo_coeff, kmesh=kmesh)
        kdosv.thresh_osv = 1e-9
        kdosv.thresh_distpair = 0
        kdosv.kernel()

        kpno = KPNOMP2(kmf, lo_coeff, kmesh=kmesh)
        kpno.thresh_osv = 1e-9
        kpno.thresh_pno = 1e-9
        kpno.thresh_distpair = 0
        kpno.kernel()

        return e_kmp2, kdosv, kpno

    def test_periodic_pair_index_uses_cell_sub_for_inverse_cells(self):
        index = PeriodicPairIndex(nlo_per_cell=1, nlo=4,
                                  cell_sub=_cell_sub_from_kmesh([2, 2, 1]))
        self.assertEqual([index.inverse_cell(cell) for cell in range(4)],
                         [0, 1, 2, 3])

        index = PeriodicPairIndex(nlo_per_cell=1, nlo=3,
                                  cell_sub=_cell_sub_from_kmesh([3, 1, 1]))
        self.assertEqual([index.inverse_cell(cell) for cell in range(3)],
                         [0, 2, 1])

    def test_self_inverse_2d_cells_match_kmp2(self):
        e_kmp2, kdosv, kpno = self._run_full_domain([2, 2, 1])
        self.assertEqual(kdosv.nlo_per_cell, 2)
        self.assertAlmostEqual(kdosv.e_corr, e_kmp2, delta=1e-6)
        self.assertAlmostEqual(kpno.e_corr, e_kmp2, delta=1e-6)

        ep_os = kdosv._e_pair_os['Strong pair']
        cell_energies = [ep_os[(0, 2 * cell_id)] for cell_id in (1, 2, 3)]
        self.assertGreater(abs(cell_energies[0] - cell_energies[1]), 1e-7)
        self.assertGreater(abs(cell_energies[0] - cell_energies[2]), 1e-7)

    def test_conjugate_cells_and_ordered_orientations_match_kmp2(self):
        e_kmp2, kdosv, kpno = self._run_full_domain([3, 1, 1])
        self.assertEqual(kdosv.nlo_per_cell, 2)
        self.assertAlmostEqual(kdosv.e_corr, e_kmp2, delta=1e-6)
        self.assertAlmostEqual(kpno.e_corr, e_kmp2, delta=1e-6)

        ep_os = kdosv._e_pair_os['Strong pair']
        self.assertGreater(abs(ep_os[(0, 3)] - ep_os[(0, 5)]), 1e-7)
        self.assertGreater(abs(ep_os[(0, 3)] - ep_os[(1, 2)]), 1e-7)
        self.assertAlmostEqual(ep_os[(0, 3)], ep_os[(1, 4)], delta=1e-12)
        self.assertAlmostEqual(ep_os[(0, 5)], ep_os[(1, 2)], delta=1e-12)


if __name__ == '__main__':
    unittest.main()
