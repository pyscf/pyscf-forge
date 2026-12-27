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

"""Real E2E checks for periodic SCDM-k localization (make_lo_kscdm)."""
import unittest
import numpy as np

from pyscf.pbc import gto, scf, mp as pbcmp
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2, make_lo_kscdm


class PeriodicSCDMKTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = gto.Cell(
            atom='Li 0 0 0; H 0.7 0.9 1.4',
            a=np.diag([3.4, 3.8, 4.2]),
            basis='gth-dzv',
            pseudo={'Li': 'gth-pade-q3', 'H': 'gth-pade'},
            verbose=0,
        ).build()
        cls.kmesh = [1, 1, 3]
        cls.kpts_bz = cls.cell.make_kpts(cls.kmesh)
        cls.kmf_bz = scf.KRHF(cls.cell, cls.kpts_bz).density_fit().run()
        cls.kpts_trs = cls.cell.make_kpts(cls.kmesh, time_reversal_symmetry=True)
        cls.kmf_trs = scf.KRHF(cls.cell, cls.kpts_trs).density_fit().run()

    def test_gauge_invariance_under_random_per_k_unitaries(self):
        lo_ref, kfrozen = make_lo_kscdm(
            self.cell, self.kmf_bz, self.kpts_bz, self.kmesh, frozen_per_kpt=0)
        self.assertEqual(kfrozen, 0)
        self.assertEqual(lo_ref.dtype, np.float64)

        rng = np.random.default_rng(12345)
        kmf_rot = self.kmf_bz.copy()
        mo_rot = []
        for coeff, occ in zip(self.kmf_bz.mo_coeff, self.kmf_bz.mo_occ):
            nocc = int(np.count_nonzero(occ > 1.0))
            z = rng.standard_normal((nocc, nocc)) + 1j * rng.standard_normal((nocc, nocc))
            q, _ = np.linalg.qr(z)
            rotated = coeff.copy()
            rotated[:, :nocc] = coeff[:, :nocc] @ q
            mo_rot.append(rotated)
        kmf_rot.mo_coeff = mo_rot

        lo_rot, _ = make_lo_kscdm(
            self.cell, kmf_rot, self.kpts_bz, self.kmesh, frozen_per_kpt=0)
        np.testing.assert_allclose(lo_rot, lo_ref, rtol=0, atol=1e-11)

        mp = KPNOMP2(self.kmf_bz, lo_ref, kmesh=self.kmesh)
        ovlp = lo_ref.T @ mp.s1e @ lo_ref
        np.testing.assert_allclose(ovlp, np.eye(lo_ref.shape[1]), rtol=0, atol=1e-10)
        kdOSVMP2(self.kmf_bz, lo_ref, kmesh=self.kmesh)

    def test_trs_full_domain_matches_kmp2_with_and_without_frozen_core(self):
        cases = ((None, 0), (1, 1))
        for frozen_arg, expected_frozen_per_kpt in cases:
            with self.subTest(frozen_per_kpt=frozen_arg):
                lo, kfrozen = make_lo_kscdm(
                    self.cell, self.kmf_trs, self.kpts_trs, self.kmesh,
                    frozen_per_kpt=frozen_arg)
                self.assertEqual(kfrozen, expected_frozen_per_kpt * len(self.kpts_bz))

                e_kmp2 = pbcmp.KMP2(
                    self.kmf_bz, frozen=expected_frozen_per_kpt).run().e_corr

                kpno = KPNOMP2(self.kmf_trs, lo, frozen=kfrozen, kmesh=self.kmesh)
                kpno.thresh_osv = 1e-12
                kpno.thresh_pno = 1e-12
                kpno.thresh_psv_lindep = 1e-12
                kpno.thresh_weakpair = 0
                kpno.thresh_foo = 0
                kpno.thresh_distpair = 0
                kpno.kernel()
                self.assertAlmostEqual(kpno.e_corr, e_kmp2, delta=1e-6)

                kdosv = kdOSVMP2(self.kmf_trs, lo, frozen=kfrozen, kmesh=self.kmesh)
                kdosv.thresh_osv = 1e-9
                kdosv.thresh_distpair = 0
                kdosv.kernel()
                self.assertAlmostEqual(kdosv.e_corr, e_kmp2, delta=1e-6)

    def test_shifted_mesh_and_bad_kmesh_rejected(self):
        kpts_shift = self.cell.make_kpts(self.kmesh, scaled_center=[0.5, 0.5, 0.5])
        kmf_shift = scf.KRHF(self.cell, kpts_shift).density_fit().run()
        with self.assertRaises(NotImplementedError):
            make_lo_kscdm(self.cell, kmf_shift, kpts_shift, self.kmesh, frozen_per_kpt=0)

        with self.assertRaises(ValueError):
            make_lo_kscdm(self.cell, self.kmf_bz, self.kpts_bz, [1, 1, 2], frozen_per_kpt=0)


if __name__ == '__main__':
    unittest.main()
