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

"""KPNOMP2 / kdOSVMP2 reproduce canonical KMP2 in the full-domain limit.

The periodic local drivers assume the supercell occupied LOs are
translation-symmetric, i.e. the LOs in cell ``R`` are exact lattice
translates of the reference-cell LOs.  A plain supercell ``PipekMezey``
run does *not* guarantee this (for highly symmetric cells it returns
delocalized symmetric/antisymmetric combinations), so we build genuine
translation-symmetric Wannier LOs from the k-point occupied orbitals.
In the full-domain limit any such occupied rotation reproduces canonical
MP2 exactly.
"""
import unittest
import numpy as np
from pyscf.pbc import gto, scf, mp as pbcmp
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


class KMP2Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cell = gto.Cell()
        cell.atom = 'He 0 0 0'
        cell.a = np.eye(3) * 3.0
        cell.basis = 'gth-dzvp'
        cell.pseudo = 'gth-pade'
        cell.verbose = 0
        cell.build()
        cls.kmesh = [1, 1, 2]
        cls.kpts = cell.make_kpts(cls.kmesh)
        cls.kmf = scf.KRHF(cell, cls.kpts).density_fit().run()
        cls.e_kmp2 = pbcmp.KMP2(cls.kmf).run().e_corr
        cls.lo_coeff = make_translation_symmetric_lo(
            cell, cls.kmf, cls.kpts, cls.kmesh)

    def test_kpno_full_domain(self):
        m = KPNOMP2(self.kmf, self.lo_coeff, kmesh=self.kmesh)
        m.thresh_osv = 1e-9
        m.thresh_pno = 1e-9
        m.thresh_distpair = 0
        m.kernel()
        self.assertAlmostEqual(
            np.sum(np.abs(m._e_pair.get('Dist pair', np.zeros(1)))), 0.0,
            delta=1e-12, msg='Dist-pair bucket is non-zero despite thresh_distpair=0')
        self.assertAlmostEqual(m.e_corr, self.e_kmp2, delta=1e-6)

    def test_kdosv_full_domain(self):
        m = kdOSVMP2(self.kmf, self.lo_coeff, kmesh=self.kmesh)
        m.thresh_osv = 1e-9
        m.thresh_distpair = 0
        m.kernel()
        dist_e_pair = m._e_pair.get('Dist pair', None)
        if dist_e_pair is not None:
            self.assertAlmostEqual(
                np.sum(np.abs(dist_e_pair)), 0.0,
                delta=1e-12, msg='Dist-pair bucket is non-zero despite thresh_distpair=0')
        self.assertAlmostEqual(m.e_corr, self.e_kmp2, delta=1e-6)

    def test_rerun_after_threshold_change(self):
        cases = ((KPNOMP2, 'thresh_pno', 1e-9, 1e-3),
                 (kdOSVMP2, 'thresh_osv', 1e-9, 1e-3),
                 (KPNOMP2, 'thresh_foo', 1.0, 1e-5),
                 (kdOSVMP2, 'thresh_foo', 1.0, 1e-5))
        for method, attr, first, second in cases:
            with self.subTest(method=method.__name__, attr=attr):
                m = method(self.kmf, self.lo_coeff, kmesh=self.kmesh)
                setattr(m, attr, first)
                e_first = m.kernel()[0]
                setattr(m, attr, second)
                m.kernel()
                fresh = method(self.kmf, self.lo_coeff, kmesh=self.kmesh)
                setattr(fresh, attr, second)
                fresh.kernel()
                self.assertGreater(abs(e_first - fresh.e_corr), 1e-8,
                                   'the two thresholds must give different energies')
                self.assertAlmostEqual(m.e_corr, fresh.e_corr, delta=1e-10)

    def test_shared_eris(self):
        for method in (KPNOMP2, kdOSVMP2):
            eris = method(self.kmf, self.lo_coeff, kmesh=self.kmesh).ao2mo()
            e = []
            for _ in range(2):
                m = method(self.kmf, self.lo_coeff, kmesh=self.kmesh)
                m.kernel(eris=eris)
                e.append(m.e_corr)
            eris.close()
            self.assertAlmostEqual(e[0], e[1], delta=1e-10)

    def test_construction_leaves_pyscf_mp2_keys_alone(self):
        from pyscf.mp.mp2 import MP2
        before = set(MP2._keys)
        for method in (KPNOMP2, kdOSVMP2):
            method(self.kmf, self.lo_coeff, kmesh=self.kmesh)
        self.assertEqual(MP2._keys, before)

    def test_e_hf_per_cell(self):
        for method in (KPNOMP2, kdOSVMP2):
            m = method(self.kmf, self.lo_coeff, kmesh=self.kmesh)
            m.kernel()
            self.assertAlmostEqual(m.e_hf, self.kmf.e_tot, delta=1e-10)
            self.assertAlmostEqual(m.get_e_hf(), m.e_hf, delta=1e-10)
            self.assertAlmostEqual(m.e_hf + m.e_corr, m.e_tot, delta=1e-10)

    def test_kernel_returns_e_corr_and_t2(self):
        for method in (KPNOMP2, kdOSVMP2):
            m = method(self.kmf, self.lo_coeff, kmesh=self.kmesh)
            e_corr, t2 = m.kernel()
            self.assertEqual(e_corr, m.e_corr)
            self.assertIs(t2, m.t2)

    def test_canonical_mp2_methods_raise(self):
        for method in (KPNOMP2, kdOSVMP2):
            m = method(self.kmf, self.lo_coeff, kmesh=self.kmesh)
            m.kernel()
            calls = {
                'make_rdm2': (),
                'energy': (m.t2, None),
                'update_amps': (m.t2, None),
                'init_amps': (),
                'nuc_grad_method': (),
                'density_fit': (),
                'as_scanner': (),
            }
            for name, args in calls.items():
                with self.subTest(method=method.__name__, name=name):
                    self.assertRaises(NotImplementedError, getattr(m, name), *args)


if __name__ == '__main__':
    unittest.main()
