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

"""The pair data export: the flag, the stored tiers, and the HDF5 round trip."""
import os
import tempfile
import unittest
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2
from pyscf.pbc.lpno.pair_data import PairData
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


class PairDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kmesh = [1, 1, 3]
        cell = gto.Cell(atom='He 0 0 0', a=np.eye(3) * 3.0, basis='gth-dzvp',
                        pseudo='gth-pade', verbose=0).build()
        kpts = cell.make_kpts(cls.kmesh)
        cls.kmf = scf.KRHF(cell, kpts).density_fit().run()
        cls.lo = make_translation_symmetric_lo(cell, cls.kmf, kpts, cls.kmesh)

    def _driver(self, cls, mode, keep=True):
        m = cls(self.kmf, self.lo, kmesh=self.kmesh)
        if cls is KPNOMP2:
            m.thresh_weakpair = 1e-4
        m.pbc_osv_mode = mode
        m.keep_pair_data = keep
        return m

    def test_default_run_keeps_no_pair_bases(self):
        for cls in (KPNOMP2, kdOSVMP2):
            with self.subTest(cls.__name__):
                m = self._driver(cls, 'refcell', keep=False)
                self.assertFalse(cls.keep_pair_data)
                m.run()
                self.assertIsNone(m.pair_data)
                self.assertIsNone(getattr(m, 'pno_coeff', None))
                self.assertIsNone(getattr(m, 'osv_coeff', None))

    def test_exports_need_the_flag(self):
        for cls in (KPNOMP2, kdOSVMP2):
            m = self._driver(cls, 'refcell', keep=False).run()
            for name in ('to_canonical_t2', 'make_rdm1', 'make_fno'):
                with self.subTest(cls.__name__, name=name), \
                        self.assertRaisesRegex(RuntimeError, 'keep_pair_data = True'):
                    getattr(m, name)()

    def test_exports_need_a_kernel_run(self):
        m = self._driver(KPNOMP2, 'refcell')
        with self.assertRaisesRegex(RuntimeError, 'Run kernel'):
            m.make_rdm1()

    def test_tiers_partition_the_pairs(self):
        for cls, mode in ((KPNOMP2, 'refcell'), (KPNOMP2, 'pao'),
                          (kdOSVMP2, 'refcell'), (kdOSVMP2, 'pao')):
            with self.subTest(cls.__name__, mode=mode):
                m = self._driver(cls, mode).run()
                d = m.pair_data
                total = (d.mask_strong.astype(int) + d.mask_weak + d.mask_dist)
                np.testing.assert_array_equal(total, 1)
                self.assertEqual(set(d.t2), set(m.t2))
                self.assertIs(d.t2, m.t2)
                if cls is KPNOMP2:
                    self.assertEqual(set(d.weak_t2),
                                     set(zip(*np.where(d.mask_weak))))
                    self.assertGreater(len(d.weak_t2), 0)
                    self.assertEqual(set(d.pno_coeff), set(m.t2))
                    for key, t in m.t2.items():
                        self.assertEqual(d.pno_coeff[key].shape[1], t.shape[0])
                        self.assertEqual(d.pno_energy[key].shape, (t.shape[0],))
                else:
                    self.assertEqual(len(d.osv_coeff), m.nlo)
                    self.assertEqual(len(d.weak_t2), 0)
                self.assertEqual(d.lo_coeff.shape, self.lo.shape)
                self.assertEqual(d.foo.shape, (m.nlo, m.nlo))
                self.assertEqual(d.cell_index.shape, (3, 3))

    def test_semicanonical_energies_add_up(self):
        m = self._driver(KPNOMP2, 'refcell').run()
        d = m.pair_data
        np.testing.assert_allclose(
            d.e_semican * d.mask_weak, d.e_weak, rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            d.e_semican.e_corr_os * d.mask_weak, d.e_weak.e_corr_os, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(d.e_semican[d.mask_dist], 0)

    def test_save_load_rebuilds_the_density(self):
        cases = ((KPNOMP2, 'refcell'), (KPNOMP2, 'pao'),
                 (kdOSVMP2, 'refcell'), (kdOSVMP2, 'pao'))
        for cls, mode in cases:
            with self.subTest(cls.__name__, mode=mode):
                m = self._driver(cls, mode).run()
                with tempfile.TemporaryDirectory() as tmp:
                    path = os.path.join(tmp, 'pair.chk')
                    m.pair_data.save(path)
                    data = PairData.load(path)
                fresh = self._driver(cls, mode, keep=False)
                fresh.pair_data = data
                for d, d_ref in zip(fresh.make_rdm1(), m.make_rdm1()):
                    np.testing.assert_allclose(d, d_ref, rtol=0, atol=1e-12)
                np.testing.assert_allclose(
                    fresh.to_canonical_t2(), m.to_canonical_t2(), rtol=0, atol=1e-12)
                self.assertEqual(data.params, m.pair_data.params)
                self.assertEqual(data.kind, m.pair_data.kind)
                np.testing.assert_array_equal(data.mask_weak, m.pair_data.mask_weak)

    def test_kernel_writes_the_chkfile(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = self._driver(KPNOMP2, 'refcell')
            m.chkfile = os.path.join(tmp, 'mp.chk')
            m.run()
            data = PairData.load(m.chkfile)
            self.assertEqual(set(data.t2), set(m.t2))
            self.assertEqual(set(data.weak_t2), set(m.pair_data.weak_t2))
            np.testing.assert_allclose(data.lo_coeff, self.lo, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
