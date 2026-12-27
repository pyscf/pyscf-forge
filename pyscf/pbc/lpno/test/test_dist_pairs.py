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

"""Dipole-model amplitudes of the distant pairs and their unrelaxed density.

He on a [1,1,5] mesh with ``thresh_distpair = 7e-6`` has two distant pairs
per reference LO. The amplitudes of a distant pair are the stationary point
of a Hylleraas functional whose value is the pair energy of the estimator. The
density is the derivative of that functional with respect to the Fock matrix,
so ``Tr(F D)`` over the distant pairs equals minus their energy.
"""
import unittest
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2
from pyscf.pbc.lpno.kpair_domain import DistantPairDensity
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo
from pyscf.pbc.lpno.test.test_canonical import pair_energy, tr_fock_density

PRECISION = 1e-12


class DistantPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kmesh = [1, 1, 5]
        cell = gto.Cell(atom='He 0 0 0', a=np.eye(3) * 3.0, basis='gth-dzvp',
                        pseudo='gth-pade', verbose=0).build()
        kpts = cell.make_kpts(cls.kmesh)
        cls.kmf = scf.KRHF(cell, kpts).density_fit().run()
        cls.lo = make_translation_symmetric_lo(cell, cls.kmf, kpts, cls.kmesh)

    def _driver(self, cls, mode, dipole_mode):
        m = cls(self.kmf, self.lo, kmesh=self.kmesh)
        m.keep_pair_data = True
        m.thresh_distpair = 7e-6
        m.pbc_osv_mode = mode
        m.dipole_mode = dipole_mode
        if mode == 'pao':
            m.pbc_pao_pair_screening = True
        if cls is KPNOMP2:
            m.thresh_weakpair = 1e-4
        return m

    def _cases(self):
        for dipole_mode in ('ewald', 'molecular'):
            yield KPNOMP2, 'canonical', dipole_mode
            yield KPNOMP2, 'pao', dipole_mode
            yield kdOSVMP2, 'canonical', dipole_mode
            yield kdOSVMP2, 'pao', dipole_mode

    def _screen(self, m):
        '''Run the screening alone and return the DistantPairDensity it fills.'''
        eris = m.ao2mo()
        osv = m.make_osv(eris)
        m.screen_pairs(osv)
        return m._dist_density

    def test_amplitude_energy_reproduces_the_dipole_energy(self):
        for cls, mode, dipole_mode in self._cases():
            with self.subTest(cls.__name__, mode=mode, dipole=dipole_mode):
                m = self._driver(cls, mode, dipole_mode)
                density = self._screen(m)
                self.assertGreater(density.npair, 0)
                m.run()
                np.testing.assert_allclose(
                    density.energy * m.pair_data.mask_dist, m.pair_data.e_dist,
                    rtol=1e-10, atol=1e-15)
                self.assertTrue(np.all(density.energy[~m.pair_data.mask_dist] == 0))

    def test_density_is_the_fock_derivative_of_the_functional(self):
        nocc = self.lo.shape[1] // len(self.kmf.kpts)
        for cls, mode, dipole_mode in self._cases():
            with self.subTest(cls.__name__, mode=mode, dipole=dipole_mode):
                m = self._driver(cls, mode, dipole_mode).run()
                data = m.pair_data
                self.assertIsNotNone(data.dist_dvv)
                weak, data.weak_t2 = data.weak_t2, {}
                dm = m.make_rdm1(t2={})
                data.weak_t2 = weak
                tr = tr_fock_density(self.kmf.mo_energy, dm, nocc)
                self.assertAlmostEqual(tr, -pair_energy(m, 'Dist pair'), delta=PRECISION)

    def test_all_tiers_follow_the_local_functional(self):
        nocc = self.lo.shape[1] // len(self.kmf.kpts)
        for mode in ('canonical', 'pao'):
            for dipole_mode in ('ewald', 'molecular'):
                with self.subTest(mode=mode, dipole=dipole_mode):
                    m = self._driver(KPNOMP2, mode, dipole_mode)
                    m.thresh_foo = 0
                    m.promote_screened_pairs = False
                    m.run()
                    if dipole_mode == 'ewald':
                        self.assertGreater(len(m.pair_data.weak_t2), 0)
                    tr = tr_fock_density(self.kmf.mo_energy, m.make_rdm1(), nocc)
                    e_amplitudes = sum(pair_energy(m, t)
                                       for t in ('Strong pair', 'Weak pair', 'Dist pair'))
                    self.assertAlmostEqual(tr, -e_amplitudes, delta=PRECISION)

    def test_kdosv_screened_pao_matches_canonical(self):
        for dipole_mode in ('ewald', 'molecular'):
            m_ref = self._driver(kdOSVMP2, 'canonical', dipole_mode).run()
            m_pao = self._driver(kdOSVMP2, 'pao', dipole_mode).run()
            with self.subTest(dipole=dipole_mode):
                self.assertTrue(m_pao.pair_data.mask_dist.any())
                self.assertAlmostEqual(m_pao.e_corr, m_ref.e_corr, delta=1e-10)
                self.assertAlmostEqual(m_pao.e_corr_os, m_ref.e_corr_os, delta=1e-10)
                self.assertAlmostEqual(m_pao.e_corr_ss, m_ref.e_corr_ss, delta=1e-10)

    def test_no_distant_pairs_no_prescreening_density(self):
        m = self._driver(KPNOMP2, 'canonical', 'ewald')
        m.thresh_distpair = 1e-9
        m.run()
        self.assertIsNone(m.pair_data.dist_dvv)
        self.assertIsNone(m.pair_data.dist_doo)

    def test_amplitudes_are_a_minimum_of_the_functional(self):
        rng = np.random.default_rng(7)
        v = rng.standard_normal((4, 3))
        denom = -rng.uniform(1, 2, (4, 3))
        t = v / denom

        def energy(t):
            density = DistantPairDensity(lambda j: np.eye(4 if j == 0 else 3), 1, 2)
            density(0, 1, t, v, denom)
            return density.energy[0, 1]

        self.assertAlmostEqual(energy(t), 4 * np.sum(t * v), delta=PRECISION)
        for _ in range(5):
            self.assertGreater(energy(t + 1e-3 * rng.standard_normal(t.shape)), energy(t))


if __name__ == '__main__':
    unittest.main()
