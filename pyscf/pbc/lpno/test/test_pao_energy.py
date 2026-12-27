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

"""Energy tests for ``pbc_osv_mode='pao'`` against the default canonical mode.

With no truncation (thresh_osv=1e-9, thresh_distpair=0,
pbc_pao_pair_screening=False, pbc_pao_domain_mode='full'), the PAO-basis OSVs
span the full virtual space, and the correlation energy must match the
canonical-virtual result to floating-point rounding. The test uses the
He/gth-dzvp [1,1,2] fixture and the translation-symmetric Wannier LOs from
test_kmp2_regression. KPNOMP2 keeps its default thresh_pno, so both modes
apply the same PNO truncation.
"""
import unittest
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import kdOSVMP2, KPNOMP2
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


class PAOEnergyEquivalenceTest(unittest.TestCase):
    """kdOSVMP2 and KPNOMP2 with full PAO domains match the default canonical mode."""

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
        cls.lo_coeff = make_translation_symmetric_lo(
            cell, cls.kmf, cls.kpts, cls.kmesh)

    def _make_full_domain_driver(self, pbc_osv_mode, cls=kdOSVMP2):
        """Return a ``cls`` instance configured for the full-domain limit."""
        m = cls(self.kmf, self.lo_coeff, kmesh=self.kmesh)
        m.thresh_osv = 1e-9
        m.thresh_distpair = 0
        m.pbc_osv_mode = pbc_osv_mode
        if pbc_osv_mode == 'pao':
            m.pbc_pao_domain_mode = 'full'
            m.pbc_pao_pair_screening = False
        return m

    def test_pao_full_domain_matches_default_full_domain(self):
        """Full-domain PAO e_corr agrees with the canonical e_corr."""
        m_default = self._make_full_domain_driver('canonical')
        m_default.kernel()
        e_default = m_default.e_corr

        m_pao = self._make_full_domain_driver('pao')
        m_pao.kernel()
        e_pao = m_pao.e_corr

        delta = abs(e_pao - e_default)
        self.assertAlmostEqual(
            e_pao, e_default, delta=1e-7,
            msg=(
                f"PAO full-domain e_corr ({e_pao:.10f}) differs from "
                f"default canonical e_corr ({e_default:.10f}) by {delta:.3e} Ha "
                f"(tolerance 1e-7 Ha)"
            ),
        )

    def test_kpno_pao_full_domain_matches_default_full_domain(self):
        """Full-domain PAO KPNOMP2 e_corr agrees with the canonical e_corr."""
        m_default = self._make_full_domain_driver('canonical', KPNOMP2)
        m_default.kernel()
        e_default = m_default.e_corr

        m_pao = self._make_full_domain_driver('pao', KPNOMP2)
        m_pao.kernel()
        e_pao = m_pao.e_corr

        delta = abs(e_pao - e_default)
        self.assertAlmostEqual(
            e_pao, e_default, delta=1e-7,
            msg=(
                f"PAO full-domain KPNOMP2 e_corr ({e_pao:.10f}) differs from "
                f"default canonical e_corr ({e_default:.10f}) by {delta:.3e} Ha "
                f"(tolerance 1e-7 Ha)"
            ),
        )

    def test_refcell_alias_matches_canonical(self):
        """Legacy pbc_osv_mode='refcell' matches default 'canonical'."""
        for cls in (kdOSVMP2, KPNOMP2):
            with self.subTest(cls=cls.__name__):
                m_default = cls(self.kmf, self.lo_coeff, kmesh=self.kmesh)
                self.assertEqual(m_default.pbc_osv_mode, 'canonical')
                m_default.kernel()

                m_alias = cls(self.kmf, self.lo_coeff, kmesh=self.kmesh)
                m_alias.pbc_osv_mode = 'refcell'
                m_alias.kernel()

                self.assertAlmostEqual(m_alias.e_corr, m_default.e_corr, delta=1e-12)
                self.assertAlmostEqual(m_alias.e_corr_os, m_default.e_corr_os, delta=1e-12)
                self.assertAlmostEqual(m_alias.e_corr_ss, m_default.e_corr_ss, delta=1e-12)

    def test_unknown_osv_mode_raises(self):
        for cls in (kdOSVMP2, KPNOMP2):
            with self.subTest(cls=cls.__name__):
                m = self._make_full_domain_driver('PAO', cls)
                with self.assertRaisesRegex(
                    ValueError, r"pbc_osv_mode 'PAO'; choose 'canonical' or 'pao'"
                ):
                    m.kernel()


if __name__ == '__main__':
    unittest.main()
