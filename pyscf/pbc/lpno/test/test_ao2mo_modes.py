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

"""auto, incore, outcore, and direct pbc_ao2mo_mode paths give identical e_corr."""
import unittest
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2
from pyscf.pbc.lpno.ao2mo import _DFDIRECTERIS_PAO_PBC, _DFINCOREERIS_PBC
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


def _run(kmf, lo_coeff, kmesh, mode):
    m = kdOSVMP2(kmf, lo_coeff, kmesh=kmesh)
    m.pbc_ao2mo_mode = mode
    m.thresh_osv = 1e-9
    m.kernel()
    return m.e_corr


class AO2MOModes(unittest.TestCase):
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
        cls.e_incore = _run(cls.kmf, cls.lo_coeff, cls.kmesh, 'incore')

    def test_incore_vs_outcore(self):
        e_outcore = _run(self.kmf, self.lo_coeff, self.kmesh, 'outcore')
        self.assertAlmostEqual(e_outcore, self.e_incore, delta=1e-8)

    def test_pao_modes_and_canonical_parity(self):
        for cls in (KPNOMP2, kdOSVMP2):
            m_ref = cls(self.kmf, self.lo_coeff, kmesh=self.kmesh)
            m_ref.pbc_osv_mode = 'canonical'
            m_ref.pbc_ao2mo_mode = 'incore'
            m_ref.thresh_osv = 1e-6
            m_ref.thresh_distpair = 0
            e_ref = m_ref.kernel()[0]

            energies = {}
            for mode in ('auto', 'incore', 'direct', 'outcore'):
                m = cls(self.kmf, self.lo_coeff, kmesh=self.kmesh)
                m.pbc_osv_mode = 'pao'
                m.pbc_ao2mo_mode = mode
                m.thresh_osv = 1e-6
                m.thresh_distpair = 0
                eris = m.ao2mo()
                if mode in ('auto', 'incore', 'direct'):
                    self.assertIsInstance(eris, _DFDIRECTERIS_PAO_PBC)
                else:
                    self.assertIsInstance(eris, _DFINCOREERIS_PBC)
                try:
                    energies[mode] = m.kernel(eris=eris)[0]
                    if mode == 'incore':
                        self.assertIsNotNone(eris._pao_k_cache)
                    elif mode == 'direct':
                        self.assertIsNone(eris._pao_k_cache)
                finally:
                    eris.close()

            with self.subTest(cls=cls.__name__):
                for mode in ('auto', 'incore', 'direct', 'outcore'):
                    self.assertAlmostEqual(energies[mode], energies['direct'], delta=1e-10)
                    self.assertAlmostEqual(energies[mode], e_ref, delta=1e-7)

    def test_direct_mode_rejects_canonical_and_frozen_virtuals(self):
        for mode in ('canonical', 'refcell'):
            m_ref = KPNOMP2(self.kmf, self.lo_coeff, kmesh=self.kmesh)
            m_ref.pbc_osv_mode = mode
            m_ref.pbc_ao2mo_mode = 'direct'
            with self.subTest(pbc_osv_mode=mode), self.assertRaises(NotImplementedError):
                m_ref.ao2mo()

        nmo_sc = self.kmf.cell.nao_nr() * len(self.kpts)
        m_fv = KPNOMP2(self.kmf, self.lo_coeff, frozen=[nmo_sc - 1], kmesh=self.kmesh)
        m_fv.pbc_osv_mode = 'pao'
        m_fv.pbc_ao2mo_mode = 'direct'
        with self.assertRaises(NotImplementedError):
            m_fv.ao2mo()


if __name__ == '__main__':
    unittest.main()
