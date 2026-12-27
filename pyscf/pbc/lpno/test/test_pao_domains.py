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

"""Real crystal E2E checks for PAO BP, principal, and DOI domains and AO2MO modes."""
from collections import Counter
import unittest
import numpy as np
from pyscf.pbc import gto, scf
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2, make_lo_kpipek
from pyscf.pbc.lpno.kpao import reference_atom_domains
from pyscf.pbc.lpno.kpts2supcell import get_k2s_phase
from pyscf.pbc.lpno.kref import kspace_to_ref_blocks


class PAODomainCrystalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a = 2.504
        cls.kmesh = [2, 2, 1]
        cls.cell = gto.Cell(
            atom=f'B 0 0 0; N {a / 2} {a / (2 * np.sqrt(3))} 0',
            a=[[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 10.0]],
            basis='gth-szv',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        kpts = cls.cell.make_kpts(cls.kmesh, time_reversal_symmetry=True)
        cls.kmf = scf.KRHF(cls.cell, kpts).density_fit().run()
        cls.lo, _ = make_lo_kpipek(
            cls.cell, cls.kmf, kpts, cls.kmesh, frozen_per_kpt=0)
        probe = KPNOMP2(cls.kmf, cls.lo, kmesh=cls.kmesh)
        cls.s1e_ref = kspace_to_ref_blocks(
            probe._kscf.get_ovlp(),
            get_k2s_phase(cls.cell, probe._kscf.kpts, cls.kmesh))
        cls.natm_sc = cls.cell.natm * int(np.prod(cls.kmesh))

    def _run(self, cls, domain_mode, ao2mo_mode='direct', bp_thr=0.999,
             principal_thr=0.99, doi_thr=3e-3, doi_metric='shell_max'):
        m = cls(self.kmf, self.lo, kmesh=self.kmesh)
        m.pbc_osv_mode = 'pao'
        m.pbc_pao_domain_mode = domain_mode
        m.pbc_ao2mo_mode = ao2mo_mode
        m.pbc_pao_bp_thresh = bp_thr
        m.pbc_pao_principal_thresh = principal_thr
        m.pbc_pao_doi_thresh = doi_thr
        m.pbc_pao_doi_metric = doi_metric
        m.thresh_osv = 1e-6
        m.thresh_distpair = 0
        m.kernel()
        return m

    def test_equidistant_shells_give_equal_bond_domains(self):
        prev_sizes = None
        for thr in (0.95, 0.99, 0.999, 0.9999):
            domains = reference_atom_domains(
                self.cell, self.lo, 4, mode='bp', s1e=self.s1e_ref,
                bp_thr=thr, kmesh=self.kmesh)
            sizes = sorted(len(d) for d in domains)
            with self.subTest(mode='bp', thr=thr):
                self.assertEqual(len(set(sizes)), 1 if thr == 0.9999 else 2)
                if thr < 0.9999:
                    self.assertEqual(max(Counter(sizes).values()), 3)
                else:
                    self.assertEqual(sizes, [self.natm_sc] * 4)
                if prev_sizes is not None:
                    self.assertEqual(len(prev_sizes), len(sizes))
                    for a, b in zip(prev_sizes, sizes):
                        self.assertLessEqual(a, b)
            prev_sizes = sizes

        for thr in (0.90, 0.99, 0.9999):
            domains = reference_atom_domains(
                self.cell, self.lo, 4, mode='principal', s1e=self.s1e_ref,
                principal_thr=thr, kmesh=self.kmesh)
            sizes = sorted(len(d) for d in domains)
            with self.subTest(mode='principal', thr=thr):
                if thr < 0.9999:
                    self.assertEqual(max(Counter(sizes).values()), 3)
                else:
                    self.assertEqual(sizes, [self.natm_sc] * 4)

    def test_bp_and_principal_converge_to_full(self):
        for cls in (KPNOMP2, kdOSVMP2):
            e_full = self._run(cls, 'full').e_corr
            bp_errs = [
                abs(self._run(cls, 'bp', bp_thr=thr).e_corr - e_full)
                for thr in (0.95, 0.99, 0.9999)
            ]
            pr_errs = [
                abs(self._run(cls, 'principal', principal_thr=thr).e_corr - e_full)
                for thr in (0.90, 0.99, 0.9999)
            ]
            with self.subTest(cls=cls.__name__):
                self.assertGreater(bp_errs[0], 1e-4)
                self.assertLess(bp_errs[-1], 1e-10)
                self.assertLessEqual(bp_errs[1], bp_errs[0] + 1e-12)
                self.assertLessEqual(bp_errs[2], bp_errs[1] + 1e-12)
                self.assertGreater(pr_errs[0], 1e-4)
                self.assertLess(pr_errs[-1], 1e-10)
                self.assertLessEqual(pr_errs[1], pr_errs[0] + 1e-12)
                self.assertLessEqual(pr_errs[2], pr_errs[1] + 1e-12)

    def test_doi_bond_symmetry_and_convergence_on_hbn(self):
        for metric in ('shell_max', 'frob'):
            prev_sizes = None
            for thr in (3e-2, 1e-2, 3e-3, 1e-3, 0.0):
                m = KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh)
                m.pbc_osv_mode = 'pao'
                m.pbc_pao_domain_mode = 'doi'
                m.pbc_pao_doi_metric = metric
                m.pbc_pao_doi_thresh = thr
                pao = m.make_pao_full()
                sizes = sorted(len(d) for d in pao.ref_atom_domains)
                with self.subTest(metric=metric, thr=thr):
                    counts = Counter(sizes)
                    self.assertGreaterEqual(max(counts.values()), 3)
                    if thr == 0.0:
                        self.assertEqual(sizes, [self.natm_sc] * 4)
                    if prev_sizes is not None:
                        self.assertEqual(len(prev_sizes), len(sizes))
                        for a, b in zip(prev_sizes, sizes):
                            self.assertLessEqual(a, b)
                prev_sizes = sizes

        for cls in (KPNOMP2, kdOSVMP2):
            e_full = self._run(cls, 'full').e_corr
            for metric in ('shell_max', 'frob'):
                errs = [
                    abs(self._run(cls, 'doi', doi_thr=thr, doi_metric=metric).e_corr - e_full)
                    for thr in (3e-2, 3e-3, 0.0)
                ]
                with self.subTest(cls=cls.__name__, metric=metric):
                    self.assertLess(errs[-1], 1e-10)
                    self.assertLessEqual(errs[1], errs[0] + 1e-10)
                    self.assertLessEqual(errs[2], errs[1] + 1e-10)

    def test_direct_matches_incore_and_outcore(self):
        for cls in (KPNOMP2, kdOSVMP2):
            for dom in ('full', 'bp', 'principal', 'doi'):
                with self.subTest(cls=cls.__name__, domain=dom):
                    m_in = self._run(
                        cls, dom, ao2mo_mode='incore',
                        bp_thr=0.95, principal_thr=0.90, doi_thr=1e-2)
                    m_dir = self._run(
                        cls, dom, ao2mo_mode='direct',
                        bp_thr=0.95, principal_thr=0.90, doi_thr=1e-2)
                    m_out = self._run(
                        cls, dom, ao2mo_mode='outcore',
                        bp_thr=0.95, principal_thr=0.90, doi_thr=1e-2)
                    for other in (m_dir, m_out):
                        self.assertAlmostEqual(other.e_corr, m_in.e_corr, delta=1e-10)
                        self.assertAlmostEqual(other.e_corr_os, m_in.e_corr_os, delta=1e-10)
                        self.assertAlmostEqual(other.e_corr_ss, m_in.e_corr_ss, delta=1e-10)


if __name__ == '__main__':
    unittest.main()
