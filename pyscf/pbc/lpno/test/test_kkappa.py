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

"""Real E2E checks for kappa-regularized KPNOMP2."""
import io
import unittest
import numpy as np

from pyscf import lib
from pyscf.pbc import gto, scf, mp as pbcmp
from pyscf.pbc.mp.kmp2 import _init_mp_df_eris
from pyscf.pbc.lpno import KPNOMP2, make_lo_kpipek, make_lo_kscdm
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo


def _canonical_kappa_kmp2(kmf, kappa):
    mp_ref = pbcmp.KMP2(kmf)
    nmo = mp_ref.nmo
    nocc = mp_ref.nocc
    nvir = nmo - nocc
    nkpts = mp_ref.nkpts
    kconserv = mp_ref.khelper.kconserv
    lov = _init_mp_df_eris(mp_ref)
    mo_e_o = [kmf.mo_energy[k][:nocc] for k in range(nkpts)]
    mo_e_v = [kmf.mo_energy[k][nocc:] for k in range(nkpts)]

    e_os = 0.0
    e_ss = 0.0
    oovv_ij = np.empty((nkpts, nocc, nocc, nvir, nvir), dtype=np.complex128)
    for ki in range(nkpts):
        for kj in range(nkpts):
            for ka in range(nkpts):
                kb = kconserv[ki, ka, kj]
                oovv_ij[ka] = (1.0 / nkpts) * lib.einsum(
                    'Lia,Ljb->iajb', lov[ki, ka], lov[kj, kb]).transpose(0, 2, 1, 3)
            for ka in range(nkpts):
                kb = kconserv[ki, ka, kj]
                eia = mo_e_v[ka][None, :] - mo_e_o[ki][:, None]
                ejb = mo_e_v[kb][None, :] - mo_e_o[kj][:, None]
                delta = lib.direct_sum('ia,jb->ijab', eia, ejb)
                weight = (1.0 - np.exp(-kappa * delta)) ** 2 / delta
                ed = -float(np.sum(np.abs(oovv_ij[ka]) ** 2 * weight))
                ex = float(np.sum(
                    np.conj(oovv_ij[ka]) * oovv_ij[kb].transpose(0, 1, 3, 2) * weight).real)
                e_os += ed
                e_ss += ed + ex
    e_os /= nkpts
    e_ss /= nkpts
    return e_os + e_ss, e_os, e_ss


class KappaKPNOMP2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = gto.Cell(
            atom='Li 0 0 0; H 0.7 0.9 1.4',
            a=np.diag([3.4, 3.8, 4.2]),
            basis='gth-dzv',
            pseudo={'Li': 'gth-pade-q3', 'H': 'gth-pade'},
            verbose=0,
        ).build()
        cls.kmesh = [1, 1, 2]
        cls.kpts = cls.cell.make_kpts(cls.kmesh)
        cls.kmf = scf.KRHF(cls.cell, cls.kpts).density_fit().run()
        cls.lo_pm, _ = make_lo_kpipek(
            cls.cell, cls.kmf, cls.kpts, cls.kmesh, frozen_per_kpt=0)
        cls.lo_scdm, _ = make_lo_kscdm(
            cls.cell, cls.kmf, cls.kpts, cls.kmesh, frozen_per_kpt=0)
        cls.lo_trans = make_translation_symmetric_lo(
            cls.cell, cls.kmf, cls.kpts, cls.kmesh)
        cls.e_kmp2 = pbcmp.KMP2(cls.kmf).run().e_corr

        cls.he_kmesh = [1, 1, 5]
        he_cell = gto.Cell(
            atom='He 0 0 0',
            a=np.eye(3) * 3.0,
            basis='gth-dzvp',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        he_kpts = he_cell.make_kpts(cls.he_kmesh)
        cls.he_kmf = scf.KRHF(he_cell, he_kpts).density_fit().run()
        cls.he_lo = make_translation_symmetric_lo(
            he_cell, cls.he_kmf, he_kpts, cls.he_kmesh)

        cls.lih3_kmesh = [1, 1, 3]
        lih3_cell = gto.Cell(
            atom='Li 0 0 0; H 2.042 2.042 2.042',
            a='0 2.042 2.042; 2.042 0 2.042; 2.042 2.042 0',
            basis='sto-3g',
            verbose=0,
        ).build()
        lih3_kpts = lih3_cell.make_kpts(cls.lih3_kmesh, time_reversal_symmetry=True)
        cls.lih3_kmf = scf.KRHF(lih3_cell, lih3_kpts).density_fit().run()
        cls.lih3_lo, cls.lih3_frozen = make_lo_kscdm(
            lih3_cell, cls.lih3_kmf, lih3_kpts, cls.lih3_kmesh, frozen_per_kpt=0)

    def _run_kpno(self, lo_coeff, osv_mode, kappa, full_domain=True, with_t2=True,
                  conv_tol=None):
        m = KPNOMP2(self.kmf, lo_coeff, kmesh=self.kmesh, kappa=kappa)
        m.pbc_osv_mode = osv_mode
        m.thresh_distpair = 0
        m.promote_screened_pairs = False
        if conv_tol is not None:
            m.conv_tol = conv_tol
        if full_domain:
            m.thresh_osv = 1e-9
            m.thresh_pno = 1e-9
            m.thresh_weakpair = 0
            m.thresh_foo = 0
            if osv_mode == 'pao':
                m.pbc_pao_domain_mode = 'full'
                m.pbc_pao_pair_screening = False
        else:
            m.thresh_osv = 1e-4
            m.thresh_pno = 1e-4
        m.kernel(with_t2=with_t2)
        return m

    def test_full_domain_matches_canonical_kappa_kmp2(self):
        kappa = 1.1
        e_ref, e_os_ref, e_ss_ref = _canonical_kappa_kmp2(self.kmf, kappa)
        self.assertLess(abs(e_ref), abs(self.e_kmp2))

        for osv_mode in ('canonical', 'pao'):
            with self.subTest(osv_mode=osv_mode):
                m = self._run_kpno(self.lo_pm, osv_mode, kappa=kappa, full_domain=True)
                self.assertTrue(m.converged)
                self.assertAlmostEqual(m.e_corr, e_ref, delta=1e-6)
                self.assertAlmostEqual(m.e_corr_os, e_os_ref, delta=1e-6)
                self.assertAlmostEqual(m.e_corr_ss, e_ss_ref, delta=1e-6)

    def test_large_kappa_recovers_unregularized_kpno_and_kmp2(self):
        for osv_mode in ('canonical', 'pao'):
            with self.subTest(osv_mode=osv_mode, regime='finite_pno'):
                m_unreg = self._run_kpno(
                    self.lo_pm, osv_mode, kappa=None, full_domain=False)
                m_large = self._run_kpno(
                    self.lo_pm, osv_mode, kappa=1e4, full_domain=False)
                self.assertTrue(m_large.converged)
                self.assertAlmostEqual(m_large.e_corr, m_unreg.e_corr, delta=1e-7)

            with self.subTest(osv_mode=osv_mode, regime='full_domain'):
                m_full = self._run_kpno(
                    self.lo_pm, osv_mode, kappa=1e4, full_domain=True)
                self.assertTrue(m_full.converged)
                self.assertAlmostEqual(m_full.e_corr, self.e_kmp2, delta=1e-6)

    def test_occupied_rotation_invariance_with_kappa(self):
        energies = [
            self._run_kpno(lo, 'canonical', kappa=1.1, full_domain=True).e_corr
            for lo in (self.lo_pm, self.lo_scdm, self.lo_trans)
        ]
        self.assertAlmostEqual(energies[0], energies[1], delta=1e-6)
        self.assertAlmostEqual(energies[0], energies[2], delta=1e-6)

    def test_with_t2_false_matches_with_t2_true(self):
        m_with = self._run_kpno(
            self.lo_pm, 'canonical', kappa=1.1, with_t2=True, conv_tol=1e-12)
        m_without = self._run_kpno(
            self.lo_pm, 'canonical', kappa=1.1, with_t2=False, conv_tol=1e-12)
        self.assertIsNotNone(m_with.t2)
        self.assertIsNone(m_without.t2)
        self.assertAlmostEqual(m_without.e_corr, m_with.e_corr, delta=1e-10)

    def test_empty_and_mixed_strong_pairs_under_kappa(self):
        m_ref_empty = KPNOMP2(self.he_kmf, self.he_lo, kmesh=self.he_kmesh)
        m_ref_empty.pbc_osv_mode = 'canonical'
        m_ref_empty.thresh_osv = 1.0
        m_ref_empty.thresh_distpair = 0
        m_ref_empty.thresh_weakpair = 0
        m_ref_empty.kernel(with_t2=True)

        for thresh_osv, kappa in ((1.0, 1.5), (0.01, 0.01)):
            for with_t2 in (True, False):
                with self.subTest(case='all_empty', thresh_osv=thresh_osv,
                                  kappa=kappa, with_t2=with_t2):
                    m = KPNOMP2(
                        self.he_kmf, self.he_lo, kmesh=self.he_kmesh, kappa=kappa)
                    m.pbc_osv_mode = 'canonical'
                    m.thresh_osv = thresh_osv
                    m.thresh_distpair = 0
                    m.thresh_weakpair = 0
                    m.keep_pair_data = with_t2
                    e, t2 = m.kernel(with_t2=with_t2)
                    self.assertTrue(m.converged)
                    self.assertEqual(e, 0.0)
                    self.assertEqual(m.e_corr, 0.0)
                    self.assertEqual(m.e_corr_os, 0.0)
                    self.assertEqual(m.e_corr_ss, 0.0)
                    self.assertFalse(np.signbit(m.e_corr_os))
                    self.assertFalse(np.signbit(m.e_corr_ss))
                    if with_t2:
                        self.assertEqual(set(t2), set(m_ref_empty.t2))
                        for key in m_ref_empty.t2:
                            self.assertEqual(t2[key].shape, (0, 0))
                        np.testing.assert_allclose(
                            m.to_canonical_t2(), 0.0, rtol=0, atol=0.0)
                    else:
                        self.assertIsNone(t2)
                        self.assertIsNone(m.t2)

        m_bare = KPNOMP2(
            self.lih3_kmf, self.lih3_lo, frozen=self.lih3_frozen,
            kmesh=self.lih3_kmesh)
        m_bare.pbc_osv_mode = 'canonical'
        m_bare.thresh_osv = 0.01
        m_bare.thresh_distpair = 0
        m_bare.thresh_weakpair = 0
        m_bare.thresh_coupling = 0
        m_bare.promote_screened_pairs = False
        m_bare.conv_tol = 1e-12
        m_bare.kernel()

        for kappa, expected_log in (
            (1.5, 'Lanczos (direct,'),
            (1e4, 'Lanczos (shift-invert'),
        ):
            e_by_flag = {}
            for with_t2 in (True, False):
                with self.subTest(case='mixed', kappa=kappa, with_t2=with_t2):
                    stream = io.StringIO()
                    m = KPNOMP2(
                        self.lih3_kmf, self.lih3_lo, frozen=self.lih3_frozen,
                        kmesh=self.lih3_kmesh, kappa=kappa)
                    m.verbose = 4
                    m.stdout = stream
                    m.pbc_osv_mode = 'canonical'
                    m.thresh_osv = 0.01
                    m.thresh_distpair = 0
                    m.thresh_weakpair = 0
                    m.conv_tol = 1e-12
                    m.keep_pair_data = with_t2
                    e, t2 = m.kernel(with_t2=with_t2)
                    self.assertIn(expected_log, stream.getvalue())
                    self.assertTrue(m.converged)
                    e_by_flag[with_t2] = (e, m.e_corr_os, m.e_corr_ss)
                    if kappa == 1e4:
                        self.assertAlmostEqual(e, m_bare.e_corr, delta=1e-12)
                    if with_t2:
                        n_empty = sum(1 for v in t2.values() if v.size == 0)
                        n_nonempty = sum(1 for v in t2.values() if v.size > 0)
                        self.assertGreater(n_empty, 0)
                        self.assertGreater(n_nonempty, 0)
                    else:
                        self.assertIsNone(t2)
                        self.assertIsNone(m.t2)
            self.assertAlmostEqual(e_by_flag[True][0], e_by_flag[False][0], delta=1e-12)
            self.assertAlmostEqual(e_by_flag[True][1], e_by_flag[False][1], delta=1e-12)
            self.assertAlmostEqual(e_by_flag[True][2], e_by_flag[False][2], delta=1e-12)

    def test_invalid_kappa_raises(self):
        for bad_kappa in (0, -1.0, np.inf, np.nan, True):
            with self.subTest(kappa=bad_kappa):
                with self.assertRaises(ValueError):
                    KPNOMP2(self.kmf, self.lo_pm, kmesh=self.kmesh, kappa=bad_kappa)


if __name__ == '__main__':
    unittest.main()
