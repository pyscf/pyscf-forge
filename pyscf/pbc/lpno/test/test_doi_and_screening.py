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

"""Real E2E tests for periodic DOI PAO domains and calibrated pair screening."""
import io
import unittest
import numpy as np
from pyscf.pbc import gto, scf, mp as pbcmp
from pyscf.pbc.lpno import (
    KPNOMP2,
    kdOSVMP2,
    make_lo_kpipek,
    make_lo_kscdm,
)
from pyscf.pbc.lpno.kpao import (
    PeriodicPAO,
    doi_atom_domains_kspace,
    doi_atom_domains_supercell,
    doi_scores_kspace,
    doi_scores_supercell,
)
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo
from pyscf.pbc.lpno.kref import SupercellGeometry


def _axis_angle_rotation(axis, degrees):
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    theta = np.deg2rad(degrees)
    k = np.array([
        [0.0, -u[2], u[1]],
        [u[2], 0.0, -u[0]],
        [-u[1], u[0], 0.0],
    ])
    return np.eye(3) + np.sin(theta) * k + (1.0 - np.cos(theta)) * (k @ k)


def _canonical_score_matrix(scores):
    rows = np.sort(np.asarray(scores, dtype=np.float64), axis=1)
    order = np.lexsort(rows.T)
    return rows[order]


def _split_general_basis(basis_dict):
    segmented = {}
    for elem, shells in basis_dict.items():
        out = []
        for shell in shells:
            l_ang = shell[0]
            prim_rows = shell[1:]
            nctr = len(prim_rows[0]) - 1
            for c in range(nctr):
                rows = [[row[0], row[c + 1]] for row in prim_rows if row[c + 1] != 0.0]
                if rows:
                    out.append([l_ang] + rows)
        segmented[elem] = out
    return segmented


class PeriodicDOIE2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a_si = 5.431
        rot = _axis_angle_rotation([1.0, -2.0, 1.5], 29.0)
        lat_si = np.array([
            [0.0, a_si / 2, a_si / 2],
            [a_si / 2, 0.0, a_si / 2],
            [a_si / 2, a_si / 2, 0.0],
        ]) @ rot.T
        pos_si = np.array([[0.0, 0.0, 0.0], [a_si / 4, a_si / 4, a_si / 4]]) @ rot.T
        cls.si_kmesh = [2, 2, 2]
        cls.si_cell = gto.Cell(
            atom=[('Si', pos_si[0]), ('Si', pos_si[1])],
            a=lat_si,
            basis='gth-szv',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        si_kpts = cls.si_cell.make_kpts(cls.si_kmesh, time_reversal_symmetry=True)
        cls.si_kmf = scf.KRHF(cls.si_cell, si_kpts).density_fit().run()
        cls.si_lo, cls.si_frozen = make_lo_kscdm(
            cls.si_cell, cls.si_kmf, si_kpts, cls.si_kmesh, frozen_per_kpt=0)

        a_bn = 3.59
        cls.bn_kmesh = [2, 2, 2]
        cls.bn_cell = gto.Cell(
            atom=f'B 0 0 0; N {a_bn / 4} {a_bn / 4} {a_bn / 4}',
            a=[[0, a_bn / 2, a_bn / 2], [a_bn / 2, 0, a_bn / 2], [a_bn / 2, a_bn / 2, 0]],
            basis='gth-szv',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        bn_kpts = cls.bn_cell.make_kpts(cls.bn_kmesh, time_reversal_symmetry=True)
        cls.bn_kmf = scf.KRHF(cls.bn_cell, bn_kpts).density_fit().run()
        cls.bn_lo, cls.bn_frozen = make_lo_kscdm(
            cls.bn_cell, cls.bn_kmf, bn_kpts, cls.bn_kmesh, frozen_per_kpt=0)

    def _run_si(self, cls, domain_mode, ao2mo_mode='direct', doi_thr=3e-3,
                doi_metric='shell_max', frozen=None):
        m = cls(
            self.si_kmf,
            self.si_lo,
            frozen=self.si_frozen if frozen is None else frozen,
            kmesh=self.si_kmesh,
        )
        m.pbc_osv_mode = 'pao'
        m.pbc_pao_domain_mode = domain_mode
        m.pbc_ao2mo_mode = ao2mo_mode
        m.pbc_pao_doi_thresh = doi_thr
        m.pbc_pao_doi_metric = doi_metric
        m.thresh_distpair = 0
        m.kernel()
        return m

    def test_rotated_si_exact_bond_symmetry_and_convergence(self):
        natm_sc = self.si_cell.natm * int(np.prod(self.si_kmesh))
        for metric in ('shell_max', 'frob'):
            prev_size = 0
            for thr in (3e-2, 1e-2, 3e-3, 1e-3, 0.0):
                m = KPNOMP2(self.si_kmf, self.si_lo, kmesh=self.si_kmesh)
                m.pbc_osv_mode = 'pao'
                m.pbc_pao_domain_mode = 'doi'
                m.pbc_pao_doi_metric = metric
                m.pbc_pao_doi_thresh = thr
                pao = m.make_pao_full()
                sizes = [len(d) for d in pao.ref_atom_domains]
                with self.subTest(metric=metric, thr=thr):
                    self.assertEqual(len(sizes), 4)
                    self.assertEqual(len(set(sizes)), 1)
                    self.assertGreaterEqual(sizes[0], prev_size)
                    if thr == 0.0:
                        self.assertEqual(sizes[0], natm_sc)
                prev_size = sizes[0]

        for cls in (KPNOMP2, kdOSVMP2):
            e_full = self._run_si(cls, 'full').e_corr
            for metric in ('shell_max', 'frob'):
                errs = [
                    abs(self._run_si(cls, 'doi', doi_thr=thr, doi_metric=metric).e_corr - e_full)
                    for thr in (3e-2, 3e-3, 0.0)
                ]
                with self.subTest(cls=cls.__name__, metric=metric):
                    self.assertLess(errs[-1], 1e-10)
                    self.assertLessEqual(errs[1], errs[0] + 1e-10)
                    self.assertLessEqual(errs[2], errs[1] + 1e-10)

    def test_rigidly_rotated_hbn_so3_invariance(self):
        a = 2.504
        kmesh = [2, 2, 1]
        lat0 = np.array([
            [a, 0.0, 0.0],
            [-a / 2, a * np.sqrt(3.0) / 2, 0.0],
            [0.0, 0.0, 10.0],
        ])
        pos0 = np.array([
            [0.0, 0.0, 0.0],
            [a / 2, a / (2 * np.sqrt(3.0)), 0.0],
        ])
        rot = _axis_angle_rotation([1.0, 2.0, 3.0], 37.0)

        def build_hbn(lat, pos):
            cell = gto.Cell(
                atom=[('B', pos[0]), ('N', pos[1])],
                a=lat,
                basis='gth-szv',
                pseudo='gth-pade',
                verbose=0,
            ).build()
            kpts = cell.make_kpts(kmesh, time_reversal_symmetry=True)
            kmf = scf.KRHF(cell, kpts).density_fit().run()
            lo, _ = make_lo_kpipek(cell, kmf, kpts, kmesh, frozen_per_kpt=0)
            m = KPNOMP2(kmf, lo, kmesh=kmesh)
            pao = PeriodicPAO(
                mol=SupercellGeometry(m._kscf.cell, kmesh),
                occ_coeff=m.lo_coeff,
                nlo_per_cell=m.nlo_per_cell,
                nlo=m.nlo,
                cell_sub=m._cell_sub,
                kmf=m._kscf,
                kmesh=kmesh,
            )
            return kmf, lo, m, pao

        kmf0, lo0, m0, pao0 = build_hbn(lat0, pos0)
        kmf1, lo1, m1, pao1 = build_hbn(lat0 @ rot.T, pos0 @ rot.T)

        for grid_level, tol in ((0, 1e-3), (1, 1e-4)):
            for metric in ('shell_max', 'frob'):
                s0 = doi_scores_kspace(
                    m0._kscf.cell, m0._kscf.kpts, kmesh, m0.lo_coeff, m0.nlo_per_cell,
                    pao0._p_k_raw, pao0._pao_norm2,
                    metric=metric, grid_level=grid_level, norm_thr=pao0.norm_thr,
                    phase=pao0._phase,
                )
                s1 = doi_scores_kspace(
                    m1._kscf.cell, m1._kscf.kpts, kmesh, m1.lo_coeff, m1.nlo_per_cell,
                    pao1._p_k_raw, pao1._pao_norm2,
                    metric=metric, grid_level=grid_level, norm_thr=pao1.norm_thr,
                    phase=pao1._phase,
                )
                diff = float(np.max(np.abs(
                    _canonical_score_matrix(s0) - _canonical_score_matrix(s1)
                )))
                with self.subTest(grid_level=grid_level, metric=metric):
                    self.assertLess(diff, tol)

        for metric in ('shell_max', 'frob'):
            e_vals = []
            dom_sizes = []
            for kmf, lo in ((kmf0, lo0), (kmf1, lo1)):
                m = KPNOMP2(kmf, lo, kmesh=kmesh)
                m.pbc_osv_mode = 'pao'
                m.pbc_pao_domain_mode = 'doi'
                m.pbc_pao_doi_metric = metric
                m.pbc_pao_doi_thresh = 1e-2
                m.pbc_pao_doi_grid_level = 1
                m.thresh_distpair = 0
                m.kernel()
                e_vals.append(m.e_corr)
                dom_sizes.append(sorted(len(d) for d in m._pao.ref_atom_domains))
            with self.subTest(energy_metric=metric):
                self.assertEqual(dom_sizes[0], dom_sizes[1])
                self.assertAlmostEqual(e_vals[0], e_vals[1], delta=1e-6)

    def test_odd_mesh_3x3x1_doi_kspace_vs_supercell_parity(self):
        a = 2.504
        kmesh = [3, 3, 1]
        cell = gto.Cell(
            atom=f'B 0 0 0; N {a / 2} {a / (2 * np.sqrt(3.0))} 0',
            a=[[a, 0.0, 0.0], [-a / 2, a * np.sqrt(3.0) / 2, 0.0], [0.0, 0.0, 10.0]],
            basis='gth-szv',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        kpts = cell.make_kpts(kmesh, time_reversal_symmetry=True)
        kmf = scf.KRHF(cell, kpts).density_fit().run()
        lo, _ = make_lo_kpipek(cell, kmf, kpts, kmesh, frozen_per_kpt=0)
        m = KPNOMP2(kmf, lo, kmesh=kmesh)
        pao_k = PeriodicPAO(
            mol=SupercellGeometry(m._kscf.cell, kmesh),
            occ_coeff=m.lo_coeff,
            nlo_per_cell=m.nlo_per_cell,
            nlo=m.nlo,
            cell_sub=m._cell_sub,
            kmf=m._kscf,
            kmesh=kmesh,
        )
        vir_coeff = m.split_mo_coeff()[2]
        for metric in ('shell_max', 'frob'):
            s_k = doi_scores_kspace(
                m._kscf.cell, m._kscf.kpts, kmesh, m.lo_coeff, m.nlo_per_cell,
                pao_k._p_k_raw, pao_k._pao_norm2,
                metric=metric, grid_level=0, norm_thr=pao_k.norm_thr, phase=pao_k._phase,
            )
            s_s = doi_scores_supercell(
                m._kscf.cell, m._kscf.kpts, kmesh, m.lo_coeff, m.nlo_per_cell,
                vir_coeff=vir_coeff, s1e=m.s1e,
                metric=metric, grid_level=0, norm_thr=pao_k.norm_thr, phase=pao_k._phase,
            )
            with self.subTest(metric=metric):
                np.testing.assert_allclose(s_s, s_k, rtol=0, atol=1e-12)
            for thr in (3e-2, 1e-2, 3e-3):
                d_k = doi_atom_domains_kspace(
                    m._kscf.cell, m._kscf.kpts, kmesh, m.lo_coeff, m.nlo_per_cell,
                    pao_k._p_k_raw, pao_k._pao_norm2,
                    doi_thr=thr, metric=metric, grid_level=0,
                    norm_thr=pao_k.norm_thr, phase=pao_k._phase,
                )
                d_s = doi_atom_domains_supercell(
                    m._kscf.cell, m._kscf.kpts, kmesh, m.lo_coeff, m.nlo_per_cell,
                    vir_coeff=vir_coeff, s1e=m.s1e,
                    doi_thr=thr, metric=metric, grid_level=0,
                    norm_thr=pao_k.norm_thr, phase=pao_k._phase,
                )
                with self.subTest(metric=metric, thr=thr):
                    self.assertEqual(len(d_k), len(d_s))
                    for dom_k, dom_s in zip(d_k, d_s):
                        np.testing.assert_array_equal(dom_k, dom_s)

    def test_generally_contracted_vs_segmented_basis_invariance(self):
        kmesh = [1, 1, 2]
        gen_basis = {
            'He': [
                [0,
                 [38.421634, 0.04013973935, 0.0],
                 [5.7780300, 0.26124609700, 0.0],
                 [1.2417740, 0.79318462460, 0.0],
                 [0.2979640, 0.0, 1.0]],
                [1, [1.275, 1.0]],
            ],
        }
        cell_gen = gto.Cell(
            atom='He 0 0 0',
            a=np.eye(3) * 3.0,
            basis=gen_basis,
            verbose=0,
        ).build()
        self.assertTrue(any(cell_gen.bas_nctr(ib) > 1 for ib in range(cell_gen.nbas)))

        cell_seg = gto.Cell(
            atom='He 0 0 0',
            a=np.eye(3) * 3.0,
            basis=_split_general_basis(gen_basis),
            verbose=0,
        ).build()
        self.assertTrue(all(cell_seg.bas_nctr(ib) == 1 for ib in range(cell_seg.nbas)))

        def get_scores(cell, metric):
            kpts = cell.make_kpts(kmesh)
            kmf = scf.KRHF(cell, kpts).density_fit().run()
            lo = make_translation_symmetric_lo(cell, kmf, kpts, kmesh)
            m = KPNOMP2(kmf, lo, kmesh=kmesh)
            pao = PeriodicPAO(
                mol=SupercellGeometry(m._kscf.cell, kmesh),
                occ_coeff=m.lo_coeff,
                nlo_per_cell=m.nlo_per_cell,
                nlo=m.nlo,
                cell_sub=m._cell_sub,
                kmf=m._kscf,
                kmesh=kmesh,
            )
            return doi_scores_kspace(
                m._kscf.cell, m._kscf.kpts, kmesh, m.lo_coeff, m.nlo_per_cell,
                pao._p_k_raw, pao._pao_norm2,
                metric=metric, grid_level=0, norm_thr=pao.norm_thr, phase=pao._phase,
            )

        for metric in ('shell_max', 'frob'):
            with self.subTest(metric=metric):
                np.testing.assert_allclose(
                    get_scores(cell_gen, metric),
                    get_scores(cell_seg, metric),
                    rtol=0,
                    atol=1e-10,
                )

    def test_rotated_si_doi_direct_vs_incore_parity(self):
        for cls in (KPNOMP2, kdOSVMP2):
            for metric in ('shell_max', 'frob'):
                with self.subTest(cls=cls.__name__, metric=metric):
                    m_dir = self._run_si(
                        cls, 'doi', ao2mo_mode='direct', doi_thr=1e-2, doi_metric=metric)
                    m_inc = self._run_si(
                        cls, 'doi', ao2mo_mode='incore', doi_thr=1e-2, doi_metric=metric)
                    self.assertAlmostEqual(m_dir.e_corr, m_inc.e_corr, delta=1e-10)
                    self.assertAlmostEqual(m_dir.e_corr_os, m_inc.e_corr_os, delta=1e-10)
                    self.assertAlmostEqual(m_dir.e_corr_ss, m_inc.e_corr_ss, delta=1e-10)

    def test_doi_supercell_fallback_parity_and_frozen_virtuals(self):
        m = KPNOMP2(self.si_kmf, self.si_lo, kmesh=self.si_kmesh)
        m.pbc_osv_mode = 'pao'
        pao_k = PeriodicPAO(
            mol=SupercellGeometry(m._kscf.cell, self.si_kmesh),
            occ_coeff=m.lo_coeff,
            nlo_per_cell=m.nlo_per_cell,
            nlo=m.nlo,
            cell_sub=m._cell_sub,
            kmf=m._kscf,
            kmesh=self.si_kmesh,
        )
        vir_coeff = m.split_mo_coeff()[2]
        for metric in ('shell_max', 'frob'):
            s_k = doi_scores_kspace(
                m._kscf.cell, m._kscf.kpts, m.kmesh, m.lo_coeff, m.nlo_per_cell,
                pao_k._p_k_raw, pao_k._pao_norm2,
                metric=metric, grid_level=0, norm_thr=pao_k.norm_thr, phase=pao_k._phase,
            )
            s_s = doi_scores_supercell(
                m._kscf.cell, m._kscf.kpts, m.kmesh, m.lo_coeff, m.nlo_per_cell,
                vir_coeff=vir_coeff, s1e=m.s1e,
                metric=metric, grid_level=0, norm_thr=pao_k.norm_thr, phase=pao_k._phase,
            )
            with self.subTest(score_parity_metric=metric):
                np.testing.assert_allclose(s_s, s_k, rtol=0, atol=1e-12)
            for thr in (3e-2, 1e-2, 3e-3):
                d_k = doi_atom_domains_kspace(
                    m._kscf.cell, m._kscf.kpts, m.kmesh, m.lo_coeff, m.nlo_per_cell,
                    pao_k._p_k_raw, pao_k._pao_norm2,
                    doi_thr=thr, metric=metric, grid_level=0,
                    norm_thr=pao_k.norm_thr, phase=pao_k._phase,
                )
                d_s = doi_atom_domains_supercell(
                    m._kscf.cell, m._kscf.kpts, m.kmesh, m.lo_coeff, m.nlo_per_cell,
                    vir_coeff=vir_coeff, s1e=m.s1e,
                    doi_thr=thr, metric=metric, grid_level=0,
                    norm_thr=pao_k.norm_thr, phase=pao_k._phase,
                )
                with self.subTest(metric=metric, thr=thr):
                    self.assertEqual(len(d_k), len(d_s))
                    for a, b in zip(d_k, d_s):
                        np.testing.assert_array_equal(a, b)

        nmo_sc = self.si_cell.nao_nr() * int(np.prod(self.si_kmesh))
        frozen_vir = [nmo_sc - 1]
        m_fv_full = self._run_si(
            KPNOMP2, 'full', ao2mo_mode='incore', frozen=frozen_vir)
        for metric in ('shell_max', 'frob'):
            with self.subTest(frozen_vir_metric=metric):
                m_fv_doi0 = self._run_si(
                    KPNOMP2, 'doi', ao2mo_mode='incore', doi_thr=0.0,
                    doi_metric=metric, frozen=frozen_vir)
                m_fv_doi_norm = self._run_si(
                    KPNOMP2, 'doi', ao2mo_mode='incore', doi_thr=3e-3,
                    doi_metric=metric, frozen=frozen_vir)
                m_fv_doi_loose = self._run_si(
                    KPNOMP2, 'doi', ao2mo_mode='incore', doi_thr=3e-2,
                    doi_metric=metric, frozen=frozen_vir)
                err0 = abs(m_fv_doi0.e_corr - m_fv_full.e_corr)
                err_norm = abs(m_fv_doi_norm.e_corr - m_fv_full.e_corr)
                err_loose = abs(m_fv_doi_loose.e_corr - m_fv_full.e_corr)
                self.assertLess(err0, 1e-10)
                self.assertLess(err_norm, 5e-4)
                self.assertLessEqual(err_norm, err_loose + 1e-10)

    def test_bn_2x2x2_doi_sanity(self):
        m_full = KPNOMP2(self.bn_kmf, self.bn_lo, kmesh=self.bn_kmesh)
        m_full.pbc_osv_mode = 'pao'
        m_full.pbc_pao_domain_mode = 'full'
        m_full.thresh_distpair = 0
        m_full.kernel()

        for metric in ('shell_max', 'frob'):
            m_doi = KPNOMP2(self.bn_kmf, self.bn_lo, kmesh=self.bn_kmesh)
            m_doi.pbc_osv_mode = 'pao'
            m_doi.pbc_pao_domain_mode = 'doi'
            m_doi.pbc_pao_doi_metric = metric
            m_doi.pbc_pao_doi_thresh = 3e-3
            m_doi.thresh_distpair = 0
            m_doi.kernel()
            sizes = [len(d) for d in m_doi._pao.ref_atom_domains]
            with self.subTest(metric=metric):
                self.assertEqual(len(sizes), 4)
                self.assertEqual(len(set(sizes)), 1)
                self.assertLess(abs(m_doi.e_corr - m_full.e_corr), 5e-4)

    def test_invalid_doi_options_raise(self):
        bad_cases = (
            ('pbc_pao_doi_metric', 'max'),
            ('pbc_pao_doi_metric', 'invalid'),
            ('pbc_pao_doi_metric', None),
            ('pbc_pao_doi_thresh', -1e-3),
            ('pbc_pao_doi_thresh', float('nan')),
            ('pbc_pao_doi_thresh', float('inf')),
            ('pbc_pao_doi_thresh', True),
            ('pbc_pao_doi_grid_level', -1),
            ('pbc_pao_doi_grid_level', 10),
            ('pbc_pao_doi_grid_level', 1.5),
            ('pbc_pao_doi_grid_level', True),
        )
        for attr, val in bad_cases:
            with self.subTest(attr=attr, val=val):
                m = KPNOMP2(self.bn_kmf, self.bn_lo, kmesh=self.bn_kmesh)
                m.pbc_osv_mode = 'pao'
                m.pbc_pao_domain_mode = 'doi'
                setattr(m, attr, val)
                with self.assertRaises(ValueError):
                    m.make_pao_full()


class CalibratedScreeningE2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kmesh = [1, 1, 5]
        cell = gto.Cell(
            atom='He 0 0 0',
            a=np.eye(3) * 3.0,
            basis='gth-dzvp',
            pseudo='gth-pade',
            verbose=0,
        ).build()
        kpts = cell.make_kpts(cls.kmesh)
        cls.kmf = scf.KRHF(cell, kpts).density_fit().run()
        cls.e_kmp2 = pbcmp.KMP2(cls.kmf).run().e_corr
        cls.lo = make_translation_symmetric_lo(cell, cls.kmf, kpts, cls.kmesh)

    def test_auto_scaling_and_zero_self_warning_across_thresh_pno(self):
        errs = {}
        for tp in (3e-7, 1e-7, 1e-8, 1e-9):
            stream = io.StringIO()
            m = KPNOMP2(self.kmf, self.lo, thresh_pno=tp, kmesh=self.kmesh)
            m.verbose = 3
            m.stdout = stream
            m.kernel()
            with self.subTest(thresh_pno=tp):
                self.assertTrue(m.converged)
                self.assertFalse(m._promote_screened)
                self.assertNotIn('bypass the weak-pair tier', stream.getvalue())
                if tp == 1e-9:
                    self.assertFalse(np.any(m._pair_mask['Weak pair']))
                    self.assertFalse(np.any(m._pair_mask['Dist pair']))
            errs[tp] = abs(m.e_corr - self.e_kmp2)

        self.assertLess(errs[1e-8], errs[3e-7])
        self.assertLessEqual(errs[1e-9], errs[1e-8] + 1e-10)

    def test_pao_pair_screening_none_follows_thresh_distpair(self):
        for cls in (KPNOMP2, kdOSVMP2):
            m_ref = cls(self.kmf, self.lo, kmesh=self.kmesh)
            m_ref.pbc_osv_mode = 'canonical'
            m_ref.thresh_distpair = 7e-6
            m_ref.kernel()

            m_pao_auto = cls(self.kmf, self.lo, kmesh=self.kmesh)
            m_pao_auto.pbc_osv_mode = 'pao'
            m_pao_auto.thresh_distpair = 7e-6
            m_pao_auto.kernel()

            m_pao_off = cls(self.kmf, self.lo, kmesh=self.kmesh)
            m_pao_off.pbc_osv_mode = 'pao'
            m_pao_off.thresh_distpair = 7e-6
            m_pao_off.pbc_pao_pair_screening = False
            m_pao_off.kernel()

            m_pao_zero = cls(self.kmf, self.lo, kmesh=self.kmesh)
            m_pao_zero.pbc_osv_mode = 'pao'
            m_pao_zero.thresh_distpair = 0
            m_pao_zero.kernel()

            with self.subTest(cls=cls.__name__):
                np.testing.assert_array_equal(
                    m_pao_auto._pair_mask['Dist pair'],
                    m_ref._pair_mask['Dist pair'],
                )
                self.assertTrue(np.any(m_pao_auto._pair_mask['Dist pair']))
                self.assertAlmostEqual(m_pao_auto.e_corr, m_ref.e_corr, delta=1e-7)
                self.assertFalse(np.any(m_pao_off._pair_mask['Dist pair']))
                self.assertFalse(np.any(m_pao_zero._pair_mask['Dist pair']))
                self.assertAlmostEqual(m_pao_off.e_corr, m_pao_zero.e_corr, delta=1e-10)

    def test_weak_pair_domains_excluded_from_residual_and_storage(self):
        for mode in ('canonical', 'pao'):
            for promote in (False, True):
                with self.subTest(mode=mode, promote=promote):
                    m = KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh)
                    m.pbc_osv_mode = mode
                    m.thresh_distpair = 7e-6
                    m.thresh_weakpair = 1e-4
                    m.promote_screened_pairs = promote
                    if promote:
                        m.thresh_coupling = 0
                    m.keep_pair_data = False
                    pd = m.make_pair_domain()
                    mask_weak = m._pair_mask['Weak pair']
                    self.assertTrue(np.any(mask_weak))
                    self.assertFalse(np.any(pd.pair_mask_residual & mask_weak))
                    self.assertTrue(np.all(pd.pair_mask_residual[pd.pair_mask_strong]))
                    if promote:
                        self.assertTrue(np.any(pd.pair_mask_promoted))
                        self.assertTrue(np.all(pd.pair_mask_residual[pd.pair_mask_promoted]))
                    else:
                        self.assertFalse(np.any(pd.pair_mask_promoted))
                    for i, j in zip(*np.where(mask_weak)):
                        self.assertNotIn(int(j), pd.e[int(i)])
                        self.assertNotIn(int(j), pd.w[int(i)])
                        self.assertNotIn(int(j), pd.K[int(i)])
                    m.kernel()
                    self.assertTrue(m.converged)

    def test_distpair_gt_weakpair_warns(self):
        stream = io.StringIO()
        m = KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh)
        m.thresh_distpair = 1e-4
        m.thresh_weakpair = 1e-5
        m.verbose = 3
        m.stdout = stream
        m.check_sanity()
        self.assertIn('thresh_distpair', stream.getvalue())

    def test_set_thresholds_accuracy_hierarchy(self):
        m_default = KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh).run()
        errs = {}
        e_pno = {}
        for tier in ('loose', 'normal', 'tight', 'verytight'):
            m = KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh).set_thresholds(tier)
            m.kernel()
            self.assertTrue(m.converged)
            e_pno[tier] = m.e_corr
            errs[tier] = abs(m.e_corr - self.e_kmp2)

        self.assertAlmostEqual(e_pno['normal'], m_default.e_corr, delta=1e-12)
        self.assertLessEqual(errs['normal'], errs['loose'] + 1e-10)
        self.assertLessEqual(errs['tight'], errs['normal'] + 1e-10)
        self.assertLessEqual(errs['verytight'], errs['tight'] + 1e-10)
        self.assertLess(errs['verytight'], errs['loose'])

        m_osv_default = kdOSVMP2(self.kmf, self.lo, kmesh=self.kmesh).run()
        osv_errs = {}
        osv_e = {}
        for tier in ('loose', 'normal', 'tight', 'verytight'):
            m_osv = kdOSVMP2(self.kmf, self.lo, kmesh=self.kmesh).set_thresholds(tier)
            m_osv.kernel()
            self.assertTrue(m_osv.converged)
            osv_e[tier] = m_osv.e_corr
            osv_errs[tier] = abs(m_osv.e_corr - self.e_kmp2)

        self.assertAlmostEqual(osv_e['normal'], m_osv_default.e_corr, delta=1e-12)
        self.assertLessEqual(osv_errs['normal'], osv_errs['loose'] + 1e-10)
        self.assertLessEqual(osv_errs['tight'], osv_errs['normal'] + 1e-10)
        self.assertLessEqual(osv_errs['verytight'], osv_errs['tight'] + 1e-10)
        self.assertLess(osv_errs['verytight'], osv_errs['loose'])

        with self.assertRaises(ValueError):
            KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh).set_thresholds('ultra')
        with self.assertRaises(ValueError):
            kdOSVMP2(self.kmf, self.lo, kmesh=self.kmesh).set_thresholds('ultra')


if __name__ == '__main__':
    unittest.main()
