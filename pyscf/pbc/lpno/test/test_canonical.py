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

"""Canonical k-point exports of local MP2 amplitudes against PySCF KMP2.

He on a [1,1,3] mesh has three cells along one axis, so a sign error in the
Bloch phases would show up. With full domains the local amplitudes are the
canonical MP2 amplitudes, and the exports must equal KMP2 element by element.
At production thresholds the exports are not canonical. Their energy must
equal the local method's own energy for the pairs that carry amplitudes, and
their density must be the one that the local functional implies.
"""
import unittest
import numpy as np
from pyscf.pbc import gto, scf, mp as pbcmp, cc as pbccc
from pyscf.pbc.mp import kmp2
from pyscf.pbc.lpno import KPNOMP2, kdOSVMP2, make_lo_kpipek
from pyscf.pbc.lpno.kpair_domain import sum_periodic_pair_energy
from pyscf.pbc.lpno.kpts2supcell import make_translation_symmetric_lo

PRECISION = 1e-10


def pair_energy(m, tier):
    '''Energy per cell of a pair tier, from the energies the local method logged.'''
    if tier not in m._e_pair_ss:
        return 0.0
    return (sum_periodic_pair_energy(m._e_pair_ss[tier], m.nlo_per_cell)
            + sum_periodic_pair_energy(m._e_pair_os[tier], m.nlo_per_cell))


def tr_fock_density(mo_energy, dm, nocc):
    '''Tr(F D) per cell over the correlation part of the k-point densities.'''
    tr = 0
    for e, d in zip(mo_energy, dm):
        d = d.copy()
        d[:nocc, :nocc] -= 2 * np.eye(nocc)
        tr += np.einsum('p,pp->', e, d).real
    return tr / len(dm)


def energy_from_t2(kmp, t2):
    '''MP2 energy per cell of t2 with KMP2's integrals.

    The integrals are recovered from the converged KMP2 amplitudes,
    (ia|jb) = conj(t2 * D), which is exact for canonical MP2.
    '''
    nkpts, nocc = len(kmp.kpts), kmp.nocc
    mask = kmp2.get_frozen_mask(kmp)
    mo_energy = [e[mask[k]] for k, e in enumerate(kmp.mo_energy)]
    eo = [e[:nocc] for e in mo_energy]
    ev = [e[nocc:] for e in mo_energy]
    kconserv = kmp.khelper.kconserv
    e = 0
    for ki in range(nkpts):
        for kj in range(nkpts):
            for ka in range(nkpts):
                kb = kconserv[ki, ka, kj]
                dij = eo[ki][:, None, None, None] + eo[kj][None, :, None, None]
                oovv = (kmp.t2[ki, kj, ka]
                        * (dij - ev[ka][None, None, :, None] - ev[kb][None, None, None, :])).conj()
                oovv_x = (kmp.t2[ki, kj, kb]
                          * (dij - ev[kb][None, None, :, None] - ev[ka][None, None, None, :])).conj()
                e += 2 * np.einsum('ijab,ijab', t2[ki, kj, ka], oovv)
                e -= np.einsum('ijab,ijba', t2[ki, kj, ka], oovv_x)
    return e.real / nkpts


class CanonicalExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kmesh = [1, 1, 3]
        cell = gto.Cell(atom='He 0 0 0', a=np.eye(3) * 3.0, basis='gth-dzvp',
                        pseudo='gth-pade', verbose=0).build()
        kpts = cell.make_kpts(cls.kmesh)
        cls.kmf = scf.KRHF(cell, kpts).density_fit().run()
        cls.kmp = pbcmp.KMP2(cls.kmf).run()
        cls.lo = make_translation_symmetric_lo(cell, cls.kmf, kpts, cls.kmesh)

    def _full_domain(self, cls):
        if cls is KPNOMP2:
            m = KPNOMP2(self.kmf, self.lo, thresh_pno=None, kmesh=self.kmesh)
            m.thresh_osv = -1
            m.thresh_weakpair = 0
        else:
            m = kdOSVMP2(self.kmf, self.lo, thresh_osv=-1, kmesh=self.kmesh)
        m.keep_pair_data = True
        m.thresh_distpair = 0
        m.thresh_foo = 0
        return m.run()

    def _assert_dm_equal(self, dm, dm_ref):
        self.assertEqual(len(dm), len(dm_ref))
        for d, d_ref in zip(dm, dm_ref):
            np.testing.assert_allclose(d, d_ref, rtol=0, atol=PRECISION)

    def test_full_domain_matches_kmp2(self):
        for cls in (KPNOMP2, kdOSVMP2):
            with self.subTest(cls.__name__):
                m = self._full_domain(cls)
                t2 = m.to_canonical_t2()
                self.assertEqual(t2.shape, self.kmp.t2.shape)
                np.testing.assert_allclose(t2, self.kmp.t2, rtol=0, atol=PRECISION)
                self._assert_dm_equal(m.make_rdm1(), self.kmp.make_rdm1())

    def test_truncated_rdm1_matches_exported_t2(self):
        for m in (KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh),
                  kdOSVMP2(self.kmf, self.lo, kmesh=self.kmesh)):
            with self.subTest(type(m).__name__):
                m.keep_pair_data = True
                m.run()
                t2 = m.to_canonical_t2()
                self._assert_dm_equal(m.make_rdm1(), kmp2.make_rdm1(self.kmp, t2=t2))

    def test_make_fno_follows_kmp2_natural_occupations(self):
        thresh = 1.35e-3
        nocc = self.kmp.nocc
        n_no = np.concatenate([np.linalg.eigvalsh(d[nocc:, nocc:])
                               for d in self.kmp.make_rdm1()])
        m = self._full_domain(KPNOMP2)
        frozen, no_coeff = m.make_fno(thresh=thresh)
        self.assertEqual(len(frozen), np.count_nonzero(n_no <= thresh))
        self.assertEqual(no_coeff.shape, m.mo_coeff.shape)

    def _stress_drivers(self):
        '''KPNOMP2 drivers with a loose weak-pair threshold, so weak pairs exist.'''
        for mode in ('canonical', 'pao'):
            m = KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh)
            m.thresh_weakpair = 1e-4
            m.pbc_osv_mode = mode
            m.keep_pair_data = True
            yield mode, m

    def test_exported_energy_is_strong_plus_weak(self):
        defaults = (('KPNOMP2', KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh)),
                    ('kdOSVMP2', kdOSVMP2(self.kmf, self.lo, kmesh=self.kmesh)))
        for name, m in (*defaults, *self._stress_drivers()):
            with self.subTest(name):
                m.keep_pair_data = True
                m.run()
                e_export = energy_from_t2(self.kmp, m.to_canonical_t2())
                e_amplitudes = m.e_corr - pair_energy(m, 'Dist pair') - pair_energy(m, 'PNO truncation')
                self.assertAlmostEqual(e_export, e_amplitudes, delta=PRECISION)

    def test_weak_pairs_are_in_the_export(self):
        for mode, m in self._stress_drivers():
            with self.subTest(mode):
                m.run()
                self.assertGreater(len(m.pair_data.weak_t2), 0)
                self.assertAlmostEqual(
                    energy_from_t2(self.kmp, m.to_canonical_t2()),
                    pair_energy(m, 'Strong pair') + pair_energy(m, 'Weak pair'),
                    delta=PRECISION)

    def test_rdm1_follows_the_local_functional(self):
        """Tr(F D) equals minus the energy of the pairs that carry amplitudes.

        The density is the derivative of the local Hylleraas functional with
        respect to the Fock matrix. Weak pairs are decoupled from all other
        pairs, so this fails if their occupied block is coupled.
        """
        nocc = self.kmp.nocc
        for mode, m in self._stress_drivers():
            with self.subTest(mode):
                m.thresh_foo = 0
                m.promote_screened_pairs = False
                m.run()
                self.assertGreater(len(m.pair_data.weak_t2), 0)
                tr = 0
                for e, d in zip(self.kmf.mo_energy, m.make_rdm1()):
                    d = d.copy()
                    d[:nocc, :nocc] -= 2 * np.eye(nocc)
                    tr += np.einsum('p,pp->', e, d).real
                e_pairs = pair_energy(m, 'Strong pair') + pair_energy(m, 'Weak pair')
                self.assertAlmostEqual(tr / len(self.kmf.kpts), -e_pairs, delta=PRECISION)

    def test_weak_pairs_enter_the_virtual_density_as_in_kmp2(self):
        nocc = self.kmp.nocc
        for mode, m in self._stress_drivers():
            with self.subTest(mode):
                m.run()
                dm_dense = kmp2.make_rdm1(self.kmp, t2=m.to_canonical_t2())
                for d, d_ref in zip(m.make_rdm1(), dm_dense):
                    np.testing.assert_allclose(d[nocc:, nocc:], d_ref[nocc:, nocc:],
                                               rtol=0, atol=PRECISION)

    def test_seeded_krccsd_converges_to_unseeded_energy(self):
        m = KPNOMP2(self.kmf, self.lo, kmesh=self.kmesh)
        m.keep_pair_data = True
        m.run()
        t2 = m.to_canonical_t2()
        nkpts, nocc, nvir = t2.shape[0], t2.shape[3], t2.shape[5]
        conv_tol = 1e-10
        ref = pbccc.KRCCSD(self.kmf)
        ref.conv_tol = conv_tol
        ref.kernel()
        seeded = pbccc.KRCCSD(self.kmf)
        seeded.conv_tol = conv_tol
        seeded.kernel(t1=np.zeros((nkpts, nocc, nvir), dtype=t2.dtype), t2=t2)
        self.assertTrue(seeded.converged)
        self.assertAlmostEqual(seeded.e_corr, ref.e_corr, delta=10 * conv_tol)


class CanonicalExportLiH(unittest.TestCase):
    """LiH [3,3,3] with frozen Li 1s has weak and distant pairs at loose thresholds."""

    @classmethod
    def setUpClass(cls):
        cls.kmesh = [3, 3, 3]
        cell = gto.Cell()
        cell.atom = 'Li 0 0 0; H 2.042 2.042 2.042'
        cell.a = '0 2.042 2.042; 2.042 0 2.042; 2.042 2.042 0'
        cell.basis = 'sto-3g'
        cell.verbose = 0
        cell.build()
        kpts = cell.make_kpts(cls.kmesh, time_reversal_symmetry=True)
        kmf = scf.KRHF(cell, kpts).density_fit().run()
        cls.lo, cls.frozen = make_lo_kpipek(cell, kmf, kpts, cls.kmesh,
                                             frozen_per_kpt=1)
        cls.kmf = kmf

    def _local(self, **kwargs):
        m = KPNOMP2(self.kmf, self.lo, frozen=self.frozen, kmesh=self.kmesh)
        m.keep_pair_data = True
        for k, v in kwargs.items():
            setattr(m, k, v)
        m.run()
        return m, pbcmp.KMP2(m._kscf, frozen=1).run()

    def test_exported_energy_is_strong_plus_weak(self):
        for mode in ('canonical', 'pao'):
            with self.subTest(mode):
                m, kmp = self._local(thresh_weakpair=1e-3, thresh_distpair=1e-4,
                                     pbc_osv_mode=mode)
                self.assertGreater(len(m.pair_data.weak_t2), 0)
                e_export = energy_from_t2(kmp, m.to_canonical_t2())
                e_amplitudes = (m.e_corr - pair_energy(m, 'Dist pair')
                                - pair_energy(m, 'PNO truncation'))
                self.assertAlmostEqual(e_export, e_amplitudes, delta=PRECISION)

    def test_distant_pairs_follow_the_local_functional(self):
        m, kmp = self._local(thresh_distpair=1e-4)
        self.assertGreater(np.count_nonzero(m.pair_data.mask_dist), 0)
        data = m.pair_data
        self.assertIsNotNone(data.dist_dvv)
        data.weak_t2 = {}
        mask = kmp2.get_frozen_mask(kmp)
        mo_energy = [e[mask[k]] for k, e in enumerate(kmp.mo_energy)]
        tr = tr_fock_density(mo_energy, m.make_rdm1(t2={}), m.nlo_per_cell)
        self.assertAlmostEqual(tr, -pair_energy(m, 'Dist pair'), delta=PRECISION)


if __name__ == '__main__':
    unittest.main()
