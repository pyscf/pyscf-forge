#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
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
# Author: Fang Sun <fts@ucla.edu>
#

import unittest
import numpy
from pyscf import gto, scf, dft, lib
from pyscf import mkdiis

HEXATRIENE = '''C 0.000 0.000 0.000; C 1.340 0.000 0.000; C 2.090 1.260 0.000; C 3.430 1.260 0.000
C 4.180 2.520 0.000; C 5.520 2.520 0.000; H -0.550 -0.940 0.000; H -0.580 0.920 0.000
H 1.890 -0.940 0.000; H 1.540 2.200 0.000; H 3.980 0.320 0.000; H 3.630 3.460 0.000
H 6.070 3.460 0.000; H 6.100 1.600 0.000'''
WATER = 'O 0 0 0.117; H 0 0.757 -0.467; H 0 -0.757 -0.467'


def setUpModule():
    global mol_water, mol_triene, mol_o2
    mol_water = gto.M(atom=WATER, basis='6-31g*', verbose=0)
    mol_triene = gto.M(atom=HEXATRIENE, basis='6-31g', verbose=0)
    mol_o2 = gto.M(atom='O 0 0 0; O 0 0 1.21', basis='6-31g', spin=2, verbose=0)


def tearDownModule():
    global mol_water, mol_triene, mol_o2
    del mol_water, mol_triene, mol_o2


class KnownValues(unittest.TestCase):
    def test_model_off_reproduces_cdiis(self):
        ref = dft.RKS(mol_triene, xc='b3lyp').run()
        mf = mkdiis.mkdiis(dft.RKS(mol_triene, xc='b3lyp'), model=None).run()
        self.assertEqual(mf.cycles, ref.cycles)
        self.assertAlmostEqual(mf.e_tot, ref.e_tot, 10)

    def test_mkcdiis_extrapolation(self):
        rng = numpy.random.default_rng(1)
        n = 6
        s = numpy.eye(n)

        def sym():
            a = rng.standard_normal((n, n))
            return a + a.T

        ref, new, same = scf.diis.CDIIS(), mkdiis.MKCDIIS(), mkdiis.MKCDIIS()
        for _ in range(5):
            f, d = sym(), sym()
            self.assertAlmostEqual(abs(new.update(s, d, f) - ref.update(s, d, f)).max(), 0, 12)
            # with D_i = F_i the extrapolated density is the extrapolated Fock matrix
            fbar = same.update(s, f.copy(), f)
            self.assertAlmostEqual(abs(same.dm_extrapolated - fbar).max(), 0, 12)

    def test_rks(self):
        ref = dft.RKS(mol_triene, xc='b3lyp').run()
        mf = mkdiis.mkdiis(dft.RKS(mol_triene, xc='b3lyp')).run()
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(mf.e_tot, ref.e_tot, 8)
        self.assertLess(mf.cycles, ref.cycles)

    def test_rhf_models(self):
        ref = scf.RHF(mol_water).run()
        for model in ('s', 'spd', 'jfit'):
            mf = mkdiis.mkdiis(scf.RHF(mol_water), model=model).run()
            self.assertAlmostEqual(mf.e_tot, ref.e_tot, 9)

    def test_uks_delayed_start(self):
        ref = dft.UKS(mol_o2, xc='b3lyp').run()
        mf = mkdiis.mkdiis(dft.UKS(mol_o2, xc='b3lyp')).run()
        self.assertEqual(mf._mk_on_grad(), 0.05)
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(mf.e_tot, ref.e_tot, 7)
        mf = mkdiis.mkdiis(dft.UKS(mol_o2, xc='b3lyp'), on_grad=None).run()
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(mf.e_tot, ref.e_tot, 7)
        self.assertIsNone(mkdiis.mkdiis(dft.RKS(mol_water))._mk_on_grad())

    def test_cg_matches_woodbury(self):
        a = mkdiis.mkdiis(dft.RKS(mol_triene, xc='b3lyp'), solver='woodbury').run()
        b = mkdiis.mkdiis(dft.RKS(mol_triene, xc='b3lyp'), solver='cg')
        b.mk_cg_tol = 1e-10
        b.run()
        self.assertEqual(a.cycles, b.cycles)
        self.assertAlmostEqual(a.e_tot, b.e_tot, 9)

    def test_density_fit_and_pcm(self):
        ref = dft.RKS(mol_water, xc='pbe').density_fit().PCM().run()
        mf = mkdiis.mkdiis(dft.RKS(mol_water, xc='pbe').density_fit().PCM()).run()
        self.assertAlmostEqual(mf.e_tot, ref.e_tot, 8)
        mf = mkdiis.mkdiis(dft.RKS(mol_water, xc='pbe')).density_fit().run()
        self.assertAlmostEqual(mf.e_tot, dft.RKS(mol_water, xc='pbe').density_fit().run().e_tot, 8)

    def test_symmetry(self):
        mol = gto.M(atom=WATER, basis='6-31g*', symmetry=True, verbose=0)
        ref = scf.RHF(mol).run()
        mf = mkdiis.mkdiis(scf.RHF(mol)).run()
        self.assertAlmostEqual(mf.e_tot, ref.e_tot, 9)
        self.assertEqual(mf.get_irrep_nelec(), ref.get_irrep_nelec())

    def test_scanner(self):
        scan = mkdiis.mkdiis(scf.RHF(mol_water)).as_scanner()
        ref = scf.RHF(mol_water).as_scanner()
        for z in (0.117, 0.13):
            geom = WATER.replace('0.117', str(z))
            self.assertAlmostEqual(scan(geom), ref(geom), 9)

    def test_undo_and_rewrap(self):
        mf = mkdiis.mkdiis(dft.RKS(mol_water))
        self.assertIs(mkdiis.mkdiis(mf, max_rot=0.2), mf)
        self.assertEqual(mf.mk_max_rot, 0.2)
        plain = mf.undo_mkdiis()
        self.assertEqual(plain.__class__, dft.rks.RKS)
        self.assertFalse(hasattr(plain, 'mk_model'))

        df_mf = mkdiis.mkdiis(dft.RKS(mol_water, xc='pbe')).density_fit().undo_mkdiis()
        self.assertTrue(hasattr(df_mf, 'with_df'))
        self.assertFalse(hasattr(df_mf, 'mk_model'))
        self.assertAlmostEqual(df_mf.run().e_tot, dft.RKS(mol_water, xc='pbe').density_fit().run().e_tot, 9)

    def test_unsupported(self):
        mol = gto.M(atom='O 0 0 0; O 0 0 1.21', basis='6-31g', spin=2, verbose=0)
        with self.assertRaises(NotImplementedError):
            mkdiis.mkdiis(scf.ROHF(mol))
        mf = mkdiis.mkdiis(scf.addons.smearing_(scf.RHF(mol_water), sigma=0.01))
        with self.assertRaises(NotImplementedError):
            mf.kernel()


if __name__ == '__main__':
    print('Full Tests for MK-DIIS')
    unittest.main()
