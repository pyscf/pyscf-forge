#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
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

import unittest

import numpy
from pyscf import gto
from pyscf import scf
from pyscf.gvb import GVB
from pyscf.gvb.guess import build_rhf_guess, build_uno_guess
from pyscf.gvb.pp import PairCISolver, _energy_and_grad


def _symmetrize_eri(eri):
    out = numpy.zeros_like(eri)
    for perm in ((0, 1, 2, 3), (1, 0, 2, 3), (0, 1, 3, 2),
                 (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 0, 1),
                 (2, 3, 1, 0), (3, 2, 1, 0)):
        out += eri.transpose(perm)
    return out / 8.0


class KnownValues(unittest.TestCase):

    def test_pair_ci_energy_and_grad(self):
        rng = numpy.random.default_rng(1)
        for npair, nopen in ((3, 0), (2, 1)):
            ncas = 2 * npair + nopen
            hdiag = rng.normal(size=ncas)
            eri = _symmetrize_eri(rng.normal(size=(ncas, ncas, ncas, ncas)))
            J = numpy.einsum('iijj->ij', eri)
            K = numpy.einsum('ijji->ij', eri)
            theta = rng.uniform(0.1, 1.4, size=npair)
            e0, g0 = _energy_and_grad(theta, hdiag, J, K, npair, nopen)
            eps = 1e-6
            for k in range(npair):
                tp = theta.copy()
                tm = theta.copy()
                tp[k] += eps
                tm[k] -= eps
                ep = _energy_and_grad(tp, hdiag, J, K, npair, nopen)[0]
                em = _energy_and_grad(tm, hdiag, J, K, npair, nopen)[0]
                self.assertAlmostEqual((ep - em) / (2 * eps), g0[k], 6)

    def test_pair_rdm_energy(self):
        rng = numpy.random.default_rng(2)
        for npair, nopen in ((2, 0), (2, 1)):
            ncas = 2 * npair + nopen
            h1 = rng.normal(size=(ncas, ncas))
            h1 = h1 + h1.T
            eri = _symmetrize_eri(rng.normal(size=(ncas, ncas, ncas, ncas)))
            ci = numpy.array([[numpy.sqrt(0.9), numpy.sqrt(0.1)],
                              [numpy.sqrt(0.8), numpy.sqrt(0.2)]])
            solver = PairCISolver()
            solver.npair = npair
            solver.nopen = nopen
            rdm1, rdm2 = solver.make_rdm12(ci)
            e_rdm = numpy.einsum('pq,qp', h1, rdm1)
            e_rdm += 0.5 * numpy.einsum('pqrs,pqrs', eri, rdm2)
            theta = numpy.arctan2(ci[:, 1], ci[:, 0])
            J = numpy.einsum('iijj->ij', eri)
            K = numpy.einsum('ijji->ij', eri)
            e_ci = _energy_and_grad(
                theta, numpy.diag(h1), J, K, npair, nopen)[0]
            self.assertAlmostEqual(e_rdm, e_ci, 10)

    def test_pair_by_pair_solver(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                    basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        mc = GVB(mf, npair=2, ci_solver='pair')
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -2.150756692612, 7)
        self.assertAlmostEqual(numpy.linalg.norm(mc.ci[0]), 1.0, 10)
        self.assertAlmostEqual(numpy.linalg.norm(mc.ci[1]), 1.0, 10)

        mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g',
                    spin=1, verbose=0)
        mf = scf.ROHF(mol).run()
        mc = GVB(mf, ncore=3, npair=1, nopen=1, ci_solver='pair')
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -74.362326245632, 7)

    def test_h2(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz', verbose=0)
        mf = scf.RHF(mol).run()
        mc = GVB(mf, ncore=0, npair=1)
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -1.14687433404521, 7)
        self.assertAlmostEqual(mc.mo_occ.sum(), 2.0, 8)
        self.assertAlmostEqual(numpy.linalg.norm(mc.ci[0]), 1.0, 10)

    def test_h4_df(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                    basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        mc = GVB(mf, ncore=0, npair=2)
        mc.verbose = 0
        e_exact = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertEqual(mc.guess_info['scheme'], 'rhf')
        self.assertAlmostEqual(e_exact, -2.150756692623, 7)

        mcd = GVB(mf, ncore=0, npair=2).density_fit()
        mcd.verbose = 0
        e_df = mcd.kernel()
        self.assertTrue(mcd.converged)
        self.assertAlmostEqual(e_df, e_exact, 3)

    def test_h4_canonical_guess(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                    basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        mc = GVB(mf, ncore=0, npair=2, init_guess='canonical')
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -2.12912555261, 7)

    def test_rhf_guess(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                    basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        mo, info = build_rhf_guess(mol, mf, ncore=0, npair=2, localize='pm')
        self.assertEqual(info['scheme'], 'rhf')
        self.assertEqual(len(info['pairs']), 2)
        self.assertEqual(info['tdm'].shape, (2, 2))
        S = mol.intor('int1e_ovlp')
        err = numpy.linalg.norm(mo.T @ S @ mo - numpy.eye(mo.shape[1]))
        self.assertAlmostEqual(err, 0.0, 8)
        for loc in ('boys', 'pm', None):
            mc = GVB(mf, ncore=0, npair=2, init_guess='auto', localize=loc)
            mc.verbose = 0
            e = mc.kernel()
            self.assertTrue(mc.converged)
            self.assertLess(e, mf.e_tot)

    def test_h4_uno_guess(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                    basis='sto-3g', verbose=0)
        uhf = scf.UHF(mol).run()
        mo, info = build_uno_guess(mol, uhf, ncore=0, npair=2)
        self.assertEqual(info['scheme'], 'uno')
        self.assertEqual(len(info['pairs']), 2)
        S = mol.intor('int1e_ovlp')
        err = numpy.linalg.norm(mo.T @ S @ mo - numpy.eye(mo.shape[1]))
        self.assertAlmostEqual(err, 0.0, 8)
        mc = GVB(uhf, ncore=0, npair=2, init_guess='loc')
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertEqual(mc.guess_info['scheme'], 'uno')
        self.assertAlmostEqual(e, -2.150756692612, 7)
        uno_occ = mc.guess_info['uno_occ']
        self.assertTrue(numpy.all(numpy.diff(uno_occ) <= 1e-8))

    def test_uhf_reference_auto(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                    basis='sto-3g', verbose=0)
        uhf = scf.UHF(mol).run()
        mc = GVB(uhf, ncore=0, npair=2)
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertEqual(mc.guess_info['scheme'], 'uno')
        self.assertAlmostEqual(e, -2.150756692612, 7)

    def test_oh_uno_guess(self):
        mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g',
                    spin=1, verbose=0)
        uhf = scf.UHF(mol).run()
        mc = GVB(uhf, ncore=3, npair=1, nopen=1)
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertEqual(mc.guess_info['scheme'], 'uno')
        self.assertAlmostEqual(e, -74.3831152549, delta=1e-5)
        self.assertAlmostEqual(mc.mo_occ.sum(), 9.0, 8)

    def test_n2(self):
        mol = gto.M(atom='N 0 0 0; N 0 0 1.1', basis='6-31g', verbose=0)
        mf = scf.RHF(mol).run()
        mc = GVB(mf, ncore=4, npair=3)
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -108.951297090503, 6)
        self.assertAlmostEqual(mc.mo_occ.sum(), 14.0, 8)

    def test_h2_triplet(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 2.0', basis='sto-3g',
                    spin=2, verbose=0)
        mf = scf.ROHF(mol).run()
        mc = GVB(mf, ncore=0, npair=0, nopen=2)
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -0.924537319202, 8)
        self.assertAlmostEqual(mc.mo_occ.sum(), 2.0, 8)

    def test_oh_open_shell(self):
        mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g',
                    spin=1, verbose=0)
        mf = scf.ROHF(mol).run()
        mc = GVB(mf, ncore=3, npair=1, nopen=1)
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -74.362326245632, 7)
        self.assertAlmostEqual(mc.mo_occ.sum(), 9.0, 8)

    def test_oh_open_shell_multi_pair(self):
        mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='6-31g',
                    spin=1, verbose=0)
        mf = scf.ROHF(mol).run()
        mc = GVB(mf, ncore=2, npair=2)
        mc.verbose = 0
        mc.max_cycle = 60
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -75.386179187913, 6)
        self.assertAlmostEqual(mc.mo_occ.sum(), 9.0, 8)


if __name__ == '__main__':
    print('Full Tests for GVB')
    unittest.main()
