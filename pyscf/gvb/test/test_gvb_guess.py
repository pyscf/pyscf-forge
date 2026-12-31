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
from pyscf.gvb import GVB, estimate_npair
from pyscf.gvb.guess import build_rhf_guess, build_uno_guess


class KnownValues(unittest.TestCase):

    def test_estimate_npair(self):
        h2 = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        self.assertEqual(estimate_npair(h2), 1)
        h4 = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                   basis='sto-3g', verbose=0)
        self.assertEqual(estimate_npair(h4), 2)
        n2 = gto.M(atom='N 0 0 0; N 0 0 1.1', basis='6-31g', verbose=0)
        self.assertEqual(estimate_npair(n2), 3)
        oh = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g',
                   spin=1, verbose=0)
        self.assertEqual(estimate_npair(oh), 1)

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


if __name__ == '__main__':
    print('Full Tests for GVB guess')
    unittest.main()
