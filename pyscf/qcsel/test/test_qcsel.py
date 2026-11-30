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

import unittest

import numpy

from pyscf import ao2mo, gto, scf
from pyscf.fci import direct_spin1
from pyscf.qcsel import SelectedCI, kernel, make_rdm1


def setUpModule():
    global mol, mf, h1e, eri, norb, nelec, e_ref, ci_ref
    mol = gto.M(atom='O 0 0 0; H 0.757 0.587 0; H -0.757 0.587 0',
                basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    C = mf.mo_coeff
    h1e = C.T.dot(mf.get_hcore()).dot(C)
    eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])
    norb, nelec = C.shape[1], mol.nelectron
    e_ref, ci_ref = direct_spin1.kernel(h1e, eri, norb, nelec)


def tearDownModule():
    global mol, mf, h1e, eri, e_ref, ci_ref
    del mol, mf, h1e, eri, e_ref, ci_ref


class KnownValues(unittest.TestCase):

    def test_kernel(self):
        e, ci = kernel(h1e, eri, norb, nelec)
        self.assertAlmostEqual(e, e_ref, 8)
        self.assertAlmostEqual(numpy.linalg.norm(ci), 1.0, 6)

    def test_e_ref(self):
        solver = SelectedCI(h1e, eri, nelec)
        e, ci, info = solver.kernel(e_ref=e_ref, tol=1e-8)
        self.assertTrue(info['converged'])
        self.assertAlmostEqual(e, e_ref, 8)

    def test_weights(self):
        for weight in ('pt2', 'res', 'gain'):
            e, ci = kernel(h1e, eri, norb, nelec, weight=weight, max_iter=20)
            self.assertAlmostEqual(e, e_ref, 3)

    def test_rdm1(self):
        rdm = make_rdm1(ci_ref, norb, nelec)
        rdm_ref = direct_spin1.make_rdm1(ci_ref, norb, nelec)
        self.assertAlmostEqual(numpy.trace(rdm), nelec, 8)
        self.assertAlmostEqual(abs(rdm - rdm_ref).max(), 0.0, 8)


if __name__ == '__main__':
    print('Full CI energy of H2O/STO-3G:', e_ref)
    unittest.main()
