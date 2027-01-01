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

from pyscf import gto, mcscf, scf
from pyscf.gvb import GVB
from pyscf.gvb.df import DensityFitting
from pyscf.gvb.eris import ElectronRepulsionIntegrals


class SolverTests(unittest.TestCase):

    def test_gvb1_matches_casscf22(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz', verbose=0)
        mf = scf.RHF(mol).run()
        cas = mcscf.CASSCF(mf, 2, 2)
        cas.conv_tol = 1e-11
        cas.conv_tol_grad = 1e-7
        e_cas = cas.kernel()[0]
        gvb = GVB(mf, npair=1, init_guess='canonical')
        gvb.verbose = 0
        gvb.conv_tol = 1e-11
        gvb.conv_tol_grad = 1e-7
        e_gvb = gvb.kernel()
        self.assertTrue(gvb.converged)
        self.assertAlmostEqual(e_gvb, e_cas, 7)

    def test_coupled_aughess_and_lbfgs(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 2.0', basis='6-31g', verbose=0)
        mf = scf.RHF(mol).run()
        g1 = GVB(mf, npair=1, init_guess='canonical')
        g1.verbose = 0
        e1 = g1.coupled_aughess()
        self.assertTrue(g1.converged)
        g2 = GVB(mf, npair=1, init_guess='canonical')
        g2.verbose = 0
        e2 = g2.lbfgs()
        self.assertTrue(g2.converged)
        self.assertAlmostEqual(e1, e2, 7)

    def test_ci_solver_variants(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1.0', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        energies = []
        for solver in ('lbfgs', 'pair'):
            gvb = GVB(mf, npair=1)
            gvb.verbose = 0
            gvb.ci_solver = solver
            energies.append(gvb.kernel())
            self.assertTrue(gvb.converged)
        self.assertAlmostEqual(energies[0], energies[1], 8)

    def test_exact_and_df_engines(self):
        mol = gto.M(atom='O 0 0 0; H 0 0 0.97; H 0 0.97 0',
                    basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        gvb = GVB(mf, npair=1)
        eri = gvb.ao2mo(gvb.mo_coeff)
        self.assertIsInstance(eri, ElectronRepulsionIntegrals)
        mf_df = scf.RHF(mol).density_fit().run()
        gvb_df = GVB(mf_df, npair=1)
        eri_df = gvb_df.ao2mo(gvb_df.mo_coeff)
        self.assertIsInstance(eri_df, DensityFitting)

    def test_frozen_core(self):
        mol = gto.M(atom='O 0 0 0; H 0 0 0.97; H 0 0.97 0',
                    basis='6-31g', verbose=0)
        mf = scf.RHF(mol).run()
        gvb = GVB(mf, npair=2, frozen=1)
        gvb.verbose = 0
        e = gvb.kernel()
        self.assertTrue(gvb.converged)
        self.assertLess(e, mf.e_tot)


if __name__ == '__main__':
    print('Full Tests for GVB solver')
    unittest.main()
