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
# Author: Shreya Verma <shreyav@uchicago.edu>

# The following tests are broken down into a couple of different categories.
#   1. Check accuracy of LASSCF analytical gradients with single fragment to CASSCF gradients for a diatomic molecule.
#   2. Check the implemmentation as scanner object.

import unittest

from pyscf import scf, gto, df, lib
from pyscf import mcscf
from pyscf.mcscf.las.lasscf import LASSCF
import numpy as np


def diatomic(atom1, atom2, r, basis, ncas, nelecas, charge=None, spin=None, cas_irrep=None, density_fit=False):
    """Used for checking diatomic systems to see if the Lagrange Multipliers are working properly."""
    global mols
    xyz = '{:s} 0.0 0.0 0.0; {:s} {:.3f} 0.0 0.0'.format(atom1, atom2, r)
    mol = gto.M(atom=xyz, basis=basis, charge=charge, spin=spin, verbose=0, output='/dev/null')
    mols.append(mol)
    mf = scf.RHF(mol)

    mc = mcscf.CASSCF(mf.run(), ncas, nelecas)
    if spin is None:
        spin = mol.nelectron % 2

    ss = spin * (spin + 2) * 0.25
    mo = mc.mo_coeff
    mc.fix_spin_(ss=ss)

    mc_grad = mc.run(mo).nuc_grad_method()

    las = LASSCF (mf,(2,),(2,), spin_sub=(1))
    frag_atom_list = [list (range (2))]
    mo_coeff = las.localize_init_guess (frag_atom_list, mf.mo_coeff)
    las.kernel (mo_coeff)
    las_grad = las.nuc_grad_method()

    return mc_grad,las_grad


def setUpModule():
    global mols
    mols = []


def tearDownModule():
    global mols, diatomic
    [m.stdout.close() for m in mols]
    del mols, diatomic


class KnownValues(unittest.TestCase):

    def test_grad_h2_sto3g(self):
        mc_grad,las_grad = diatomic('H', 'H', 1.0, 'sto-3g', 2, 2)

        de_las = las_grad.kernel()
        de_cas = mc_grad.kernel()

        self.assertAlmostEqual (lib.fp (de_cas), lib.fp (de_las), 6)

    def test_grad_scanner(self):
        # Tests and Scanner capabilities
        mc_grad1, las_grad1 = diatomic('H', 'H', 1.0, 'sto-3g', 2, 2)
        mol1 = mc_grad1.base.mol
        mc_grad2, las_grad2 = diatomic('H', 'H', 1.0, 'sto-3g', 2, 2)
        las_grad2 = las_grad2.as_scanner()
        de1 = las_grad1.kernel()
        e1 = las_grad1.base.e_states[0]
        e2, de2 = las_grad2(mol1)
        self.assertAlmostEqual(e1, e2, 6)
        self.assertAlmostEqual(lib.fp(de1), lib.fp(de2), 6)

    def test_grad_x2c(self):
        # LAS gradients get the h1e derivatives from the mean field, as do CASSCF gradients
        mol = gto.M (atom='H 0 0 0; F 0 0 1.1', basis='sto-3g', verbose=0, output='/dev/null')
        mols.append (mol)
        mf = scf.RHF (mol).x2c ().run ()
        mc = mcscf.CASSCF (mf, 2, 2).set (conv_tol=1e-10).run ()
        las = LASSCF (mf, (2,), (2,), spin_sub=(1,)).set (conv_tol_grad=1e-7)
        las.kernel (las.sort_mo ([5,6], mf.mo_coeff))
        de_cas = mc.nuc_grad_method ().kernel ()
        de_las = las.nuc_grad_method ().kernel ()
        self.assertAlmostEqual (abs (de_las - de_cas).max (), 0, 6)
        de_nr = mcscf.CASSCF (scf.RHF (mol).run (), 2, 2).run ().nuc_grad_method ().kernel ()
        self.assertGreater (abs (de_cas - de_nr).max (), 1e-5) # X2C is not a no-op here

    def test_grad_ci_kwarg(self):
        # The ci argument of kernel is used in place of las.ci
        mc_grad, las_grad = diatomic('H', 'H', 1.0, 'sto-3g', 2, 2)
        las = las_grad.base
        ci0 = las.ci
        ci1 = [[c + 0.1 for c in ci_i] for ci_i in ci0]
        ci1 = [[c / np.linalg.norm (c) for c in ci_i] for ci_i in ci1]
        de0 = las_grad.kernel()
        de1 = las_grad.kernel(ci=ci1)
        self.assertGreater (abs (de1 - de0).max (), 1e-4)
        las.ci = ci1
        de1_ref = las_grad.kernel()
        las.ci = ci0
        self.assertAlmostEqual (abs (de1 - de1_ref).max (), 0, 12)

    def test_lasscf_rdm_unsupported(self):
        from pyscf.mcscf.las import lasscf_rdm
        mol = gto.M (atom='H 0 0 0; H 1 0 0', basis='sto-3g', verbose=0, output='/dev/null')
        mols.append (mol)
        las = lasscf_rdm.LASSCF (scf.RHF (mol), (2,), (2,))
        with self.assertRaises (NotImplementedError):
            las.nuc_grad_method ()


if __name__ == "__main__":
    print("Full Tests for LASSCF gradients")
    unittest.main()
