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

import copy
import unittest
import tempfile
import numpy as np
from pyscf import lib, gto, scf
from pyscf.mcscf.las import lasscf_rdm, _DFLASCI
from pyscf.mcscf.las.lasscf import LASSCF as LASSCFRef
from pyscf.mcscf.las.lasscf_rdm import LASSCF as LASSCFTest
from pyscf.mcpdft.laspdft import get_mcpdft_child_class

def setUpModule():
    global mol, mf, mo_loc
    xyz = '''H 0.0 0.0 0.0
             H 1.0 0.0 0.0
             H 0.2 3.9 0.1
             H 1.159166 4.1 -0.1'''
    mol = gto.M (atom = xyz, basis = '6-31g', output='/dev/null',
        verbose=lib.logger.INFO)
    mf = scf.RHF (mol).run ()
    mo_loc = LASSCFRef (mf, (2,2), (2,2), spin_sub=(1,1)).localize_init_guess (((0,1),(2,3)),
                                                                              mf.mo_coeff)

def tearDownModule():
    global mol, mf, mo_loc
    mol.stdout.close ()
    del mol, mf, mo_loc

def _make_las ():
    # New objects for each test, so that no test starts from another test's CI vectors
    las_ref = LASSCFRef (mf, (2,2), (2,2), spin_sub=(1,1))
    las_ref.chkfile = tempfile.NamedTemporaryFile ().name
    las_test = LASSCFTest (mf, (2,2), (2,2), spin_sub=(1,1))
    las_test.chkfile = tempfile.NamedTemporaryFile ().name
    return las_ref, las_test

class KnownValues(unittest.TestCase):
    def test_factory (self):
        self.assertIsInstance (LASSCFTest (mol, (2,2), (2,2)), lasscf_rdm.LASSCFNoSymm)
        las_df = LASSCFTest (scf.RHF (mol).density_fit (), (2,2), (2,2))
        self.assertIsInstance (las_df, lasscf_rdm.LASSCFNoSymm)
        self.assertIsInstance (las_df, _DFLASCI)

    def test_etot (self):
        las_ref, las_test = _make_las ()
        las_ref.ah_level_shift = 1e-8
        las_ref.max_cycle_macro = 50
        las_ref.kernel ()
        self.assertTrue (las_ref.converged)
        las_test.kernel ()
        self.assertTrue (las_test.converged)
        self.assertAlmostEqual (las_test.e_tot, las_ref.e_tot, 6)

    def test_grad_prec_hess_vs_lasscf (self):
        las_ref, las_test = _make_las ()
        las_ref.ah_level_shift = 1e-8
        las_ref.max_cycle_macro = 10
        las_ref.kernel (mo_loc, None)
        self.assertTrue (las_ref.converged)
        ugg_ref = las_ref.get_ugg ()
        hop_ref = las_ref.get_hop (ugg=ugg_ref)
        las_test.casdm1frs = las_ref.states_make_casdm1s_sub ()
        las_test.casdm2fr = las_ref.states_make_casdm2_sub ()
        las_test.mo_coeff = las_ref.mo_coeff
        ugg_test = las_test.get_ugg ()
        hop_test = las_test.get_hop (ugg=ugg_test)
        with self.subTest (fn = 'grad'):
            g_test = hop_test.get_grad ()
            g_ref = hop_ref.get_grad ()[:g_test.size]
            self.assertAlmostEqual (lib.fp (g_test), lib.fp (g_ref), 6)
        with self.subTest (fn = 'prec'):
            np.random.seed (0)
            x_test = np.random.rand (ugg_test.nvar_tot)
            x_ref = np.zeros (ugg_ref.nvar_tot)
            x_ref[:ugg_ref.nvar_orb] = x_test[:]
            prec_test = hop_test.get_prec ()(x_test)
            prec_ref = hop_ref.get_prec ()(x_ref)[:prec_test.size]
            self.assertAlmostEqual (lib.fp (prec_test), lib.fp (prec_ref), 6)
        with self.subTest (fn = 'hx'):
            hx_test = hop_test._matvec (x_test)
            hx_ref = hop_ref._matvec (x_ref)[:hx_test.size]
            self.assertAlmostEqual (lib.fp (hx_test), lib.fp (hx_ref), 6)

    def test_laspdft (self):
        # The PDFT energy isn't variational, so the two LASSCF calculations must be converged
        # tightly to agree to 6 places
        las_ref, las_test = _make_las ()
        las_ref.ah_level_shift = 1e-8
        las_ref.max_cycle_macro = 50
        las_ref.conv_tol_grad = 1e-7
        las_ref.kernel ()
        self.assertTrue (las_ref.converged)
        pdft_ref = get_mcpdft_child_class (las_ref, 'tPBE', grids_level=1)
        e_ref = pdft_ref.compute_pdft_energy_ ()
        with self.subTest ('same wave function as the CI-based reference'):
            las_test.mo_coeff = las_ref.mo_coeff
            las_test.casdm1frs = las_ref.states_make_casdm1s_sub ()
            las_test.casdm2fr = las_ref.states_make_casdm2_sub ()
            e_test = get_mcpdft_child_class (las_test, 'tPBE',
                                             grids_level=1).compute_pdft_energy_ ()
            for x_test, x_ref in zip (e_test, e_ref):
                self.assertAlmostEqual (np.ravel (x_test)[0], np.ravel (x_ref)[0], 10)
        with self.subTest ('LAS-PDFT kernel'):
            pdft_test = get_mcpdft_child_class (_make_las ()[1], 'tPBE', grids_level=1)
            pdft_test.conv_tol_grad = 1e-7
            e_tot, e_ot = pdft_test.kernel ()[:2]
            self.assertTrue (pdft_test.converged)
            self.assertAlmostEqual (pdft_test.e_mcscf[0], las_ref.e_tot, 6)
            self.assertAlmostEqual (e_tot, e_ref[0], 6)
            self.assertAlmostEqual (e_ot, e_ref[1], 6)

    def test_kernel_ci0 (self):
        las_test = _make_las ()[1]
        with self.assertRaises (ValueError):
            las_test.kernel (mo_loc, ci0=[[np.ones (1)], [np.ones (1)]])

    def test_kernel_restarts_from_stored_rdms (self):
        # With no guess RDMs, the kernel starts from the RDMs of the previous kernel. A single
        # macrocycle with a single RDM-JK cycle is then already converged; from the initial guess
        # it is not.
        las_test = _make_las ()[1]
        las_test.conv_tol_grad = 1e-6
        las_test.kernel (mo_loc)
        self.assertTrue (las_test.converged)
        e_ref = las_test.e_tot
        casdm1frs_ref = [dm.copy () for dm in las_test.casdm1frs]
        held = las_test.casdm1frs # e.g., kept by a caller between kernels
        las_test.max_cycle_macro = las_test.max_cycle_rdmjk = 1
        las_test.kernel ()
        self.assertTrue (las_test.converged)
        self.assertAlmostEqual (las_test.e_tot, e_ref, 9)
        with self.subTest ('stored RDMs are not modified in place'):
            for dm, ref in zip (held, casdm1frs_ref):
                self.assertAlmostEqual (np.abs (dm - ref).max (), 0, 14)


if __name__ == "__main__":
    print("Full Tests for LASSCF RDM module functions")
    unittest.main()

