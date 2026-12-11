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
from pyscf.tools import molden
from pyscf import gto, scf, lib, mcscf
from pyscf.mcscf.las.lasscf import LASSCF

def setUpModule():
    global mf, las, las2, las_kern, las1
    xyz='''Li 0 0 0,
           H 2 0 0,
           Li 10 0 0,
           H 12 0 0'''
    mol = gto.M (atom=xyz, basis='6-31g', symmetry='C2v', verbose=0, output='/dev/null')
    mf = scf.RHF (mol).run ()
    from pyscf.tools import molden
    mc = mcscf.CASSCF (mf, 4, 4).run ()
    mc.analyze ()

    las = LASSCF (mf, (2,2), (2,2))
    mo = las.localize_init_guess (([0,1],[2,3]), mc.mo_coeff, freeze_cas_spaces=True)
    # Only the automatic dump at the end of the kernel writes this chkfile
    with tempfile.NamedTemporaryFile() as chkfile:
        las.chkfile = chkfile.name
        las.kernel (mo)
        las.chkfile = None
        las1 = LASSCF (mf, (2,2), (2,2))
        las1.load_chk_(chkfile=chkfile.name)
    assert (las.converged)
    las_kern = {'e_tot': las.e_tot, 'e_states': list (las.e_states),
                'converged': las.converged, 'mo_coeff': las.mo_coeff.copy (),
                'ci': [c[0].copy () for c in las.ci]}
    las = las.state_average_(weights=[1,0,0,0,0],
                             charges=[[0,0],[1,-1],[1,-1],[-1,1],[-1,1]],
                             spins=[[0,0],[1,-1],[-1,1],[1,-1],[-1,1]],
                             smults=[[1,1],[2,2],[2,2],[2,2],[2,2]],
                             wfnsyms=[[0,0],[0,0],[0,0],[0,0],[0,0]])
    las.lasci ()
    with tempfile.NamedTemporaryFile() as chkfile:
        las.dump_chk (chkfile=chkfile.name)
        las2 = LASSCF (mf, (2,2), (2,2))
        las2.load_chk_(chkfile=chkfile.name)

def tearDownModule():
    global mf, las, las2, las_kern, las1
    mf.mol.stdout.close ()
    del mf, las, las2, las_kern, las1

class KnownValues(unittest.TestCase):
    def test_config (self):
        self.assertEqual (las.ncore, las2.ncore)
        self.assertEqual (las.nfrags, las2.nfrags)
        self.assertEqual (las.nroots, las2.nroots)
        self.assertListEqual (list(las.ncas_sub), list(las2.ncas_sub))
        self.assertListEqual (las.nelecas_sub.tolist(), las2.nelecas_sub.tolist ())
        self.assertListEqual (list(las.weights), list(las2.weights))

    def test_results (self):
        self.assertEqual (las.e_tot, las2.e_tot)
        self.assertListEqual (list(las.e_states), list(las2.e_states))
        self.assertListEqual (list(las.states_converged), list(las2.states_converged))
        self.assertAlmostEqual (lib.fp (las.mo_coeff), lib.fp (las2.mo_coeff), 9)
        for i in range (2):
            for j in range (las.nroots):
                self.assertAlmostEqual (lib.fp (las.ci[i][j]), lib.fp (las2.ci[i][j]), 9)

    def test_kernel_dump (self):
        # The chkfile written by LASSCF.kernel must hold the final results, not those from
        # before the kernel ran
        self.assertEqual (las_kern['e_tot'], las1.e_tot)
        self.assertListEqual (las_kern['e_states'], list (las1.e_states))
        self.assertTrue (las1.converged)
        self.assertAlmostEqual (lib.fp (las_kern['mo_coeff']), lib.fp (las1.mo_coeff), 9)
        for i in range (2):
            self.assertAlmostEqual (lib.fp (las_kern['ci'][i]), lib.fp (las1.ci[i][0]), 9)

class Ragged (unittest.TestCase):

    def test_dump_before_kernel (self):
        # Before a kernel there are no CI vectors to save, and the chkfile has none to load
        las0 = LASSCF (mf, (2,2), (2,2))
        with tempfile.NamedTemporaryFile() as chkfile:
            las0.dump_chk (chkfile=chkfile.name)
            las1 = LASSCF (mf, (2,2), (2,2))
            las1.load_chk_(chkfile=chkfile.name)
        self.assertIsNone (las1.ci)

    def test_rdm_round_trip (self):
        # RDM-based LASSCF saves its fragment RDMs, one array per fragment, in place of CI
        # vectors. The fragments differ in size, so the arrays can't be stacked.
        from pyscf.mcscf.las import lasscf_rdm
        mol = gto.M (atom='H 0 0 0; H 1.2 0 0; H 0 3 0; H 1.2 3 0; H 2.4 3 0; H 3.6 3 0',
                     basis='sto-3g', verbose=0, output='/dev/null')
        mf_h6 = scf.RHF (mol).run ()
        las0 = lasscf_rdm.LASSCF (mf_h6, (2,4), (2,4))
        mo = las0.localize_init_guess (([0,1],[2,3,4,5]), mf_h6.mo_coeff)
        with tempfile.NamedTemporaryFile() as chkfile:
            las0.chkfile = chkfile.name
            las0.kernel (mo)
            las1 = lasscf_rdm.LASSCF (mf_h6, (2,4), (2,4))
            las1.load_chk_(chkfile=chkfile.name)
        mol.stdout.close ()
        self.assertIsNone (las1.ci)
        self.assertEqual (las1.e_tot, las0.e_tot)
        self.assertAlmostEqual (np.abs (las1.mo_coeff - las0.mo_coeff).max (), 0, 12)
        for key in ('casdm1frs', 'casdm2fr'):
            dm0, dm1 = getattr (las0, key), getattr (las1, key)
            self.assertEqual (len (dm1), 2)
            for i in range (2):
                with self.subTest (key, frag=i):
                    self.assertEqual (dm1[i].shape, dm0[i].shape)
                    self.assertAlmostEqual (np.abs (dm1[i] - dm0[i]).max (), 0, 12)
        with self.subTest ('restart from the loaded RDMs'):
            # Loading must leave the RDM fragment solvers in place. From the loaded RDMs, one
            # macrocycle with one RDM-JK cycle is already converged.
            las1.max_cycle_macro = las1.max_cycle_rdmjk = 1
            las1.kernel ()
            self.assertTrue (las1.converged)
            self.assertAlmostEqual (las1.e_tot, las0.e_tot, 9)

if __name__ == "__main__":
    print("Full Tests for LASSCF chkfile")
    unittest.main()

