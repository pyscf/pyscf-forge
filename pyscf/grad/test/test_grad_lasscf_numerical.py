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

# LASSCF nuclear gradients with two fragments against central finite differences of the energy.
# (test_grad_lasscf.py has only one fragment, where LASSCF is CASSCF.)
# Single-state LASSCF of this H4 converges reliably in STO-3G, not in 6-31G. Stretched geometries
# converge more reliably than near-equilibrium ones.

import unittest
import numpy as np
from pyscf import gto, scf, lib
from pyscf.mcscf.las.lasscf import LASSCF, LASSCFNoSymm, LASSCFSymm

# name: (atoms, coordinates in Angstrom, basis, symmetry, conv_tol_grad, (atom, xyz) components)
SYSTEMS = {
    # Every orbital is active
    'h4': (['H', 'H', 'H', 'H'],
           [[0.0, 0.0,  0.0],
            [0.8, 0.0,  0.0],
            [0.2, 2.6,  0.1],
            [1.0, 2.8, -0.1]],
           'sto-3g', False, 1e-6, [(0,0), (1,1), (2,1), (3,2)]),
    # Inactive (Li 1s), active and virtual orbitals (ncore=2, ncas=4, nvir=6)
    'lih2': (['Li', 'H', 'Li', 'H'],
             [[0.0, 0.0,  0.0],
              [2.6, 0.1,  0.0],
              [0.3, 3.6,  0.2],
              [2.8, 4.0, -0.2]],
             'sto-3g', False, 1e-7, [(0,0), (1,1), (2,1), (3,2)]),
    # Planar, Cs symmetry, with each fragment invariant under the mirror plane. Displacements
    # within the plane keep the symmetry.
    'h4_cs': (['H', 'H', 'H', 'H'],
              [[0.0, 0.0, 0.0],
               [0.8, 0.0, 0.0],
               [0.2, 2.6, 0.0],
               [1.0, 2.8, 0.0]],
              'sto-3g', True, 1e-6, [(0,0), (1,1), (2,1), (3,0)]),
}
step = 1e-4 # Bohr

def run_las (system='h4', coords=None, df=False, sa=False):
    atoms, coords0, basis, symmetry, conv_tol_grad = SYSTEMS[system][:5]
    if coords is None: coords = np.asarray (coords0)
    mol = gto.M (atom=list (zip (atoms, coords.tolist ())), basis=basis, unit='angstrom',
                 symmetry=symmetry, verbose=0, output='/dev/null')
    mf = scf.RHF (mol)
    if df: mf = mf.density_fit ()
    mf.run (conv_tol=1e-12)
    las = LASSCF (mf, (2,2), (2,2), spin_sub=(1,1))
    las.conv_tol_grad = conv_tol_grad
    mo = las.localize_init_guess (((0,1),(2,3)), mf.mo_coeff)
    if sa:
        las.state_average_(weights=[.5,.5], spins=[[0,0],[2,-2]], smults=[[1,1],[3,3]])
    las.kernel (mo)
    mol.stdout.close ()
    return las

def finite_difference (ia, ix, system='h4', **kwargs):
    coords0 = np.asarray (SYSTEMS[system][1])
    h = step * lib.param.BOHR
    cp = coords0.copy ()
    cp[ia,ix] += h
    cm = coords0.copy ()
    cm[ia,ix] -= h
    las_p, las_m = run_las (system, cp, **kwargs), run_las (system, cm, **kwargs)
    assert (las_p.converged and las_m.converged)
    return (las_p.e_tot - las_m.e_tot) / (2*step)

class KnownValues (unittest.TestCase):

    def _check (self, system='h4', **kwargs):
        las = run_las (system, **kwargs)
        self.assertTrue (las.converged)
        de = las.nuc_grad_method ().kernel ()
        for ia, ix in SYSTEMS[system][5]:
            with self.subTest (atom=ia, xyz=ix):
                fd = finite_difference (ia, ix, system=system, **kwargs)
                self.assertAlmostEqual (de[ia,ix], fd, 6)
        return las, de

    def test_single_state (self):
        self._check ()

    def test_state_average (self):
        self._check (sa=True)

    def test_inactive_virtual (self):
        las = self._check ('lih2')[0]
        self.assertEqual ((las.ncore, las.mo_coeff.shape[1] - las.ncore - las.ncas), (2, 6))

    def test_inactive_virtual_state_average (self):
        self._check ('lih2', sa=True)

    def test_symmetry (self):
        las, de = self._check ('h4_cs')
        self.assertIsInstance (las, LASSCFSymm)
        # Out-of-plane components are zero by symmetry
        self.assertAlmostEqual (np.abs (de[:,2]).max (), 0, 9)

    def test_df_raises (self):
        # Density fitting isn't implemented; the gradient used to come out ~1e-5 off finite
        # differences without warning
        las = run_las (df=True)
        with self.subTest ('DF LAS object'):
            with self.assertRaises (NotImplementedError):
                las.nuc_grad_method ().kernel ()
        with self.subTest ('conventional LAS object on a DF mean field'):
            las1 = LASSCFNoSymm (las._scf, (2,2), (2,2), spin_sub=(1,1))
            las1.mo_coeff, las1.ci = las.mo_coeff, las.ci
            with self.assertRaises (NotImplementedError):
                las1.nuc_grad_method ().kernel ()

    def test_nonstationary_raises (self):
        # The gradient formula requires the energy to be stationary with respect to all orbital
        # rotations and CI coefficients, which frozen orbitals and frozen fragment CI vectors
        # violate.
        las = run_las ('lih2')
        for attr, val in (('frozen', [0,1]), ('frozen', [11]), ('frozen_ci', [1])):
            with self.subTest (attr=attr, val=val):
                las1 = las.copy ()
                setattr (las1, attr, val)
                with self.assertRaises (NotImplementedError):
                    las1.nuc_grad_method ().kernel ()

    def test_state_raises (self):
        # Gradients of one state of a state-averaged calculation are not implemented; each of
        # PySCF's ways of asking for one raises
        las = run_las (sa=True)
        calls = {'nuc_grad_method (state=1)': lambda: las.nuc_grad_method (state=1),
                 'Gradients (state=1)': lambda: las.Gradients (state=1),
                 'kernel (state=1)': lambda: las.nuc_grad_method ().kernel (state=1),
                 'as_scanner (state=1)': lambda: las.nuc_grad_method ().as_scanner (state=1)}
        def set_state ():
            g = las.nuc_grad_method ()
            g.state = 1
            g.kernel ()
        calls['.state = 1'] = set_state
        for label, call in calls.items ():
            with self.subTest (label):
                with self.assertRaises (NotImplementedError):
                    call ()
        with self.subTest ('state average'):
            self.assertIsNone (las.nuc_grad_method ().state)

if __name__ == "__main__":
    print("Full Tests for LASSCF gradients against finite differences")
    unittest.main()
