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

# Tests of LAS utility methods that the rest of this test suite doesn't otherwise check:
# get_single_state_las (from mrh's tests/lasscf/test_utilities.py), h1e_for_las and its get_h1las
# alias, get_sym_fr, make_rdm1_sub, LASSCF.lasci/lasci_ against LASCI.kernel,
# addons.state_average_n_mix_, and the pyscf.mcscf.las.LASCI and LASSCF constructors.

import unittest
import numpy as np
from pyscf import gto, scf, symm, mcscf
from pyscf.mcscf import las as las_pkg
from pyscf.mcscf.las import _DFLASCI, lasci, lasscf
from pyscf.csf_fci import csf_solver
from pyscf.mcscf.las.lasci import LASCI
from pyscf.mcscf.las.addons import state_average_n_mix, state_average_n_mix_
from pyscf.mcscf.las.addons import StateAverageNMixFCISolver
from pyscf.mcscf.las.lasscf import LASSCF

# Planar, so that each fragment is invariant under the Cs mirror plane
xyz_near = 'H 0 0 0; H 0.74 0 0; H 0.3 2.0 0; H 1.2 2.3 0'
frags = ((0,1),(2,3))
# Three rootspaces, with fragments of different sizes, so that a swapped index would show up as a
# wrong shape
ncas_sub, nelecas_sub = (2,3), (2,2)
sa_kwargs = {'weights': [1.0/3,]*3,
             'spins':   [[0,0],[2,0],[0,2]],
             'smults':  [[1,1],[3,1],[1,3]]}

def setUpModule():
    global mf, mf_symm, mf_n2
    mol = gto.M (atom=xyz_near, basis='6-31g', symmetry=False, verbose=0, output='/dev/null')
    mf = scf.RHF (mol).run ()
    mol = gto.M (atom=xyz_near, basis='6-31g', symmetry=True, verbose=0, output='/dev/null')
    mf_symm = scf.RHF (mol).run ()
    mol = gto.M (atom='N 0 0 0; N 3 0 0', basis='cc-pvdz', symmetry=False, verbose=0,
                 output='/dev/null')
    mf_n2 = scf.RHF (mol).run ()

def tearDownModule():
    global mf, mf_symm, mf_n2
    for m in (mf, mf_symm, mf_n2): m.mol.stdout.close ()
    del mf, mf_symm, mf_n2

def _sa_las (cls, my_mf):
    las = cls (my_mf, ncas_sub, nelecas_sub)
    las.state_average_(**sa_kwargs)
    mo = las.localize_init_guess (frags, my_mf.mo_coeff)
    return las, mo

class KnownValues (unittest.TestCase):

    def test_get_single_state_las (self):
        # N2 at 3 Angstrom as two quartet N atoms. The rootspaces are those that mrh's
        # lassi.spaces.spin_shuffle generates from the reference ((3,0),(0,3)): every way to
        # distribute local Sz with total Sz = 0.
        las = LASSCF (mf_n2, (6,6), ((3,0),(0,3)))
        mo = las.localize_init_guess (([0],[1]), mf_n2.mo_coeff)
        las.state_average_(weights=[0.25,]*4, charges=[[0,0],]*4,
                           spins=[[3,-3],[-3,3],[-1,1],[1,-1]], smults=[[4,4],]*4)
        las.kernel (mo)
        self.assertTrue (las.converged)
        for i in range (len (las.e_states)):
            with self.subTest (state=i):
                las1 = las.get_single_state_las (state=i)
                self.assertEqual (las1.nroots, 1)
                las1.lasci ()
                self.assertAlmostEqual (las1.e_tot, las.e_states[i], 6)
                las1.kernel ()
                self.assertTrue (las1.converged)
                self.assertLessEqual (las1.e_tot, las.e_states[i])

    def test_h1e_for_las (self):
        las, mo = _sa_las (LASCI, mf)
        las.kernel (mo)
        h1e_fr = las.h1e_for_las ()
        self.assertEqual (len (h1e_fr), len (ncas_sub))
        for ifrag, (h1e_r, no) in enumerate (zip (h1e_fr, ncas_sub)):
            with self.subTest (frag=ifrag):
                self.assertEqual (h1e_r.shape, (las.nroots, 2, no, no))
                self.assertAlmostEqual (np.amax (np.abs (h1e_r - h1e_r.transpose (0,1,3,2))),
                                        0, 12)

    def test_get_h1las (self):
        # get_h1las and get_h1eff are aliases of h1e_for_las
        for label, my_mf in (('nosymm', mf), ('symm', mf_symm)):
            las, mo = _sa_las (LASCI, my_mf)
            las.kernel (mo)
            ref = las.h1e_for_las ()
            for method in ('get_h1las', 'get_h1eff'):
                with self.subTest (label, method=method):
                    h1e_fr = getattr (las, method) ()
                    self.assertEqual (len (h1e_fr), len (ref))
                    for h1e_r, h1e_r_ref in zip (h1e_fr, ref):
                        self.assertEqual (h1e_r.shape, h1e_r_ref.shape)
                        self.assertAlmostEqual (np.amax (np.abs (h1e_r - h1e_r_ref)), 0, 12)

    def test_make_rdm1_sub (self):
        las, mo = _sa_las (LASCI, mf)
        las.kernel (mo)
        nao = mf.mol.nao_nr ()
        s0 = mf.get_ovlp ()
        dm1f = las.make_rdm1_sub ()
        self.assertEqual (dm1f.shape, (len (ncas_sub), nao, nao))
        self.assertAlmostEqual (np.amax (np.abs (dm1f - las.make_rdm1s_sub ().sum (1))), 0, 12)
        for ifrag, (dm1, nelec) in enumerate (zip (dm1f, nelecas_sub)):
            with self.subTest (frag=ifrag):
                self.assertAlmostEqual (np.trace (dm1 @ s0), nelec, 9)
        # With the inactive orbitals (which the H4 system doesn't have), the fragments add up to the
        # whole 1-RDM
        las = LASCI (mf_n2, (3,3), ((3,0),(0,3)))
        las.kernel (las.localize_init_guess (([0],[1]), mf_n2.mo_coeff))
        nao = mf_n2.mol.nao_nr ()
        s0 = mf_n2.get_ovlp ()
        self.assertTrue (las.ncore > 0)
        dm1f = las.make_rdm1_sub (include_core=True)
        self.assertEqual (dm1f.shape, (3, nao, nao))
        for ifrag, nelec in enumerate ((2*las.ncore, 3, 3)):
            self.assertAlmostEqual (np.trace (dm1f[ifrag] @ s0), nelec, 9)
        self.assertAlmostEqual (np.amax (np.abs (dm1f.sum (0) - las.make_rdm1 ())), 0, 9)

    def test_get_sym_fr (self):
        las = _sa_las (LASCI, mf)[0]
        sym_fr = las.get_sym_fr ()
        self.assertEqual (sym_fr.shape, (len (ncas_sub), las.nroots))
        self.assertTrue (np.issubdtype (sym_fr.dtype, np.integer))
        self.assertTrue (np.all (sym_fr == 0))
        # With symmetry, irrep names are converted to IDs
        las = _sa_las (LASCI, mf_symm)[0]
        las.fciboxes[0].fcisolvers[1].wfnsym = 'A"'
        las.fciboxes[1].fcisolvers[2].wfnsym = "A'"
        sym_fr = las.get_sym_fr ()
        self.assertEqual (sym_fr.shape, (len (ncas_sub), las.nroots))
        self.assertTrue (np.issubdtype (sym_fr.dtype, np.integer))
        ref = np.zeros ((len (ncas_sub), las.nroots), dtype=int)
        ref[0,1] = symm.irrep_name2id ('Cs', 'A"')
        ref[1,2] = symm.irrep_name2id ('Cs', "A'")
        self.assertEqual (sym_fr.tolist (), ref.tolist ())
        self.assertEqual (ref[0,1], 1)

    def test_lasscf_lasci (self):
        # LASSCF.lasci and LASSCF.lasci_ do the same thing as LASCI.kernel
        for label, my_mf in (('nosymm', mf), ('symm', mf_symm)):
            las_ref, mo = _sa_las (LASCI, my_mf)
            las_ref.kernel (mo.copy ())
            self.assertTrue (las_ref.converged)
            for method in ('lasci', 'lasci_'):
                with self.subTest (label, method=method):
                    las = _sa_las (LASSCF, my_mf)[0]
                    getattr (las, method) (mo.copy ())
                    self.assertTrue (las.converged)
                    self.assertAlmostEqual (las.e_tot, las_ref.e_tot, 9)
                    for e, e_ref in zip (las.e_states, las_ref.e_states):
                        self.assertAlmostEqual (e, e_ref, 9)

    def test_state_average_n_mix_ (self):
        # In-place version of state_average_n_mix, like state_average_ vs. state_average
        def fcisolvers ():
            neutral = csf_solver (mf.mol, smult=1)
            cation = csf_solver (mf.mol, smult=2)
            cation.spin = 1
            cation.charge = 1
            return [neutral, cation]
        mc_ref = state_average_n_mix (mcscf.CASCI (mf, 4, 4), fcisolvers (), [0.5,0.5])
        mc_ref.kernel ()
        mc = mcscf.CASCI (mf, 4, 4)
        mc1 = state_average_n_mix_(mc, fcisolvers (), [0.5,0.5])
        self.assertIs (mc1, mc)
        self.assertIs (mc.__class__, mc_ref.__class__)
        self.assertIsInstance (mc.fcisolver, StateAverageNMixFCISolver)
        mc.kernel ()
        self.assertAlmostEqual (mc.e_tot, mc_ref.e_tot, 9)
        for e, e_ref in zip (mc.e_states, mc_ref.e_states):
            self.assertAlmostEqual (e, e_ref, 9)
        dm1_states = mc.fcisolver.states_make_rdm1 (mc.ci, mc.ncas, mc.nelecas)
        self.assertAlmostEqual (np.trace (dm1_states[0]), 4.0, 9)
        self.assertAlmostEqual (np.trace (dm1_states[1]), 3.0, 9)

    def test_package_constructors (self):
        # pyscf.mcscf.las.LASCI and LASSCF pick the symmetry and density-fitting classes like the
        # module-level constructors
        mf_df = mf.density_fit ().run ()
        classes = {'LASCI': (lasci.LASCINoSymm, lasci.LASCISymm),
                   'LASSCF': (lasscf.LASSCFNoSymm, lasscf.LASSCFSymm)}
        for name, (cls_nosymm, cls_symm) in classes.items ():
            for label, mf_or_mol, cls, is_df in (('nosymm', mf, cls_nosymm, False),
                                                 ('symm', mf_symm, cls_symm, False),
                                                 ('df', mf_df, cls_nosymm, True),
                                                 ('mol', mf.mol, cls_nosymm, False)):
                with self.subTest (name, mf_or_mol=label):
                    las = getattr (las_pkg, name) (mf_or_mol, ncas_sub, nelecas_sub)
                    self.assertIsInstance (las, cls)
                    self.assertEqual (isinstance (las, _DFLASCI), is_df)
                    if not is_df: self.assertIs (las.__class__, cls)
        # Same result as the module-level constructor
        las_ref, mo = _sa_las (LASCI, mf)
        las_ref.kernel (mo)
        las = las_pkg.LASCI (mf, ncas_sub, nelecas_sub)
        las.state_average_(**sa_kwargs)
        las.kernel (mo)
        self.assertAlmostEqual (las.e_tot, las_ref.e_tot, 9)

    def test_combine_init_guess_ci (self):
        # A stored CI vector of the wrong size is replaced by the guess, even if its size happens
        # to be a multiple of the number of alpha strings
        norb, nelec = 4, (2,1) # 6 alpha strings, 4 beta strings
        ci0g = np.zeros ((6,4))
        ci0g[0,0] = 1
        for size in (6, 12, 25):
            with self.subTest ('wrong size', size=size):
                ci = lasci._combine_init_guess_ci (None, np.ones (size), ci0g, norb, nelec, 1)
                self.assertEqual (ci.shape, (6,4))
                self.assertAlmostEqual (np.abs (ci - ci0g).max (), 0, 14)
        with self.subTest ('right size'):
            ci0i = np.arange (24, dtype=float)
            ci = lasci._combine_init_guess_ci (None, ci0i, ci0g, norb, nelec, 1)
            self.assertAlmostEqual (np.abs (ci - ci0i.reshape (6,4)).max (), 0, 14)

    def test_combine_init_guess_ci_fewer_stored_roots (self):
        # Fewer stored CI vectors than requested roots: the stored vectors come first, unchanged,
        # followed by vectors from the generated guess, making an orthonormal set.
        from pyscf.fci import cistring
        rng = np.random.default_rng (0)
        def orthonormal_rows (n, m):
            return np.linalg.qr (rng.standard_normal ((m, n)))[0].T
        # The last two cases have as many roots as alpha strings
        for norb, nelec, nroots, nroots0 in ((4,(2,2),3,1), (4,(2,2),2,1), (3,(2,1),3,1),
                                             (3,(2,1),3,2)):
            nda, ndb = [cistring.num_strings (norb, n) for n in nelec]
            ndet = nda*ndb
            ci0g = orthonormal_rows (nroots, ndet)
            ci0i = orthonormal_rows (nroots0, ndet)
            with self.subTest (norb=norb, nelec=nelec, nroots=nroots, nroots0=nroots0):
                ci = lasci._combine_init_guess_ci (None, ci0i.reshape (nroots0,nda,ndb).copy (),
                                                   ci0g.reshape (nroots,nda,ndb).copy (),
                                                   norb, nelec, nroots)
                ci = np.asarray (ci)
                self.assertEqual (ci.shape, (nroots,nda,ndb))
                ci = ci.reshape (nroots, ndet)
                self.assertAlmostEqual (np.abs (ci[:nroots0] - ci0i).max (), 0, 12)
                self.assertAlmostEqual (np.abs (ci @ ci.T - np.eye (nroots)).max (), 0, 12)
                # The added vectors lie in the space spanned by the stored and generated vectors
                basis = np.linalg.qr (np.append (ci0i, ci0g, axis=0).T)[0]
                resid = ci - (ci @ basis) @ basis.T
                self.assertAlmostEqual (np.abs (resid).max (), 0, 12)

    def test_casci_methods_not_implemented (self):
        # Methods inherited from CASCI that act on a single CAS fcisolver/CI vector, which LAS
        # objects don't use. They should raise when called.
        for cls in (LASCI, LASSCF):
            las = cls (mf, ncas_sub, nelecas_sub)
            mo = las.localize_init_guess (frags, mf.mo_coeff)
            if cls is LASCI:
                las.kernel (mo)
            else:
                las.lasci (mo) # LASSCF kernel doesn't converge quickly here
            calls = {'analyze': lambda l: l.analyze (),
                     'cas_natorb': lambda l: l.cas_natorb (),
                     'cas_natorb_': lambda l: l.cas_natorb_ (),
                     'canonicalize_': lambda l: l.canonicalize_ (),
                     'fix_spin': lambda l: l.fix_spin (),
                     'fix_spin_': lambda l: l.fix_spin_ (),
                     'state_specific_': lambda l: l.state_specific_ (1),
                     'state_average_mix': lambda l: l.state_average_mix ([l.fcisolver,], [1.0,]),
                     'state_average_mix_': lambda l: l.state_average_mix_ ([l.fcisolver,],
                                                                           [1.0,])}
            # Also not implemented: X2C, and (for LASCI; LASSCF has its own) the scanner. A
            # meaningful workflow for these needs localize_init_guess at each new geometry or
            # Hamiltonian.
            calls.update ({'x2c': lambda l: l.x2c (),
                           'x2c1e': lambda l: l.x2c1e (),
                           'sfx2c1e': lambda l: l.sfx2c1e ()})
            if cls is LASCI:
                calls['nuc_grad_method'] = lambda l: l.nuc_grad_method ().kernel ()
                calls['as_scanner'] = lambda l: l.as_scanner ()
            for name, fn in calls.items ():
                with self.subTest (cls=cls.__name__, method=name):
                    with self.assertRaises (NotImplementedError):
                        fn (las.copy ())

    def test_copy (self):
        # Before a kernel, ci is None. After it, ci is a nested list, and the copy's outer and
        # inner lists are new objects.
        las = LASSCF (mf, ncas_sub, nelecas_sub)
        las1 = las.copy ()
        self.assertIsNone (las1.ci)
        las.lasci (las.localize_init_guess (frags, mf.mo_coeff))
        las1 = las.copy ()
        self.assertIsNot (las1.ci, las.ci)
        for ci1, ci in zip (las1.ci, las.ci):
            self.assertIsNot (ci1, ci)
            self.assertEqual (len (ci1), len (ci))

    def test_e_cas (self):
        # e_cas has one element per state: e_states minus the core energy, as in the LASCI
        # kernel. Li2H2 has inactive orbitals, so the core energy is more than energy_nuc.
        from pyscf.mcscf.las import lasscf_rdm
        mol = gto.M (atom='Li 0 0 0; H 2.6 0.1 0; Li 0.3 3.6 0.2; H 2.8 4.0 -0.2',
                     basis='sto-3g', verbose=0, output='/dev/null')
        mf_lih = scf.RHF (mol).run ()
        def run (cls, mo, ci0=None, **kwargs):
            las = cls (mf_lih, (2,2), (2,2), spin_sub=(1,1), **kwargs)
            las.conv_tol_grad = 1e-7
            if cls is lasscf_rdm.LASSCF: las.kernel (mo)
            else: las.kernel (mo, ci0)
            self.assertTrue (las.converged)
            return las
        def lasci_e_cas (las):
            # LASCI in the final orbitals of las
            return run (LASCI, las.mo_coeff, ci0=las.ci).e_cas
        mo = LASSCF (mf_lih, (2,2), (2,2)).localize_init_guess (([0,1],[2,3]))
        las = run (LASSCF, mo)
        self.assertEqual (las.ncore, 2)
        with self.subTest ('LASSCF'):
            self.assertEqual (np.shape (las.e_cas), (1,))
            self.assertAlmostEqual (las.e_cas[0], lasci_e_cas (las)[0], 7)
        with self.subTest ('frozen_ci'):
            # ci_cycle has a placeholder 0 for each fragment with frozen CI
            las1 = run (LASSCF, las.mo_coeff, ci0=las.ci, frozen_ci=[1])
            self.assertEqual (np.shape (las1.e_cas), (1,))
            self.assertAlmostEqual (las1.e_cas[0], lasci_e_cas (las1)[0], 7)
        with self.subTest ('RDM LASSCF'):
            las2 = run (lasscf_rdm.LASSCF, mo)
            self.assertEqual (np.shape (las2.e_cas), (1,))
            self.assertAlmostEqual (las2.e_cas[0], las.e_cas[0], 6)
        mol.stdout.close ()

    def test_density_fit_class (self):
        # Like PySCF's DF CASSCF, the DF classes are made once per LAS class, not once per call
        for cls in (LASCI, LASSCF):
            with self.subTest (cls.__name__):
                las0, las1 = [cls (mf, ncas_sub, nelecas_sub).density_fit () for i in range (2)]
                self.assertIs (type (las0), type (las1))
                self.assertIsInstance (las0, _DFLASCI)
                las_sa = las0.state_average (**sa_kwargs)
                self.assertIs (type (las_sa), type (las0))
                self.assertIs (las_sa.with_df, las0.with_df)
                las_nodf = las0.undo_df ()
                self.assertNotIsInstance (las_nodf, _DFLASCI)
                self.assertIs (type (las_nodf), type (cls (mf, ncas_sub, nelecas_sub)))
                self.assertFalse (hasattr (las_nodf, 'with_df'))
        with self.subTest ('energy'):
            las_ref, mo = _sa_las (LASCI, mf)
            las_ref = las_ref.density_fit (auxbasis='weigend')
            las_ref.kernel (mo)
            las = LASCI (mf, ncas_sub, nelecas_sub).density_fit (auxbasis='weigend')
            las = las.state_average (**sa_kwargs)
            las.kernel (mo)
            self.assertTrue (las.converged)
            self.assertAlmostEqual (las.e_tot, las_ref.e_tot, 9)

if __name__ == "__main__":
    print("Full Tests for LAS utility methods")
    unittest.main()
