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
from pyscf import gto, ao2mo, scf
from pyscf.gvb import GVB, GVBPP
from pyscf.gvb.pp import PairCISolver, _energy_and_grad


def _physical_active_integrals(mol, ncore, npair, nopen=0):
    if mol.spin:
        mf = scf.ROHF(mol).run()
    else:
        mf = scf.RHF(mol).run()
    mc = GVB(mf, ncore=ncore, npair=npair, nopen=nopen)
    mc.verbose = 0
    mo = mc.mo_coeff
    # GVB internal layout is [core | open | pairs | vir]; PairCISolver
    # expects active orbitals ordered as pairs followed by open shells.
    pair_idx = list(range(mc.ncore + mc.nopen,
                          mc.ncore + mc.nopen + 2 * mc.npair))
    open_idx = list(range(mc.ncore, mc.ncore + mc.nopen))
    mo_active = mo[:, pair_idx + open_idx]
    ncas = mc.ncas
    eri = ao2mo.restore(1, ao2mo.full(mol, mo_active), ncas)
    h1 = mf.get_hcore()
    if mc.ncore > 0:
        mo_core = mo[:, :mc.ncore]
        dm_core = numpy.dot(mo_core, mo_core.T) * 2.0
        vj, vk = mf.get_jk(mol, dm_core)
        h1 = h1 + vj - 0.5 * vk
    h1eff = numpy.dot(numpy.dot(mo_active.T, h1), mo_active)
    hdiag = numpy.diag(h1eff).copy()
    J = numpy.einsum('iijj->ij', eri)
    K = numpy.einsum('ijji->ij', eri)
    return h1eff, eri, hdiag, J, K


class KnownValues(unittest.TestCase):

    def test_pair_ci_energy_and_grad(self):
        cases = [
            (gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                   basis='sto-3g', verbose=0),
             0, 2, 0, numpy.array([0.37, 0.81])),
            (gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g',
                   spin=1, verbose=0),
             3, 1, 1, numpy.array([0.52])),
        ]
        eps = 1e-6
        for mol, ncore, npair, nopen, theta in cases:
            _, _, hdiag, J, K = _physical_active_integrals(
                mol, ncore, npair, nopen)
            e0, g0 = _energy_and_grad(theta, hdiag, J, K, npair, nopen)
            for k in range(npair):
                tp = theta.copy()
                tm = theta.copy()
                tp[k] += eps
                tm[k] -= eps
                ep = _energy_and_grad(tp, hdiag, J, K, npair, nopen)[0]
                em = _energy_and_grad(tm, hdiag, J, K, npair, nopen)[0]
                self.assertAlmostEqual((ep - em) / (2 * eps), g0[k], 6)

    def test_pair_rdm_energy(self):
        cases = [
            (gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                   basis='sto-3g', verbose=0),
             0, 2, 0,
             numpy.array([[numpy.sqrt(0.9), numpy.sqrt(0.1)],
                          [numpy.sqrt(0.8), numpy.sqrt(0.2)]])),
            (gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g',
                   spin=1, verbose=0),
             3, 1, 1,
             numpy.array([[numpy.sqrt(0.7), numpy.sqrt(0.3)]])),
        ]
        for mol, ncore, npair, nopen, ci in cases:
            h1, eri, hdiag, J, K = _physical_active_integrals(
                mol, ncore, npair, nopen)
            solver = PairCISolver()
            solver.npair = npair
            solver.nopen = nopen
            rdm1, rdm2 = solver.make_rdm12(ci)
            e_rdm = numpy.einsum('pq,qp', h1, rdm1)
            e_rdm += 0.5 * numpy.einsum('pqrs,pqrs', eri, rdm2)
            theta = numpy.arctan2(ci[:, 1], ci[:, 0])
            e_ci = _energy_and_grad(
                theta, hdiag, J, K, npair, nopen)[0]
            self.assertAlmostEqual(e_rdm, e_ci, 10)

    def test_pair_by_pair_solver(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
                    basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        mc = GVB(mf, npair=2, ci_solver='pair')
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -2.150765508234, 7)
        self.assertAlmostEqual(numpy.linalg.norm(mc.ci[0]), 1.0, 10)
        self.assertAlmostEqual(numpy.linalg.norm(mc.ci[1]), 1.0, 10)

        mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g',
                    spin=1, verbose=0)
        mf = scf.ROHF(mol).run()
        mc = GVB(mf, ncore=3, npair=1, nopen=1, ci_solver='pair')
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -74.38316391408, 7)

    def test_gvbpp_alias(self):
        self.assertIs(GVBPP, GVB)

    def test_mc1step_mc2step_api(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run()
        mc = GVB(mf)
        mc.verbose = 0
        e = mc.mc1step()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, mc.e_tot, 12)
        mc2 = GVB(mf)
        mc2.verbose = 0
        e2 = mc2.mc2step()
        self.assertAlmostEqual(e2, e, 8)

    def test_heh_plus(self):
        mol = gto.M(atom='He 0 0 0; H 0 0 1.0', basis='sto-3g',
                    charge=1, verbose=0)
        mf = scf.RHF(mol).run()
        mc = GVB(mf, npair=1)
        mc.verbose = 0
        e = mc.kernel()
        self.assertTrue(mc.converged)
        self.assertAlmostEqual(e, -2.86020512258, 8)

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
        self.assertAlmostEqual(e_exact, -2.150765508234, 7)

        mcd = GVB(mf, ncore=0, npair=2).density_fit()
        mcd.verbose = 0
        e_df = mcd.kernel()
        self.assertTrue(mcd.converged)
        self.assertAlmostEqual(e_df, e_exact, 3)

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
        self.assertAlmostEqual(e, -74.38316391408, 7)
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
        self.assertAlmostEqual(e, -75.396274639328, 6)
        self.assertAlmostEqual(mc.mo_occ.sum(), 9.0, 8)


if __name__ == '__main__':
    print('Full Tests for GVB')
    unittest.main()
