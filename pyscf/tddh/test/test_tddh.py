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

import unittest

import numpy as np
from pyscf import gto, dft, scf, tddft
from pyscf.dh import DFDH
from pyscf import tddh


_WATER = "O; H 1 0.94; H 1 0.94 2 104.5"
_CH2 = "C; H 1 1.0775; H 1 1.0775 2 133.29"

_R_REFS = {
    ("XYG3", True): {
        "e_tda": [0.448865364326, 0.533568801809, 0.550700683974],
        "e_nsc": [0.492380618946, 0.569262548600, 0.619713905244],
        "e_D": [-0.009233963840, -0.003470001477, -0.010055964050],
        "e": [0.483146655106, 0.565792547123, 0.609657941194],
    },
    ("XYG3", False): {
        "e_tda": [0.376116988688, 0.462802279308, 0.488546894246],
        "e_nsc": [0.418039568896, 0.513044014914, 0.522817756727],
        "e_D": [-0.003631117222, 0.002216154758, -0.000099031790],
        "e": [0.414408451674, 0.515260169672, 0.522718724936],
    },
    ("B2PLYP", True): {
        "e_tda": [0.471409270274, 0.551780146562, 0.584680324975],
        "e_nsc": [0.471409270274, 0.551780146562, 0.584680324975],
        "e_D": [-0.005147337536, -0.001322422824, -0.004563912317],
        "e": [0.466261932738, 0.550457723738, 0.580116412658],
    },
    ("XYGJ-OS", True): {
        "e_tda": [0.448865364327, 0.533568801809, 0.550700683974],
        "e_nsc": [0.491668880785, 0.568471676536, 0.617701686991],
        "e_D": [-0.011476060941, -0.005040569803, -0.011975855159],
        "e": [0.480192819843, 0.563431106733, 0.605725831832],
    },
}

_U_REFS = {
    "XYG3": {
        "e_tda": [0.339124372749, 0.372135010982, 0.437375135205],
        "e_nsc": [0.372539574604, 0.402711008156, 0.473907472253],
        "e_D": [-0.003898714225, -0.004692633604, -0.010966366492],
        "e": [0.368640860379, 0.398018374552, 0.462941105761],
    },
    "B2PLYP": {
        "e_tda": [0.361187415476, 0.393149254803, 0.461351249096],
        "e_nsc": [0.361187415476, 0.393149254803, 0.461351249096],
        "e_D": [-0.002255937636, -0.002776062911, -0.006535631601],
        "e": [0.358931477840, 0.390373191892, 0.454815617495],
    },
}


class TestRTDDH(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(atom=_WATER, basis="sto-3g", verbose=0)

    def _check(self, xc, singlet):
        mydh = DFDH(self.mol, xc=xc).run()
        ref = _R_REFS[(xc, singlet)]
        td = tddh.RTDADH(mydh)
        td.nstates = 3
        td.singlet = singlet
        e = td.kernel()
        np.testing.assert_allclose(td.e_tda, ref["e_tda"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(td.e_nscftda, ref["e_nsc"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(td.e_Delta_pD, ref["e_D"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(e, ref["e"], atol=1e-8, rtol=0)

    def test_xyg3_singlet(self):
        self._check("XYG3", True)

    def test_xyg3_triplet(self):
        self._check("XYG3", False)

    def test_b2plyp_singlet(self):
        self._check("B2PLYP", True)

    def test_xygj_os_singlet(self):
        self._check("XYGJ-OS", True)

    def test_wb2gp_plyp_orca(self):
        mol = gto.M(atom='''
O  0.000000000  0.000000000  0.000000000
H  0.000000000  0.757000000  0.586000000
H  0.000000000 -0.757000000  0.586000000
''', basis="def2-svp", verbose=0)
        mydh = DFDH(mol, xc="wB2GP-PLYP").run()
        td = tddh.RTDADH(mydh)
        td.nstates = 3
        td.singlet = True
        e = td.kernel()
        # ORCA 6.1.1, TDA with DCORR, def2-SVP/def2-SVP/C
        ref = [0.297081, 0.371462, 0.387644]
        np.testing.assert_allclose(e, ref, atol=5e-4, rtol=0)

    def test_from_tda(self):
        mydh = DFDH(self.mol, xc="XYG3").run()
        td_ref = tddh.RTDADH(mydh)
        td_ref.nstates = 3
        e_ref = td_ref.kernel()

        mytd = tddft.TDA(mydh.mf_s)
        mytd.nstates = 3
        mytd.singlet = True
        mytd.kernel()
        td = tddh.RTDADH_from_TDA(mytd, xc="XYG3")
        e = td.kernel()
        np.testing.assert_allclose(e, e_ref, atol=1e-8, rtol=0)
        np.testing.assert_allclose(td.e_nscftda, td_ref.e_nscftda,
                                   atol=1e-8, rtol=0)
        np.testing.assert_allclose(td.e_Delta_pD, td_ref.e_Delta_pD,
                                   atol=1e-8, rtol=0)

    def test_no_mutation_and_factors(self):
        mydh = DFDH(self.mol, xc="XYG3").run()
        xc0 = mydh.mf_s.xc
        coeff0 = mydh.mf_s.mo_coeff.copy()
        td = tddh.RTDADH(mydh)
        td.nstates = 3
        e0 = td.kernel()
        self.assertEqual(mydh.mf_s.xc, xc0)
        np.testing.assert_allclose(mydh.mf_s.mo_coeff, coeff0,
                                   atol=1e-12, rtol=0)

        td2 = tddh.RTDADH(mydh)
        td2.nstates = 3
        e1 = td2.kernel(CTss=0.3, CUss=0.1, CTos=1.1, CUos=1.5, lambd=0)
        self.assertFalse(np.allclose(e0, e1, atol=1e-6, rtol=0))

    def test_max_memory(self):
        mydh = DFDH(self.mol, xc="XYG3").run()
        td = tddh.RTDADH(mydh)
        td.nstates = 3
        td.max_memory = 500
        e = td.kernel()
        ref = _R_REFS[("XYG3", True)]
        np.testing.assert_allclose(e, ref["e"], atol=1e-8, rtol=0)

    def test_hf_from_tda(self):
        mf = scf.RHF(self.mol).run()
        mytd = tddft.TDA(mf)
        mytd.nstates = 2
        mytd.singlet = True
        mytd.kernel()
        td = tddh.RTDADH_from_TDA(mytd, xc="MP2")
        e = td.kernel()
        cispd = tddh.RCISpD(mytd).run()
        np.testing.assert_allclose(e, cispd.e, atol=1e-8, rtol=0)
        with self.assertRaises(ValueError):
            tddh.RTDADH_from_TDA(mytd, xc=None)

    def test_cispd_class(self):
        mydh = DFDH(self.mol, xc="XYG3").run()
        mytd = tddft.TDA(mydh.mf_s)
        mytd.nstates = 3
        mytd.singlet = True
        mytd.kernel()
        cispd = tddh.RCISpD(mytd, CTss=0.3211, CUss=0.3211,
                            CTos=0.3211, CUos=0.3211)
        self.assertIsInstance(cispd, tddh.CISpD)
        e = cispd.kernel()
        td = tddh.RTDADH(mydh)
        td.nstates = 3
        td.kernel()
        np.testing.assert_allclose(cispd.e_Delta_pD, td.e_Delta_pD,
                                   atol=1e-8, rtol=0)
        np.testing.assert_allclose(e, cispd.e_tda + cispd.e_Delta_pD,
                                   atol=1e-8, rtol=0)
        self.assertEqual(cispd.res['e'].shape, cispd.e_Delta_pD.shape)
        np.testing.assert_allclose(cispd.Te_ss, cispd.res['Te_ss'],
                                   atol=1e-12, rtol=0)


class TestUTDDH(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mol = gto.M(atom=_CH2, basis="sto-3g", spin=2, verbose=0)

    def _check(self, xc):
        mydh = DFDH(self.mol, xc=xc).run()
        ref = _U_REFS[xc]
        td = tddh.UTDADH(mydh)
        td.nstates = 3
        e = td.kernel()
        np.testing.assert_allclose(td.e_tda, ref["e_tda"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(td.e_nscftda, ref["e_nsc"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(td.e_Delta_pD, ref["e_D"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(e, ref["e"], atol=1e-8, rtol=0)

    def test_xyg3(self):
        self._check("XYG3")

    def test_b2plyp(self):
        self._check("B2PLYP")

    def test_from_tda(self):
        mydh = DFDH(self.mol, xc="XYG3").run()
        td_ref = tddh.UTDADH(mydh)
        td_ref.nstates = 3
        e_ref = td_ref.kernel()

        mytd = tddft.TDA(mydh.mf_s)
        mytd.nstates = 3
        mytd.kernel()
        td = tddh.UTDADH_from_TDA(mytd, xc="XYG3")
        e = td.kernel()
        np.testing.assert_allclose(e, e_ref, atol=1e-8, rtol=0)

    def test_closed_shell_uks(self):
        mol = gto.M(atom=_WATER, basis="sto-3g", verbose=0)
        mf = dft.UKS(mol, xc="B3LYPg").density_fit().run()
        mydh = DFDH(mf, xc="XYG3")
        td = tddh.UTDADH(mydh)
        td.nstates = 3
        e = td.kernel()
        ref = [0.414408451674, 0.483146655106, 0.515260169672]
        np.testing.assert_allclose(e, ref, atol=1e-8, rtol=0)

    def test_cispd_class(self):
        mydh = DFDH(self.mol, xc="XYG3").run()
        mytd = tddft.TDA(mydh.mf_s)
        mytd.nstates = 3
        mytd.kernel()
        cispd = tddh.UCISpD(mytd, CTss=0.3211, CUss=0.3211,
                            CTos=0.3211, CUos=0.3211)
        self.assertIsInstance(cispd, tddh.CISpD)
        cispd.kernel()
        td = tddh.UTDADH(mydh)
        td.nstates = 3
        td.kernel()
        np.testing.assert_allclose(cispd.e_Delta_pD, td.e_Delta_pD,
                                   atol=1e-8, rtol=0)


if __name__ == "__main__":
    unittest.main()
