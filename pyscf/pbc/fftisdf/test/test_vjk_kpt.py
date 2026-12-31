import unittest
from unittest import TestCase
from pyscf.pbc.fftisdf.test.test_slow import setup

from pyscf.pbc import scf, tools

def reference_jk(fftdf, dm, kpts, exxdiv):
    # FFTISDF uses the analytical G=0 exchange correction. Recent FFTDF
    # versions evaluate it on the FFT grid, which is coarse in these tests.
    vj, vk = fftdf.get_jk(dm, hermi=1, kpts=kpts, exxdiv=None)
    if exxdiv == "ewald":
        cell = fftdf.cell
        s = cell.pbc_intor("int1e_ovlp", hermi=1, kpts=kpts)
        vk = vk + tools.madelung(cell, kpts) * (s @ dm @ s)
    return vj, vk


def krhf_vjk_kpt(test_obj, exxdiv=None):
    cell = test_obj.cell
    kpts = test_obj.kpts
    tol = test_obj.tol

    hf_obj = scf.KRHF(cell, kpts=kpts)

    dm0 = hf_obj.get_init_guess(key="minao")

    vj_ref, vk_ref = reference_jk(test_obj.fftdf_obj, dm0, kpts, exxdiv)
    vj_sol, vk_sol = test_obj.isdf_obj.get_jk(dm0, hermi=1, kpts=kpts, exxdiv=exxdiv)

    err = abs(vj_sol - vj_ref).max()
    msg = f"Error in vj is {err}."
    test_obj.assertLess(err, tol, msg)

    err = abs(vk_sol - vk_ref).max()
    msg = f"Error in vk is {err}."
    test_obj.assertLess(err, tol, msg)

def kuhf_vjk_kpt(test_obj, exxdiv=None):
    cell = test_obj.cell
    kpts = test_obj.kpts
    tol = test_obj.tol

    kuhf_obj = scf.KUHF(cell, kpts=kpts)
    dm0 = kuhf_obj.get_init_guess(key="minao")

    vj_ref, vk_ref = reference_jk(test_obj.fftdf_obj, dm0, kpts, exxdiv)
    vj_sol, vk_sol = test_obj.isdf_obj.get_jk(dm0, hermi=1, kpts=kpts, exxdiv=exxdiv)

    err = abs(vj_sol - vj_ref).max()
    msg = f"Error in vj is {err}."
    test_obj.assertLess(err, tol, msg)

    err = abs(vk_sol - vk_ref).max()
    msg = f"Error in vk is {err}."
    test_obj.assertLess(err, tol, msg)

class VjkKptTest(TestCase):
    tol = 1e-6

    def setUp(self):
        self.kwargs = {
            "basis": "gth-dzvp",
            "ke_cutoff": 20.0,
            "kmesh": [1, 1, 3],
            "cell": "he2-cubic-cell",
            "verbose": 0, # suppress output
        }

    def test_different_band_mesh(self):
        setup(self, **self.kwargs)
        dm = scf.KRHF(self.cell, self.kpts).get_init_guess(key="minao")
        with self.assertRaises(NotImplementedError):
            self.isdf_obj.get_jk(dm, kpts=self.kpts, kpts_band=self.kpts[::-1])

    def test_krhf_vjk_kpt(self):
        kwargs = self.kwargs
        kwargs["wrap_around"] = False
        setup(self, **kwargs)
        krhf_vjk_kpt(self, exxdiv=None)
        krhf_vjk_kpt(self, exxdiv="ewald")

        kwargs["wrap_around"] = True
        setup(self, **kwargs)
        krhf_vjk_kpt(self, exxdiv=None)
        krhf_vjk_kpt(self, exxdiv="ewald")

    def test_kuhf_vjk_kpt(self):
        kwargs = self.kwargs
        kwargs["wrap_around"] = False
        setup(self, **kwargs)
        kuhf_vjk_kpt(self, exxdiv=None)
        kuhf_vjk_kpt(self, exxdiv="ewald")

        kwargs["wrap_around"] = True
        setup(self, **kwargs)
        kuhf_vjk_kpt(self, exxdiv=None)
        kuhf_vjk_kpt(self, exxdiv="ewald")

if __name__ == "__main__":
    unittest.main()
