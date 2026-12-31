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

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from pyscf.pbc import df, dft, gto, tdscf
from pyscf.pbc.isdf import KISDF
from pyscf.pbc.isdf._pivots import _voronoi


def make_cell(spin=0):
    return gto.M(a=np.diag([4., 3., 3.]),
                 atom='H .1 .3 .3; H .84 .3 .3' + ('; H 2.6 1 1' if spin else ''),
                 basis='gth-szv', pseudo='gth-pade', mesh=[7]*3,
                 spin=spin, verbose=0, precision=1e-6)


def densities(kpts):
    t = np.arange(2 * len(kpts) * 4).reshape(2, len(kpts), 2, 2)
    return np.sin(t) + 1j * np.cos(t**2)


def dagger(a):
    return a.swapaxes(-1, -2).conj()


class KnownValues(unittest.TestCase):
    def setUp(self):
        self.cell = make_cell()
        self.kpts = self.cell.make_kpts([3, 1, 1], scaled_center=[.03, .1, .07])
        self.dm = densities(self.kpts)
        self.fit = KISDF(self.cell, self.kpts)
        self.ref = df.FFTDF(self.cell, self.kpts)

    def test_complex_response(self):
        x, y = self.dm
        batch = np.array([x, -x, y, x+y, 1j*x, dagger(x)])
        for actual, ref in zip(self.fit.get_jk(batch, hermi=0), self.ref.get_jk(x, hermi=0)):
            a, neg, b, total, phase, adjoint = actual
            self.assertLess(np.linalg.norm(a + neg) / np.linalg.norm(a), 1e-14)
            assert_allclose(total, a + b, atol=1e-13, rtol=0)
            assert_allclose(phase, 1j*a, atol=1e-13, rtol=0)
            assert_allclose(adjoint, dagger(a), atol=1e-13, rtol=0)
            assert_allclose(a, ref, atol=1e-5, rtol=0)

    def test_shifted_permuted_mesh(self):
        for wrap in (False, True):
            kpts = self.cell.make_kpts([3, 2, 1], scaled_center=[.14, .22, .03],
                                       wrap_around=wrap)[[2, 4, 1, 0, 5, 3]]
            fast = KISDF(self.cell, kpts)
            direct = KISDF(self.cell, kpts, use_fft=False).build()
            dm = densities(kpts)
            k = fast.get_k(dm, hermi=0)
            self.assertEqual(fast.kmesh, (3, 2, 1))
            direct.max_memory = 0
            ref = direct.get_k(dm, hermi=0)
            assert_allclose(k, ref, atol=1e-12, rtol=0)

    def test_irregular(self):
        kpts = self.cell.get_abs_kpts([[.1, 0, 0], [.22, .17, 0], [.3, .12, .04]])
        fit = KISDF(self.cell, kpts)
        j, k = fit.get_jk(self.dm, hermi=0)
        self.assertIsNone(fit.kmesh)
        ref = df.FFTDF(self.cell, kpts).get_jk(self.dm, hermi=0)
        assert_allclose((j, k), ref, atol=1e-5, rtol=0)
        fit.get_j(self.dm, hermi=0, omega=-.11)
        assert_allclose(fit.get_k(self.dm, hermi=0), k, atol=1e-14, rtol=0)

    def test_ewald_equivalent_kpts(self):
        for scaled in ([0., .22, 0.], [-.5, .17, .5]):
            with self.subTest(scaled=scaled):
                kpts = self.cell.get_abs_kpts([[k, 0, 0] for k in scaled])
                fit = KISDF(self.cell, kpts)
                ref = df.FFTDF(self.cell, kpts)
                k = fit.get_k(self.dm, hermi=0, exxdiv='ewald')
                expected = ref.get_jk(self.dm, hermi=0, with_j=False, exxdiv='ewald')[1]
                assert_allclose(k, expected, atol=1e-5, rtol=0)

    def test_partitions(self):
        self.cell.a = [[4, 0, 0], [.7, 3, 0], [.4, .3, 3]]
        self.cell.build()
        kpts = self.cell.make_kpts([3, 1, 1])
        dm = densities(kpts)
        ref = df.FFTDF(self.cell, kpts).get_jk(dm, hermi=0)
        for partition in ('global', 'voronoi'):
            fit = KISDF(self.cell, kpts, partition=partition)
            assert_allclose(fit.get_jk(dm, hermi=0), ref, atol=1e-5, rtol=0)

        # At half a reciprocal vector the transfer is its own negative.
        half = self.cell.make_kpts([2, 1, 1])
        fit = KISDF(self.cell, half, use_fft=False)
        fit.max_memory = 0
        k = fit.get_k(np.asarray([np.eye(2), np.eye(2)]))
        assert_allclose(k, k.real, atol=1e-13, rtol=0)
        assert_allclose(k, dagger(k), atol=1e-13, rtol=0)

    def test_minimum_image(self):
        # The closest image of atom 0 is displaced by more than one a vector.
        cell = gto.Cell()
        cell.a = np.array([[1., 0, 0], [6., 1., 0], [.2, .3, 2.]])
        cell.unit = 'Bohr'
        cell.atom = 'H 0 0 0; H .5 0 0'
        cell.basis = 'gth-szv'
        cell.verbose = 0
        cell.build()
        xyz = np.array([[3., .48, 0], [3.5, .48, 0]])
        assert_array_equal(_voronoi(cell, xyz), [0, 1])

    def test_grid_symmetry(self):
        cell = gto.M(a=np.eye(3)*3, atom='He 0 0 0', basis='sto-3g',
                     mesh=[7]*3, verbose=0, precision=1e-6)
        kpts = cell.make_kpts([2]*3)
        fit = KISDF(cell, kpts, ratio=2).build()
        grid = np.zeros(cell.mesh, dtype=bool)
        grid.flat[fit.pivots] = True
        assert_array_equal(grid, grid.transpose(1, 2, 0))
        assert_array_equal(grid, np.roll(grid[::-1], 1, axis=0))
        assert_array_equal(fit.pivots, KISDF(cell, kpts, ratio=2).build().pivots)

    def test_ranges(self):
        dm = self.dm[0]
        full = self.fit.get_jk(dm, hermi=0, exxdiv='ewald')
        for omega in (-.11, .11):
            explicit = self.fit.get_jk(dm, hermi=0, omega=omega, exxdiv='ewald')
            ref = self.ref.get_jk(dm, hermi=0, omega=omega, exxdiv='ewald')
            assert_allclose(explicit, ref, atol=1e-5, rtol=0)
            with self.fit.range_coulomb(omega) as fit:
                assert_allclose(fit.get_jk(dm, hermi=0, exxdiv='ewald'), explicit)
                assert_allclose(fit.get_k(dm, hermi=0, omega=0, exxdiv='ewald'), full[1])
                self.assertEqual(self.cell.omega, omega)
            with self.cell.with_range_coulomb(omega):
                assert_allclose(self.fit.get_j(dm, hermi=0), explicit[0])
            self.assertEqual(self.cell.omega, 0)
            assert_allclose(self.fit.get_jk(dm, hermi=0, exxdiv='ewald'), full)
        with self.assertRaises(RuntimeError):
            with self.fit.range_coulomb(-.11):
                raise RuntimeError
        self.assertEqual(self.cell.omega, 0)

    def test_exact_j(self):
        self.fit.exact_j = True
        j = self.fit.get_j(self.dm, hermi=0, omega=-.11)
        self.assertIsNone(self.fit.pivots)
        ref = self.ref.get_jk(self.dm, hermi=0, with_k=False, omega=-.11)[0]
        assert_allclose(j, ref, atol=1e-14, rtol=0)
        vj, vk = self.fit.get_jk(self.dm, hermi=0, omega=-.11)
        assert_allclose(vj, j)
        assert_allclose(vk, self.fit.get_k(self.dm, hermi=0, omega=-.11))

    def test_gamma(self):
        fit = KISDF(self.cell)
        dm = self.dm[0, 0]
        j = fit.get_j(dm, hermi=0)
        self.assertFalse(fit._k)
        self.assertEqual(j.shape, dm.shape)
        self.assertTrue(np.isrealobj(fit.get_k(np.eye(2))))
        fit.exact_j = True
        assert_allclose(fit.get_j(dm, hermi=0), j, atol=1e-6, rtol=0)
        assert_allclose(fit.get_j(1j*dm, hermi=0), 1j*j, atol=1e-6, rtol=0)

    def test_reset(self):
        self.fit.build()
        cell = make_cell()
        cell.mesh = [5]*3
        self.assertIs(self.fit.reset(cell), self.fit)
        self.assertIsNone(self.fit.pivots)
        self.assertFalse(self.fit._k)
        self.fit.build()
        self.fit.mesh = [7]*3
        assert_allclose(self.fit.get_k(self.dm, hermi=0), KISDF(self.cell, self.kpts).get_k(self.dm, hermi=0))
        self.fit.kpts = self.kpts[::-1]
        ref = KISDF(self.cell, self.kpts[::-1])
        assert_allclose(self.fit.get_k(self.dm, hermi=0), ref.get_k(self.dm, hermi=0))

    def test_invalid_inputs(self):
        with self.assertRaises(NotImplementedError):
            self.fit.get_jk(self.dm, kpts=self.kpts[::-1])
        with self.assertRaises(NotImplementedError):
            self.fit.get_jk(self.dm, kpts_band=self.kpts[0])
        with self.assertRaises(ValueError):
            self.fit.get_jk(np.eye(2))
        for opts in (dict(ratio=0), dict(ratio=np.nan), dict(partition='invalid')):
            with self.assertRaises(ValueError):
                KISDF(self.cell, self.kpts, **opts).build()
        self.assertEqual(self.fit.get_jk(self.dm, with_j=False, with_k=False), (None, None))

    def test_hse_response(self):
        for spin in (0, 1):
            cell = make_cell(spin)
            kpts = cell.make_kpts([2, 1, 1])
            results = []
            for backend in (df.FFTDF, KISDF):
                mf = (dft.KUKS if spin else dft.KRKS)(cell, kpts, xc='hse06')
                if spin:
                    mf.nelec = (4, 2)
                mf.with_df = backend(cell, kpts)
                mf.chkfile = None
                mf.conv_tol = 1e-8
                values = [mf.kernel()]
                self.assertTrue(mf.converged)
                for driver in (tdscf.KTDA, tdscf.KTDDFT):
                    td = driver(mf)
                    td.nstates = 1
                    td.kernel()
                    self.assertTrue(td.converged[0][0])
                    values.append(td.e[0][0])
                results.append(values)
            assert_allclose(*results, atol=1e-6, rtol=0)


if __name__ == '__main__':
    unittest.main()
