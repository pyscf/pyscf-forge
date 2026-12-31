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

"""Interpolative separable density fitting for periodic J and K matrices.

At fixed momentum transfer q, fit all AO_k AO_{k-q}* products to the
same interpolation vectors. The sampled AOs X include their Bloch phases.
Exchange is a convolution of X_k D_k X_k^H with the projected Coulomb
matrices V_q, followed by a transformation back to the AO basis.
"""

from contextlib import contextmanager
from numbers import Real

import numpy as np
from scipy import fft as spfft, linalg

from pyscf import __config__, lib
from pyscf.pbc import tools
from pyscf.pbc.df import fft
from pyscf.pbc.lib import kpts_helper
from pyscf.pbc.lib.kpts_helper import KPT_DIFF_TOL
from ._pivots import select_points

METRIC_REG = getattr(__config__, 'pbc_isdf_metric_reg', 1e-12)
POINTS_PER_AO = getattr(__config__, 'pbc_isdf_points_per_ao', 24)


def _mesh_order(cell, kpts):
    """Index a complete Monkhorst-Pack grid relative to its first point."""
    mesh = tools.pbc.get_monkhorst_pack_size(cell, kpts, tol=KPT_DIFF_TOL)
    scaled = cell.get_scaled_kpts(kpts - kpts[0])
    ijk = np.rint(scaled * mesh).astype(int)
    if np.prod(mesh) == len(kpts) and abs(scaled - ijk / mesh).max() < KPT_DIFF_TOL:
        flat = np.ravel_multi_index(ijk.T, mesh, mode='wrap')
        if len(np.unique(flat)) == len(kpts):
            return tuple(mesh), flat.argsort()
    return None, np.arange(len(kpts))


def _transfers(cell, kpts, kmesh):
    """Return q vectors, their negatives and the k - k' lookup for direct sums."""
    if kmesh is None:
        diff = (kpts[:, None] - kpts).reshape(-1, 3)
        scaled = kpts_helper.round_to_fbz(cell.get_scaled_kpts(diff), wrap_around=True)
        _, first, index = kpts_helper.unique(scaled)
        index = index.reshape(len(kpts), -1)
        return diff[first], index.T.ravel()[first], index
    q = cell.make_kpts(kmesh, wrap_around=True, with_gamma_point=True)
    grid = np.indices(kmesh).reshape(3, -1)
    return q, np.ravel_multi_index(-grid, kmesh, mode='wrap'), None


def _kfft(a, mesh, inverse=False):
    transform = spfft.ifftn if inverse else spfft.fftn
    return transform(a.reshape(*mesh, *a.shape[1:]), axes=(0, 1, 2), overwrite_x=True).reshape(a.shape)


def _block_size(max_memory, elements):
    available = (max_memory - lib.current_memory()[0]) * 2**20
    return max(1, int(available // (np.dtype(complex).itemsize * elements)))


def _grams(ao, x, kmesh, index, unique, max_memory):
    """Cross Grams sum_k S_k(g,p) S_{k-q}(g,p)* with S_k = AO_k X_k^H."""
    nk, ng, _ = ao.shape
    p = x.shape[1]
    xh = x.conj().transpose(0, 2, 1)
    # Keep only one of each pair of conjugate q sectors. For tight memory
    # budgets, accumulate a single sector at a time from the same overlaps.
    if kmesh and len(unique) > 1 and _block_size(max_memory, ng * p) > len(unique):
        grams = np.empty((len(unique), ng, p), dtype=complex)
        block = _block_size(max_memory, 3 * nk * p)
        for i, j in lib.prange(0, ng, block):
            overlaps = _kfft(ao[:, i:j] @ xh, kmesh)
            grams[:, i:j] = _kfft(abs(overlaps)**2, kmesh, inverse=True)[unique]
        yield from grams
    else:
        if kmesh is None and len(unique) > 1:
            # Group the irregular pairs once. A generic q can have just one
            # pair, so avoid evaluating all nk overlaps for each such q.
            order = index.ravel().argsort()
            offsets = np.append(0, np.bincount(index.ravel()).cumsum())
        block = _block_size(max_memory, 3 * nk * p)
        for iq in unique:
            if iq == 0:
                left = right = np.arange(nk)
            elif kmesh:
                left = np.arange(nk)
                grid = np.indices(kmesh).reshape(3, -1)
                right = np.ravel_multi_index(grid - grid[:, iq, None], kmesh, mode='wrap')
            else:
                pairs = order[offsets[iq]:offsets[iq + 1]]
                left, right = np.divmod(pairs, nk)
            gram = np.empty((ng, p), dtype=complex)
            for i, j in lib.prange(0, ng, block):
                if iq == 0 or kmesh:
                    s = ao[:, i:j] @ xh
                    a, b = s[left], s[right]
                else:
                    a = ao[left, i:j] @ xh[left]
                    b = ao[right, i:j] @ xh[right]
                gram[i:j] = np.einsum('kgp,kgp->gp', a, b.conj())
            yield gram


def _project(df, gram, coords, q, self_conj):
    """Fit the q-sector products, remove the Bloch phase and project Coulomb."""
    cell, mesh = df.cell, df.mesh
    metric = gram[df.pivots]
    metric[np.diag_indices(len(metric))] += METRIC_REG * metric.diagonal().real.max()
    zeta = linalg.solve(metric, gram.conj().T, assume_a='pos', overwrite_b=True).conj()
    zeta *= np.exp(-1j * (coords @ q))
    freq = spfft.fftn(zeta.reshape(-1, *mesh), axes=(1, 2, 3), overwrite_x=True).reshape(zeta.shape)
    coul = tools.get_coulG(cell, q, mesh=mesh)
    p, ng = freq.shape
    v = np.empty((p, p), dtype=complex)
    for i, j in lib.prange(0, p, _block_size(df.max_memory, ng)):
        v[i:j] = (freq[i:j].conj() * coul) @ freq.T
    v = (v + v.conj().T) * (cell.vol / (2 * ng**2))
    if self_conj:
        v = v.real
    return v, freq[:, 0].real * (cell.vol / ng)


def _exchange(x, xd, kernel, kmesh, index, max_memory):
    """Contract independent blocks of interpolation rows, retaining complex D."""
    nk, p, _ = x.shape
    xh = x.conj().transpose(0, 2, 1)
    out = np.zeros_like(xd, dtype=complex)
    for i, j in lib.prange(0, p, _block_size(max_memory, 3 * nk * p)):
        pair = xd[:, i:j] @ xh
        v = kernel[:, i:j]
        if kmesh:
            pair = _kfft(pair, kmesh)
            pair *= v
            pair = _kfft(pair, kmesh, inverse=True)
        else:
            pair = np.asarray([np.einsum('kpq,kpq->pq', pair, v[row]) for row in index])
        out[:, i:j] = pair @ x
    return xh @ out


class KISDF(fft.FFTDF):
    """Density-matrix J/K for full three-dimensional k-point samples.

    Set ``mf.with_df = KISDF(cell, kpts)`` to use ISDF in SCF and zero-transfer
    response. The FFT mesh is inherited from FFTDF. Increase both mesh and
    ratio to check convergence. Call reset after changing the geometry.
    Projected exchange matrices are stored in memory for each requested
    range. With P points this costs O(nk P^2) on regular meshes and up to
    O(nk^2 P^2) on irregular samples. max_memory controls work blocks.

    Args:
        ratio: Target number of points per AO. Cholesky rank and complete
            symmetry orbits on the grid determine the actual number.
        partition: 'global' or 'voronoi' for separate atom-wise pivots.
        exact_j: Compute J with FFTDF and fit only exchange.
        use_fft: Use cyclic exchange convolution for complete regular meshes.
            Incomplete or irregular samples always use direct summation.
    """

    _keys = {'ratio', 'partition', 'exact_j', 'use_fft', 'pivots', 'kmesh'}

    def __init__(self, cell, kpts=None, *, ratio=POINTS_PER_AO, partition='global',
                 exact_j=False, use_fft=True):
        super().__init__(cell, kpts)
        self.ratio = ratio
        self.partition = partition
        self.exact_j = exact_j
        self.use_fft = use_fft
        self.reset()

    def reset(self, cell=None):
        super().reset(cell)
        self._signature = self._x = self._overlap = self._index = None
        self.pivots = self.kmesh = None
        self._j, self._k, self._madelung = {}, {}, {}
        return self

    @contextmanager
    def range_coulomb(self, omega):
        """Share the geometry and key projected kernels by the actual range."""
        with self.cell.with_range_coulomb(omega):
            yield self

    def _prepare(self):
        kpts = self.kpts.reshape(-1, 3)
        signature = (self.cell, tuple(self.mesh), kpts.tobytes(), self.ratio, self.partition, self.use_fft)
        if self._signature == signature:
            return
        if self.cell.dimension != 3:
            raise NotImplementedError('KISDF requires a three-dimensional periodic cell')
        if not isinstance(self.ratio, Real) or isinstance(self.ratio, bool) or not 0 < self.ratio < np.inf:
            raise ValueError('ratio must be finite and positive')
        if self.partition not in ('global', 'voronoi'):
            raise ValueError("partition must be 'global' or 'voronoi'")
        if not len(kpts):
            raise ValueError('At least one k point is required')
        self.reset()
        self.kmesh, self._order = _mesh_order(self.cell, kpts)
        self._inverse = self._order.argsort()
        self._signature = signature

    def _build(self, with_k):
        self._prepare()
        cell = self.cell
        omega = cell.omega
        if omega in (self._k if with_k else self._j):
            return
        coords = cell.get_uniform_grids(self.mesh)
        kpts = self.kpts.reshape(-1, 3)[self._order]
        ao = np.ascontiguousarray(cell.eval_gto('PBCGTOval', coords, kpts=kpts))
        if self._x is None:
            self.pivots = select_points(cell, self.mesh, coords, ao, self.ratio, self.partition)
            self._x = np.ascontiguousarray(ao[:, self.pivots])
        x = self._x
        if with_k:
            qpts, neg, self._index = _transfers(cell, kpts, self.kmesh)
            unique = np.flatnonzero(np.arange(len(qpts)) <= neg)
            v = np.empty((len(qpts), x.shape[1], x.shape[1]), dtype=complex)
        else:
            qpts, neg, unique = np.zeros((1, 3)), [0], [0]
        grams = _grams(ao, x, self.kmesh, self._index, unique, self.max_memory)
        for iq, gram in zip(unique, grams):
            matrix, weights = _project(self, gram, coords, qpts[iq], iq == neg[iq])
            if iq == 0:
                self._j[omega] = matrix
                # The FFTDF Ewald term acts on the G=0 component of the fit.
                if self._overlap is None:
                    self._overlap = x.conj().transpose(0, 2, 1) @ (weights[:, None] * x)
            if with_k:
                v[iq] = matrix
                v[neg[iq]] = matrix.conj()
        if with_k:
            if self.kmesh and self.use_fft:
                v = _kfft(v, self.kmesh)
            elif self.kmesh:
                grid = np.indices(self.kmesh).reshape(3, -1)
                self._index = np.ravel_multi_index(grid[:, :, None] - grid[:, None], self.kmesh, mode='wrap')
            v /= len(kpts)
            self._k[omega] = v

    def build(self):
        super().build()
        self._build(True)
        return self

    def get_jk(self, dm_kpts, hermi=1, kpts=None, kpts_band=None,
               with_j=True, with_k=True, omega=None, exxdiv=None):
        """Apply J and K independently to (..., nkpts, nao, nao) densities.

        Positive omega selects long range, negative selects short range,
        zero selects the bare interaction and None follows cell.omega.
        Exchange cutoffs other than None or 'ewald' are handled by FFTDF.
        """
        if not (with_j or with_k):
            return None, None
        installed = self.kpts.reshape(-1, 3)
        if kpts_band is not None:
            raise NotImplementedError('KISDF does not support band k points')
        if kpts is not None:
            kpts = np.asarray(kpts).reshape(-1, 3)
            if kpts.shape != installed.shape or not np.allclose(kpts, installed, rtol=0, atol=KPT_DIFF_TOL):
                raise NotImplementedError('KISDF requires the installed k points in their original order')
        if omega is not None:
            with self.range_coulomb(omega):
                return self.get_jk(dm_kpts, hermi, with_j=with_j, with_k=with_k, exxdiv=exxdiv)
        if with_k and exxdiv not in (None, 'ewald'):
            return super().get_jk(dm_kpts, hermi, installed, None, with_j, with_k, exxdiv=exxdiv)
        dm = np.asarray(dm_kpts)
        nk, nao = len(installed), self.cell.nao
        if dm.shape[-2:] != (nao, nao) or (nk != 1 and dm.shape[-3:-2] != (nk,)):
            raise ValueError('Expected (..., nkpts, nao, nao) density matrices')
        dms = dm.reshape(-1, nk, nao, nao)
        vj = vk = None
        if with_j and self.exact_j:
            if not hermi and np.iscomplexobj(dm) and kpts_helper.is_zero(installed):
                # FFTDF assumes real charge densities at Gamma.
                parts = np.concatenate((dms.real, dms.imag))
                j = super().get_jk(parts, hermi, installed, with_k=False)[0]
                real, imag = np.split(j, 2)
                vj = real + 1j * imag
            else:
                vj = super().get_jk(dms, hermi, installed, with_k=False)[0]
            if not with_k:
                return vj.reshape(dm.shape), None
        self._build(with_k)
        x = self._x
        xh = x.conj().transpose(0, 2, 1)
        omega = self.cell.omega
        if with_j and not self.exact_j:
            vj = np.empty_like(dms, dtype=complex)
        if with_k:
            vk = np.empty_like(dms, dtype=complex)
            if exxdiv == 'ewald' and omega not in self._madelung:
                self._madelung[omega] = tools.pbc.madelung(self.cell, installed)
        for i, d in enumerate(dms):
            d = d[self._order]
            xd = x @ d
            if with_j and not self.exact_j:
                rho = np.einsum('kpi,kpi->p', xd, x.conj()) / nk
                potential = self._j[omega] @ rho
                vj[i] = (xh @ (potential[:, None] * x))[self._inverse]
            if with_k:
                k = _exchange(x, xd, self._k[omega], self.kmesh if self.use_fft else None,
                              self._index, self.max_memory)
                if exxdiv == 'ewald':
                    if self.kmesh is None:
                        # Include every k' with zero transfer modulo a reciprocal vector.
                        d = np.einsum('kl,lij->kij', self._index == 0, d)
                    k += self._madelung[omega] * (self._overlap @ d @ self._overlap)
                vk[i] = k[self._inverse]

        def restore(value):
            if value is not None:
                if np.isrealobj(x) and np.isrealobj(dm):
                    value = value.real
                return value.reshape(dm.shape)

        return restore(vj), restore(vk)

    def get_j(self, dm_kpts, hermi=1, kpts=None, kpts_band=None, omega=None):
        return self.get_jk(dm_kpts, hermi, kpts, kpts_band, with_k=False, omega=omega)[0]

    def get_k(self, dm_kpts, hermi=1, kpts=None, kpts_band=None, omega=None, exxdiv=None):
        return self.get_jk(dm_kpts, hermi, kpts, kpts_band, with_j=False, omega=omega, exxdiv=exxdiv)[1]
