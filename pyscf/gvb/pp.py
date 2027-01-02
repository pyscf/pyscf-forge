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

# Authors:
#          Shirong Wang <srwang20@fudan.edu.cn>

'''Perfect-pairing GVB wavefunction and pair-CI solver.

References:
    F. W. Bobrowicz and W. A. Goddard III, "The Self-Consistent Field
    Equations for Generalized Valence Bond and Open-Shell Restricted
    Hartree-Fock Wave Functions", in Methods of Electronic Structure Theory,
    Modern Theoretical Chemistry Vol. 3, ed. H. F. Schaefer III (Plenum Press,
    New York, 1977), pp. 79-127.
'''

import numpy
import scipy.linalg
import scipy.optimize
from pyscf import lib
from pyscf.lib import logger


def _f_delta_pi(theta, npair):
    '''Natural-orbital occupation matrices for closed-shell GVB-PP pairs.

    This helper is retained for the closed-shell formulas and tests.
    '''
    theta = numpy.asarray(theta, dtype=float)
    c = numpy.cos(theta)
    s = numpy.sin(theta)
    f = numpy.empty(2 * npair)
    f[0::2] = c * c
    f[1::2] = s * s

    delta = numpy.diag(f * f)
    pi = numpy.diag(f)
    for k in range(npair):
        i = 2 * k
        j = i + 1
        delta[i, j] = delta[j, i] = f[i] * f[j]
        pi[i, j] = pi[j, i] = -c[k] * s[k]
    return f, delta, pi


def _active_terms(theta, npair, nopen=0):
    '''Build active-space occupation and pairing terms.

    Active orbitals are ordered as adjacent pairs (g_0, u_0, g_1, u_1, ...)
    followed by the nopen singly occupied alpha orbitals.

    Returns:
        n : spatial occupation, length ncas
        a : alpha occupation, length ncas
        b : beta occupation, length ncas
        pi : pair coherence matrix, shape (ncas, ncas)
        unit : unit index for each active orbital
    '''
    theta = numpy.asarray(theta, dtype=float)
    c = numpy.cos(theta)
    s = numpy.sin(theta)
    ncas = 2 * npair + nopen
    n = numpy.zeros(ncas)
    a = numpy.zeros(ncas)
    b = numpy.zeros(ncas)
    pi = numpy.zeros((ncas, ncas))
    unit = numpy.empty(ncas, dtype=int)

    for k in range(npair):
        i = 2 * k
        j = i + 1
        f_i = c[k] * c[k]
        f_j = s[k] * s[k]
        n[i] = 2.0 * f_i
        n[j] = 2.0 * f_j
        a[i] = b[i] = f_i
        a[j] = b[j] = f_j
        pi[i, i] = f_i
        pi[j, j] = f_j
        pi[i, j] = pi[j, i] = -c[k] * s[k]
        unit[i] = unit[j] = k

    for m in range(nopen):
        i = 2 * npair + m
        n[i] = 1.0
        a[i] = 1.0
        b[i] = 0.0
        unit[i] = npair + m
    return n, a, b, pi, unit


def _energy_from_terms(n, a, b, pi, unit, hdiag, J, K):
    mask = (unit[:, None] != unit[None, :]).astype(float)
    energy = numpy.dot(n, hdiag)
    energy += numpy.sum(pi * K)
    energy += 0.5 * numpy.sum(mask * numpy.outer(n, n) * J)
    energy -= 0.5 * numpy.sum(
        mask * (numpy.outer(a, a) + numpy.outer(b, b)) * K)
    return energy


def _energy(theta, hdiag, J, K, npair, nopen=0):
    n, a, b, pi, unit = _active_terms(theta, npair, nopen)
    return _energy_from_terms(n, a, b, pi, unit, hdiag, J, K)


def _energy_and_grad(theta, hdiag, J, K, npair, nopen=0):
    n, a, b, pi, unit = _active_terms(theta, npair, nopen)
    mask = (unit[:, None] != unit[None, :]).astype(float)
    energy = _energy_from_terms(n, a, b, pi, unit, hdiag, J, K)

    c = numpy.cos(theta)
    s = numpy.sin(theta)
    grad = numpy.empty(npair)
    for k in range(npair):
        i = 2 * k
        j = i + 1
        d_n_i = -4.0 * c[k] * s[k]
        d_n_j = 4.0 * c[k] * s[k]
        d_f_i = -2.0 * c[k] * s[k]
        d_f_j = 2.0 * c[k] * s[k]

        dn = numpy.zeros_like(n)
        dn[i] = d_n_i
        dn[j] = d_n_j

        df = numpy.zeros_like(n)
        df[i] = d_f_i
        df[j] = d_f_j

        dpi = numpy.zeros_like(pi)
        dpi[i, i] = d_f_i
        dpi[j, j] = d_f_j
        # d(-c s)/dtheta = -(c^2 - s^2) = s^2 - c^2
        dpi[i, j] = dpi[j, i] = s[k] * s[k] - c[k] * c[k]

        grad[k] = numpy.dot(dn, hdiag)
        grad[k] += numpy.sum(dpi * K)
        grad[k] += numpy.sum(mask * numpy.outer(dn, n) * J)
        grad[k] -= numpy.sum(mask * numpy.outer(df, a + b) * K)
    return energy, grad


def _solve_pair_by_pair(theta0, hdiag, J, K, npair, nopen, conv_tol,
                        max_cycle):
    '''GAMESS-style iterative pair-by-pair 2x2 CI optimization.'''
    theta = numpy.clip(numpy.asarray(theta0, dtype=float).copy(),
                       0.0, 0.5 * numpy.pi)
    if npair == 0:
        energy, grad = _energy_and_grad(
            theta, hdiag, J, K, 0, nopen)
        return theta, energy, grad, True

    converged = False
    for _ in range(max_cycle):
        max_change = 0.0
        for k in range(npair):
            i = 2 * k
            j = i + 1
            old = theta[k]

            # Diagonal entries are the energies with the pair fixed at
            # (g_k^2) and (u_k^2), respectively.  The off-diagonal coupling
            # is -K_ij in the convention |G_k> = c|g^2> - s|u^2>.
            theta[k] = 0.0
            e0 = _energy(theta, hdiag, J, K, npair, nopen)
            theta[k] = 0.5 * numpy.pi
            e1 = _energy(theta, hdiag, J, K, npair, nopen)

            off = -0.5 * (K[i, j] + K[j, i])
            pair_h = numpy.array([[e0, off], [off, e1]])
            _, vecs = scipy.linalg.eigh(pair_h)
            vec = vecs[:, 0]
            if vec[0] < 0.0:
                vec = -vec
            new_theta = numpy.arctan2(vec[1], vec[0])
            new_theta = numpy.clip(new_theta, 0.0, 0.5 * numpy.pi)

            change = max(abs(numpy.cos(new_theta) - numpy.cos(old)),
                         abs(numpy.sin(new_theta) - numpy.sin(old)))
            max_change = max(max_change, change)
            theta[k] = new_theta

        if max_change < conv_tol:
            converged = True
            break

    energy, grad = _energy_and_grad(theta, hdiag, J, K, npair, nopen)
    return theta, energy, grad, converged


class PairCISolver(lib.StreamObject):
    '''GVB-PP pair-CI solver in a fixed active-orbital basis.

    The wavefunction is a product of singlet geminals

        |G_k> = c_k |g_k^2> - s_k |u_k^2>,  c_k^2 + s_k^2 = 1,

    optionally multiplied by nopen high-spin singly occupied alpha orbitals.
    The solver optimizes the pair angles with an analytic gradient (L-BFGS-B)
    or a GAMESS-style iterative pair-by-pair 2x2 diagonalization.

    Args:
        mol : gto.Mole or None
            Molecule object used for stdout/verbose settings.
        npair : int or None
            Number of singlet pairs.  If omitted in :meth:`kernel`, it is
            inferred from the active-space orbital dimension and ``nopen``.
        nopen : int, default 0
            Number of high-spin singly occupied alpha orbitals following the
            pair orbitals in the active space.

    Attributes:
        ci : ndarray
            Pair-CI coefficients with shape ``(npair, 2)``, rows
            ``(c_k, s_k)``.
        f : ndarray
            Spatial occupation numbers of active orbitals, length
            ``2 * npair + nopen``.
        alpha_occ, beta_occ : ndarray
            Spin-resolved active orbital occupations, each length
            ``2 * npair + nopen``.
        pi : ndarray
            Pair coherence matrix in the active-space basis.
        unit_id : ndarray
            Integer unit label for each active orbital: pair index for pair
            orbitals, followed by ``npair + m`` for open orbital ``m``.
        e_active : float
            Optimized active-space energy excluding the core energy.
        converged : bool
            Whether the pair-angle optimization succeeded.
        conv_tol : float
            Pair-CI energy and gradient convergence tolerance.
        max_cycle : int
            Maximum iterations for the pair-angle optimizer.
        solver : str
            Pair-CI optimization algorithm.  ``'lbfgs'`` uses bounded
            L-BFGS-B with an analytic gradient.  ``'pair'`` uses a
            GAMESS-style iterative pair-by-pair 2x2 diagonalization.
    '''

    conv_tol = 1e-8
    max_cycle = 100
    solver = 'lbfgs'

    _keys = {
        'conv_tol', 'max_cycle', 'solver', 'mol', 'npair', 'nopen', 'ci',
        'f', 'alpha_occ', 'beta_occ', 'pi', 'unit_id', 'e_active',
        'converged',
    }

    def __init__(self, mol=None, npair=None, nopen=0):
        if mol is None:
            self.verbose = logger.NOTE
            self.max_memory = lib.param.MAX_MEMORY
        else:
            self.stdout = mol.stdout
            self.verbose = mol.verbose
            self.max_memory = mol.max_memory
        self.mol = mol
        self.npair = npair
        self.nopen = int(nopen)
        self.solver = 'lbfgs'
        self.ci = None
        self.f = None
        self.alpha_occ = None
        self.beta_occ = None
        self.pi = None
        self.unit_id = None
        self.e_active = None
        self.converged = False

    def _initial_theta(self, ci0):
        if self.npair == 0:
            return numpy.empty(0)
        if ci0 is not None:
            ci = numpy.asarray(ci0, dtype=float)
            if ci.shape != (self.npair, 2):
                raise ValueError(
                    'ci0 must have shape (npair, 2), got %s' % (ci.shape,))
            norm = numpy.linalg.norm(ci, axis=1)
            if numpy.any(abs(norm - 1.0) > 1e-8):
                raise ValueError('Pair CI coefficients must be normalized')
            theta = numpy.arctan2(ci[:, 1], ci[:, 0])
            return numpy.clip(theta, 0.0, 0.5 * numpy.pi)
        if self.ci is not None:
            return self._initial_theta(self.ci)
        # GAMESS default CICOEF = (0.90, -0.20), normalized by CIEXPR.
        return numpy.full(self.npair, numpy.arctan2(0.2, 0.9))

    def _set_theta(self, theta):
        n, a, b, pi, unit = _active_terms(theta, self.npair, self.nopen)
        self.f = n
        self.alpha_occ = a
        self.beta_occ = b
        self.pi = pi
        self.unit_id = unit

    def _optimize_hjk(self, hdiag, J, K, ci0=None, verbose=None):
        log = logger.new_logger(self, verbose)
        theta0 = self._initial_theta(ci0)
        if self.npair == 0:
            theta = theta0
            energy, grad = _energy_and_grad(theta, hdiag, J, K, 0, self.nopen)
            self.converged = True
        elif self.solver == 'pair':
            theta, energy, grad, self.converged = _solve_pair_by_pair(
                theta0, hdiag, J, K, self.npair, self.nopen,
                self.conv_tol, self.max_cycle)
        elif self.solver == 'lbfgs':
            bounds = [(0.0, 0.5 * numpy.pi)] * self.npair
            res = scipy.optimize.minimize(
                _energy_and_grad, theta0,
                args=(hdiag, J, K, self.npair, self.nopen),
                jac=True, method='L-BFGS-B', bounds=bounds,
                options={'gtol': self.conv_tol, 'ftol': self.conv_tol,
                         'maxiter': self.max_cycle})
            theta = numpy.clip(res.x, 0.0, 0.5 * numpy.pi)
            energy = float(res.fun)
            grad = res.jac
            grad_norm = numpy.linalg.norm(grad)
            self.converged = bool(
                res.success or grad_norm <= max(self.conv_tol, 1e-7))
        else:
            raise ValueError('Unknown pair-CI solver %r' % (self.solver,))

        self.e_active = float(energy)
        self.ci = numpy.column_stack((numpy.cos(theta), numpy.sin(theta)))
        self._set_theta(theta)
        log.debug('GVB pair CI: E = %.15g  |g| = %.3g  converged = %s',
                  energy, numpy.linalg.norm(grad), self.converged)
        return float(energy), grad

    def kernel_pair_integrals(self, hdiag, J, K, ci0=None, verbose=None):
        '''Optimize pair angles from diagonal one-electron and pair J/K integrals.

        ``hdiag`` has length ``2 * npair + nopen``; ``J[p, q] = (pp|qq)``
        and ``K[p, q] = (pq|qp)`` in the active-orbital ordering.

        Returns:
            (e_active, ci) optimized active-space energy and pair coefficients.
        '''
        hdiag = numpy.asarray(hdiag, dtype=float)
        J = numpy.asarray(J, dtype=float)
        K = numpy.asarray(K, dtype=float)
        norb = hdiag.shape[0]
        if self.npair is None:
            if norb < self.nopen or (norb - self.nopen) % 2 != 0:
                raise ValueError('Invalid active space for GVB-PP')
            self.npair = (norb - self.nopen) // 2
        if norb != 2 * self.npair + self.nopen:
            raise ValueError(
                'Expected %d active orbitals, got %d'
                % (2 * self.npair + self.nopen, norb))
        energy, _ = self._optimize_hjk(hdiag, J, K, ci0=ci0, verbose=verbose)
        return energy, self.ci

    def kernel(self, h1eff, eri_cas, ci0=None, ecore=0.0,
               verbose=None, **kwargs):
        '''Optimize pair angles for fixed active-space orbitals.

        Args:
            h1eff : ndarray
                Effective one-electron Hamiltonian in the active space.
            eri_cas : ndarray
                Active-space two-electron integrals in chemist notation.
                The number of active orbitals is inferred from its shape.
            ci0 : ndarray or None
                Initial pair-CI coefficients with shape ``(npair, 2)``.
            ecore : float
                Core energy added to the returned total energy.
            verbose : int or None
                Logging level.

        Returns:
            (e_tot, ci) total energy including ``ecore`` and optimized pair
            coefficients.
        '''
        ncas = eri_cas.shape[0]
        if eri_cas.shape != (ncas, ncas, ncas, ncas):
            raise ValueError('eri_cas has unexpected shape %s' % (eri_cas.shape,))
        if self.npair is None:
            if ncas < self.nopen or (ncas - self.nopen) % 2 != 0:
                raise ValueError('Invalid active space for GVB-PP')
            self.npair = (ncas - self.nopen) // 2
        if ncas != 2 * self.npair + self.nopen:
            raise ValueError('eri_cas has %d orbitals, expected 2*npair+nopen=%d'
                             % (ncas, 2 * self.npair + self.nopen))

        hdiag = numpy.diag(h1eff).copy()
        J = numpy.einsum('iijj->ij', eri_cas)
        K = numpy.einsum('ijji->ij', eri_cas)
        energy, _ = self._optimize_hjk(hdiag, J, K, ci0=ci0, verbose=verbose)
        return float(energy) + ecore, self.ci

    def make_rdm12(self, ci=None):
        '''Build active-space 1- and 2-RDMs for the pair-CI wavefunction.

        Args:
            ci : ndarray or None
                Pair-CI coefficients with shape ``(npair, 2)``.  Defaults to
                ``self.ci``.  A 1D array of pair angles is also accepted.

        Returns:
            (rdm1, rdm2) active-space 1- and 2-RDMs in the MO basis.
        '''
        if ci is None:
            ci = self.ci
        if ci is None:
            raise ValueError('Pair CI coefficients are not available')
        ci = numpy.asarray(ci, dtype=float)
        if ci.size == 0:
            theta = numpy.empty(0)
            npair = 0
        elif ci.ndim == 1:
            theta = ci
            npair = len(theta)
        else:
            theta = numpy.arctan2(ci[:, 1], ci[:, 0])
            npair = len(theta)

        nopen = self.nopen
        ncas = 2 * npair + nopen
        n, a, b, pi, unit = _active_terms(theta, npair, nopen)
        rdm1 = numpy.diag(n)
        rdm2 = numpy.zeros((ncas, ncas, ncas, ncas))

        # Same-pair contributions (geminal diagonal and coherence).
        for k in range(npair):
            i = 2 * k
            j = i + 1
            rdm2[i, i, i, i] += n[i]
            rdm2[j, j, j, j] += n[j]
            val = 2.0 * pi[i, j]
            rdm2[i, j, i, j] += val
            rdm2[j, i, j, i] += val

        # Cross-unit contributions.
        mask = unit[:, None] != unit[None, :]
        ii, jj = numpy.where(mask)
        rdm2[ii, ii, jj, jj] += n[ii] * n[jj]
        rdm2[ii, jj, jj, ii] -= (a[ii] * a[jj] + b[ii] * b[jj])
        return rdm1, rdm2

    def make_rdm1(self, ci=None):
        '''Return the active-space 1-RDM in the MO basis.'''
        return self.make_rdm12(ci)[0]

    def spin_square(self, ci=None):
        '''Return ``(S^2, S)`` for the high-spin open-shell GVB state.'''
        s = 0.5 * self.nopen
        return s * (s + 1.0), s
