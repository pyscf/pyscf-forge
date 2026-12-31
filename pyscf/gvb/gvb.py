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

'''Generalized valence bond (perfect pairing) SCF.

References:
    F. W. Bobrowicz and W. A. Goddard III, "The Self-Consistent Field
    Equations for Generalized Valence Bond and Open-Shell Restricted
    Hartree-Fock Wave Functions", in Methods of Electronic Structure Theory,
    Modern Theoretical Chemistry Vol. 3, ed. H. F. Schaefer III (Plenum Press,
    New York, 1977), pp. 79-127.
    G. Chaban, M. W. Schmidt, and M. S. Gordon, "Approximate second order
    method for orbital optimization of SCF and MCSCF wavefunctions",
    Theor. Chem. Acc. 97, 88-95 (1997).
'''

from functools import reduce
import numpy
import scipy.linalg

from pyscf import lib
from pyscf import scf
from pyscf.lib import logger
from pyscf.mcscf import casci
from pyscf.mcscf import mc1step
from pyscf.mcscf import mc_ao2mo
from pyscf.mcscf import df as mcdf
from pyscf.gvb.pp import PairCISolver
from pyscf.gvb.guess import build_rhf_guess, build_uno_guess

expmat = scipy.linalg.expm


class GVB(lib.StreamObject):
    '''Perfect-pairing GVB wavefunction.

    The active space contains ``2 * npair`` pair orbitals, ordered as adjacent
    pairs ``(g_k, u_k)``, followed by ``nopen`` high-spin singly occupied
    alpha orbitals.  Each pair is a singlet geminal

        |G_k> = c_k |g_k^2> - s_k |u_k^2>.

    Closed-shell (``nopen = 0``) and high-spin open-shell (``nopen = mol.spin``)
    systems are supported.

    Orbital ordering in ``mo_coeff`` is:

    - ``0 : ncore``: inactive doubly occupied orbitals,
    - ``ncore : ncore + 2*npair``: active pair orbitals ``(g_k, u_k)``,
    - ``ncore + 2*npair : ncore + 2*npair + nopen``: singly occupied alpha
      orbitals,
    - remaining columns: inactive virtual orbitals.

    Args:
        mf : RHF, ROHF, or UHF object
            A converged SCF reference object.  The reference type selects
            the initial guess: RHF/ROHF uses the RHF-based guess, and UHF
            uses the UNO guess.
        npair : int, optional
            Number of GVB pairs.  If omitted, it is inferred from the electron
            count together with ``ncore`` and ``nopen``.  Use
            :func:`pyscf.gvb.estimate_npair` to estimate it from the
            minimal-basis rule.
        ncore : int, optional
            Number of inactive doubly occupied orbitals.  If omitted, it is
            inferred from the electron count and ``npair``.
        nopen : int, optional
            Number of high-spin singly occupied alpha orbitals.  Defaults to
            ``mol.spin`` and must equal ``mol.spin``.
        mo_coeff : ndarray, optional
            Explicit orbital coefficients in the GVB internal ordering.  When
            supplied, the initial guess machinery is skipped.
        ci : ndarray, optional
            Initial pair-CI coefficients with shape ``(npair, 2)``; each row is
            ``(c_k, s_k)`` and is normalized internally.  When omitted, the
            pair-CI solver starts from a weak-correlation guess.
        init_guess : str or None, default 'auto'
            Initial orbital guess mode.  ``'auto'`` (alias ``'loc'``) uses the
            RHF-based localized transition-dipole guess for RHF/ROHF
            references and the UNO guess for UHF references.  ``'canonical'``
            (also ``None`` or ``'none'``) uses canonical RHF/ROHF orbitals
            with reverse-ordered active virtuals.  If the selected guess
            fails, the canonical guess is used with a warning when possible.
        localize : str or None, default 'pm'
            Localization method for active occupied and active virtual spaces
            in the RHF-based and UNO guesses.  Supported values are ``'pm'``
            (Pipek-Mezey), ``'boys'`` (Boys), and ``None`` (no localization).
        minimal_basis : str, default 'sto-6g'
            Minimal basis used to project active virtual orbitals in the
            RHF-based guess.
        pair_method : str, default 'tdm'
            Pairing method for localized orbitals.  Currently only ``'tdm'``
            (transition-dipole assignment) is supported.
        ci_solver : str, default 'lbfgs'
            Pair-CI optimization algorithm.  ``'lbfgs'`` uses bounded
            L-BFGS-B with an analytic gradient.  ``'pair'`` uses a
            GAMESS-style iterative pair-by-pair 2x2 diagonalization.

    Attributes:
        ncore : int
            Number of inactive doubly occupied orbitals.
        npair : int
            Number of GVB pairs.
        nopen : int
            Number of high-spin singly occupied orbitals.
        ncas : int
            Number of active orbitals, ``2 * npair + nopen``.
        nelecas : tuple of (int, int)
            Derived active alpha and beta electron counts,
            ``(npair + nopen, npair)``.  Kept as an attribute for
            compatibility with PySCF's MCSCF second-order optimizer routines.
        mo_coeff : ndarray
            Final orbital coefficients in the GVB ordering described above.
        mo_occ : ndarray
            Spatial natural-orbital occupations in the final MO basis.  Values
            are 2 for inactive core orbitals, ``2*c_k**2`` and ``2*s_k**2``
            for the two orbitals of pair ``k``, 1 for open-shell orbitals,
            and 0 for inactive virtuals.
        mo_energy : ndarray
            Diagonal Fock energies in the final MO basis.
        ci : ndarray
            Pair-CI coefficients with shape ``(npair, 2)``, rows
            ``(c_k, s_k)``.
        e_tot : float
            Total GVB energy after :meth:`kernel`.
        e_gvb : float
            Active-space GVB energy excluding the core energy.
        e_cas : float
            Alias of ``e_gvb`` kept for compatibility with CASSCF-style
            output.
        converged : bool
            Whether the macro-iteration loop converged.
        fcisolver : PairCISolver
            Pair-CI solver object; its ``f``, ``alpha_occ``, ``beta_occ``,
            ``pi``, and ``unit_id`` attributes describe the final active-space
            occupation and pairing terms.
        with_df : DF object or None
            Density-fitting object used for J/K and active-space integrals.
        ci_solver : str
            Pair-CI solver selected for ``fcisolver.solver``.
        guess_info : dict or None
            Diagnostics for the selected initial guess.  Contains ``scheme``
            (``'rhf'``, ``'uno'``, ``'canonical'``, or ``'user'``),
            ``pairs``, ``tdm``, and scheme-specific diagnostics such as
            ``singular_values`` for the RHF guess or ``uno_occ`` for the UNO
            guess.  For a canonical or failed guess, ``scheme`` is
            ``'canonical'`` and an optional ``error`` key records the failure
            reason.
        conv_tol, conv_tol_grad : float
            Energy and orbital-gradient convergence thresholds.
        max_cycle, max_cycle_ci : int
            Maximum macro-iterations and pair-CI optimization cycles.
        ci_conv_tol : float
            Pair-CI optimization tolerance.
        max_stepsize : float
            Maximum orbital-rotation step size in the second-order optimizer.
        ah_*, kf_*, scale_restoration, small_rot_tol : float or int
            Second-order CIAH optimizer controls forwarded from PySCF's MCSCF
            machinery.
    '''

    conv_tol = 1e-8
    conv_tol_grad = 1e-4
    max_cycle = 50
    max_cycle_ci = 100
    ci_conv_tol = 1e-8
    max_stepsize = 0.05
    ah_level_shift = 1e-8
    ah_conv_tol = 1e-12
    ah_max_cycle = 30
    ah_lindep = 1e-14
    ah_start_tol = 2.5
    ah_start_cycle = 3
    ah_grad_trust_region = 3.0
    kf_interval = 5
    kf_trust_region = 5
    scale_restoration = 0.5
    small_rot_tol = 1e-4

    _keys = {
        'ncore', 'npair', 'nopen', 'ncas', 'nelecas', 'mol', 'mo_coeff',
        'mo_occ', 'mo_energy', 'ci', 'e_tot', 'e_gvb', 'e_cas', 'converged',
        'conv_tol', 'conv_tol_grad', 'max_cycle', 'max_cycle_ci',
        'ci_conv_tol', 'max_stepsize', 'ah_level_shift', 'ah_conv_tol',
        'ah_max_cycle', 'ah_lindep', 'ah_start_tol', 'ah_start_cycle',
        'ah_grad_trust_region', 'kf_interval', 'kf_trust_region',
        'scale_restoration', 'small_rot_tol', 'with_df', 'max_memory',
        'verbose', 'stdout', 'callback', 'chkfile', 'fcisolver',
        'init_guess', 'localize', 'minimal_basis', 'pair_method',
        'ci_solver', 'guess_info',
    }

    def __init__(self, mf, npair=None, ncore=None, nopen=None,
                 mo_coeff=None, ci=None, init_guess='auto', localize='pm',
                 minimal_basis='sto-6g', pair_method='tdm',
                 ci_solver='lbfgs'):
        if nopen is None:
            nopen = int(mf.mol.spin)
        nopen = int(nopen)
        if nopen < 0:
            raise ValueError('nopen must be non-negative')
        if nopen != mf.mol.spin:
            raise ValueError('nopen must equal mol.spin for high-spin GVB')

        self._scf = mf
        self.mol = mf.mol
        self.stdout = mf.stdout
        self.verbose = mf.verbose
        self.max_memory = mf.max_memory
        self.callback = None
        self.chkfile = getattr(mf, 'chkfile', None)
        self.with_df = getattr(mf, 'with_df', None)
        if init_guess == 'loc':
            init_guess = 'auto'
        if init_guess not in (None, 'none', 'canonical', 'auto'):
            raise ValueError('Unknown init_guess %r' % (init_guess,))
        self.init_guess = init_guess
        self.localize = localize
        self.minimal_basis = minimal_basis
        self.pair_method = pair_method
        self.ci_solver = ci_solver
        self.guess_info = None

        nelec = self.mol.nelectron
        if nelec < nopen or (nelec - nopen) % 2 != 0:
            raise ValueError('Inconsistent electron count and nopen')
        if npair is None:
            if ncore is None:
                npair = (nelec - nopen) // 2
                ncore = 0
            else:
                rem = nelec - nopen - 2 * ncore
                if rem < 0 or rem % 2 != 0:
                    raise ValueError('Inconsistent electron count and ncore')
                npair = rem // 2
        elif ncore is None:
            rem = nelec - nopen - 2 * npair
            if rem < 0 or rem % 2 != 0:
                raise ValueError('Inconsistent electron count and npair')
            ncore = rem // 2
        if ncore < 0 or npair < 0:
            raise ValueError('ncore and npair must be non-negative')
        if 2 * ncore + 2 * npair + nopen != nelec:
            raise ValueError('2*ncore + 2*npair + nopen must equal mol.nelectron')
        self.ncore = int(ncore)
        self.npair = int(npair)
        self.nopen = int(nopen)
        self.ncas = 2 * self.npair + self.nopen
        self.nelecas = (self.npair + self.nopen, self.npair)

        if mo_coeff is None:
            if mf.mo_coeff is None or mf.e_tot == 0:
                mf.kernel()
            is_uhf = (isinstance(mf.mo_coeff, (tuple, list)) or
                      numpy.ndim(mf.mo_coeff) == 3)
            fallback_mf = mf
            if self.init_guess in (None, 'none', 'canonical'):
                if is_uhf:
                    raise NotImplementedError(
                        'Canonical guess requires an RHF/ROHF reference')
                self.guess_info = {'scheme': 'canonical'}
            elif is_uhf:
                try:
                    mo_coeff, self.guess_info = build_uno_guess(
                        self.mol, mf, self.ncore, self.npair, self.nopen,
                        localize=self.localize,
                        verbose=self.verbose)
                except Exception as exc:
                    logger.new_logger(self, self.verbose).warn(
                        'UNO GVB initial guess failed (%s); '
                        'falling back to canonical pairing', exc)
                    self.guess_info = {'scheme': 'canonical',
                                       'error': str(exc)}
                    mo_coeff = None
                    if self.mol.spin != 0:
                        fallback_mf = scf.ROHF(self.mol)
                    else:
                        fallback_mf = scf.RHF(self.mol)
                    fallback_mf.verbose = 0
                    fallback_mf.kernel()
            else:
                try:
                    mo_coeff, self.guess_info = build_rhf_guess(
                        self.mol, mf, self.ncore, self.npair, self.nopen,
                        localize=self.localize,
                        minimal_basis=self.minimal_basis,
                        pair_method=self.pair_method,
                        verbose=self.verbose)
                except Exception as exc:
                    logger.new_logger(self, self.verbose).warn(
                        'RHF-based GVB initial guess failed (%s); '
                        'falling back to canonical pairing', exc)
                    self.guess_info = {'scheme': 'canonical',
                                       'error': str(exc)}
                    mo_coeff = None
            if mo_coeff is None:
                mo_coeff = fallback_mf.mo_coeff.copy()
                # Canonical fallback ordering: core, interleaved pair
                # (occupied, reverse-ordered virtual), open shells, remaining
                # virtuals.
                nmo = mo_coeff.shape[1]
                occ = getattr(fallback_mf, 'mo_occ', None)
                if occ is None or numpy.ndim(occ) != 1 or len(occ) != nmo:
                    dbl = list(range(self.ncore + self.npair))
                    sing = list(range(self.ncore + self.npair,
                                      self.ncore + self.npair + self.nopen))
                    virt = list(range(self.ncore + self.npair + self.nopen,
                                      nmo))
                else:
                    occ = numpy.asarray(occ)
                    dbl = [i for i in range(nmo) if occ[i] > 1.5]
                    sing = [i for i in range(nmo) if 0.5 < occ[i] < 1.5]
                    virt = [i for i in range(nmo) if occ[i] < 0.5]
                if (len(dbl) < self.ncore + self.npair or
                        len(sing) < self.nopen or len(virt) < self.npair):
                    raise ValueError(
                        'Reference occupations do not match GVB space')
                core = dbl[:self.ncore]
                pair_g = dbl[self.ncore:self.ncore + self.npair]
                open_orbs = sing[:self.nopen]
                pair_u = virt[:self.npair]
                order = list(core)
                for k in range(self.npair):
                    order.append(pair_g[k])
                    order.append(pair_u[self.npair - 1 - k])
                order.extend(open_orbs)
                order.extend(virt[self.npair:])
                used = set(order)
                order.extend(i for i in range(nmo) if i not in used)
                mo_coeff = mo_coeff[:, order]
        else:
            self.guess_info = {'scheme': 'user'}
        self.mo_coeff = numpy.asarray(mo_coeff, dtype=float).copy()
        if self.mo_coeff.shape[1] < self.ncore + self.ncas:
            raise ValueError('Not enough orbitals for the requested GVB space')

        self.fcisolver = PairCISolver(self.mol, self.npair, self.nopen)
        self.fcisolver.verbose = self.verbose
        self.fcisolver.max_cycle = self.max_cycle_ci
        self.fcisolver.conv_tol = self.ci_conv_tol
        self.fcisolver.solver = self.ci_solver
        self.fcisolver.ci = ci

        self.ci = ci
        self.mo_occ = None
        self.mo_energy = None
        self.e_tot = 0.0
        self.e_gvb = 0.0
        self.e_cas = 0.0
        self.converged = False

    def density_fit(self, auxbasis=None, with_df=None):
        '''Enable density fitting for GVB integrals and J/K builds.

        Args:
            auxbasis : str, dict, or None
                Auxiliary basis for the DF object.  Defaults to a predefined
                HF auxiliary basis for the molecule basis.
            with_df : DF object or None
                Existing DF object to reuse.  Defaults to the reference
                SCF object's ``with_df`` when available.

        Returns:
            GVB instance with ``with_df`` set.
        '''
        if with_df is None:
            scf_df = getattr(self._scf, 'with_df', None)
            if scf_df is not None and (auxbasis is None or
                                       auxbasis == scf_df.auxbasis):
                with_df = scf_df
            else:
                from pyscf import df
                from pyscf.df.addons import predefined_auxbasis
                mol = self.mol
                if auxbasis is None and isinstance(mol.basis, str):
                    auxbasis = predefined_auxbasis(mol, mol.basis, xc='HF')
                with_df = df.DF(mol, auxbasis)
                with_df.max_memory = self.max_memory
                with_df.stdout = self.stdout
                with_df.verbose = self.verbose
        self.with_df = with_df
        return self

    def undo_df(self):
        '''Disable density fitting and return this GVB instance.'''
        self.with_df = None
        return self

    def get_hcore(self, mol=None):
        return self._scf.get_hcore(mol)

    def energy_nuc(self):
        return self.mol.energy_nuc()

    def get_ovlp(self, mol=None):
        return self._scf.get_ovlp(mol)

    def get_jk(self, mol, dm, hermi=1, with_j=True, with_k=True, omega=None):
        if self.with_df is not None:
            return self.with_df.get_jk(dm, hermi, with_j=with_j, with_k=with_k)
        return self._scf.get_jk(mol, dm, hermi, with_j=with_j, with_k=with_k,
                                omega=omega)

    def get_veff(self, mol=None, dm=None, hermi=1):
        if dm is None:
            mocore = self.mo_coeff[:, :self.ncore]
            dm = numpy.dot(mocore, mocore.T) * 2
        vj, vk = self.get_jk(mol or self.mol, dm, hermi)
        return vj - vk * 0.5

    def _build_eris(self, mo):
        if self.with_df is not None:
            return mcdf._ERIS(self, mo, self.with_df)
        return mc_ao2mo._ERIS(self, mo, method='incore')

    def _get_h1eff_h2eff(self, mo, eris):
        ncore = self.ncore
        ncas = self.ncas
        nocc = ncore + ncas
        mo_core = mo[:, :ncore]
        mo_cas = mo[:, ncore:nocc]
        core_dm = numpy.dot(mo_core, mo_core.T) * 2
        hcore = self.get_hcore()
        energy_core = self.energy_nuc()
        energy_core += numpy.einsum('ij,ji', core_dm, hcore)
        energy_core += eris.vhf_c[:ncore, :ncore].trace()
        h1eff = reduce(numpy.dot, (mo_cas.T, hcore, mo_cas))
        h1eff += eris.vhf_c[ncore:nocc, ncore:nocc]
        eri_cas = eris.ppaa[ncore:nocc, ncore:nocc, :, :].copy()
        return h1eff, eri_cas, energy_core

    def _solve_ci(self, mo, eris, ci0=None):
        h1eff, eri_cas, e_core = self._get_h1eff_h2eff(mo, eris)
        if ci0 is None:
            ci0 = self.ci
        e_tot, ci = self.fcisolver.kernel(
            h1eff, eri_cas, ci0=ci0, ecore=e_core, verbose=self.verbose)
        self.e_tot = float(e_tot)
        self.e_gvb = float(e_tot - e_core)
        self.e_cas = self.e_gvb
        self.ci = ci
        self.mo_occ = numpy.zeros(mo.shape[1])
        self.mo_occ[:self.ncore] = 2.0
        self.mo_occ[self.ncore:self.ncore + self.ncas] = self.fcisolver.f
        return e_tot, ci

    def casci(self, mo_coeff=None, ci0=None, eris=None, verbose=None, envs=None):
        '''Solve the pair-CI problem for fixed orbitals without orbital optimization.

        Args:
            mo_coeff : ndarray or None
                Orbitals in the GVB internal ordering.  Defaults to
                ``self.mo_coeff``.
            ci0 : ndarray or None
                Initial pair-CI coefficients with shape ``(npair, 2)``.
            eris : ERIS object or None
                Precomputed active-space integrals.  Built from ``mo_coeff``
                when omitted.
            verbose : int or None
                Logging level.
            envs : unused
                Kept for compatibility with CASCI-style callers.

        Returns:
            (e_tot, ci) total energy and pair-CI coefficients.
        '''
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        if eris is None:
            eris = self._build_eris(mo_coeff)
        return self._solve_ci(mo_coeff, eris, ci0)

    def uniq_var_indices(self, nmo, ncore, ncas, frozen=None):
        nocc = ncore + ncas
        mask = numpy.zeros((nmo, nmo), dtype=bool)
        mask[ncore:nocc, :ncore] = True
        mask[nocc:, :nocc] = True
        # Allow active-active rotations between different pairs or between a
        # pair orbital and an open orbital.  Within-pair and open-open
        # rotations are redundant.
        npair2 = 2 * self.npair
        for a in range(ncas):
            for b in range(a):
                a_pair = a < npair2
                b_pair = b < npair2
                if a_pair and b_pair and (a // 2) == (b // 2):
                    continue
                if (not a_pair) and (not b_pair):
                    continue
                mask[ncore + a, ncore + b] = True
        if frozen is not None:
            if isinstance(frozen, (int, numpy.integer)):
                mask[:frozen] = mask[:, :frozen] = False
            else:
                frozen = numpy.asarray(frozen)
                mask[frozen] = mask[:, frozen] = False
        return mask

    def pack_uniq_var(self, mat):
        nmo = self.mo_coeff.shape[1]
        idx = self.uniq_var_indices(nmo, self.ncore, self.ncas)
        return mat[idx]

    def unpack_uniq_var(self, v):
        nmo = self.mo_coeff.shape[1]
        idx = self.uniq_var_indices(nmo, self.ncore, self.ncas)
        mat = numpy.zeros((nmo, nmo))
        mat[idx] = v
        return mat - mat.T

    def update_rotate_matrix(self, dx, u0=1):
        dr = self.unpack_uniq_var(dx)
        return numpy.dot(u0, expmat(dr))

    def rotate_mo(self, mo, u, log=None):
        return numpy.dot(mo, u)

    def gen_g_hop(self, mo, u, casdm1, casdm2, eris):
        return mc1step.gen_g_hop(self, mo, u, casdm1, casdm2, eris)

    rotate_orb_cc = mc1step.rotate_orb_cc

    def update_jk_in_ah(self, mo, r, casdm1, eris):
        ncore = self.ncore
        ncas = self.ncas
        nocc = ncore + ncas
        dm3 = reduce(numpy.dot, (mo[:, :ncore], r[:ncore, ncore:],
                                 mo[:, ncore:].T))
        dm3 = dm3 + dm3.T
        dm4 = reduce(numpy.dot, (mo[:, ncore:nocc], casdm1,
                                 r[ncore:nocc], mo.T))
        dm4 = dm4 + dm4.T
        vj, vk = self.get_jk(self.mol, (dm3, dm3 * 2 + dm4))
        va = reduce(numpy.dot, (casdm1, mo[:, ncore:nocc].T,
                                vj[0] * 2 - vk[0], mo))
        vc = reduce(numpy.dot, (mo[:, :ncore].T, vj[1] * 2 - vk[1],
                                mo[:, ncore:]))
        return va, vc

    def get_fock(self, mo_coeff=None, ci=None, eris=None, casdm1=None, verbose=None):
        return casci.get_fock(self, mo_coeff, ci, eris, casdm1, verbose)

    def _canonicalize_mo_energy(self, mo, ci, eris, casdm1):
        fock_ao = self.get_fock(mo, ci, eris, casdm1)
        fock_mo = reduce(numpy.dot, (mo.T, fock_ao, mo))
        return numpy.diag(fock_mo)

    def mc1step(self, mo_coeff=None, ci0=None, callback=None):
        '''One-step coupled orbital-CI GVB optimization.

        Not implemented yet.  The current optimizer uses the two-step
        alternating strategy exposed by :meth:`mc2step`.
        '''
        raise NotImplementedError(
            'GVB mc1step (coupled orbital-CI optimization) is not implemented; '
            'use mc2step()')

    def mc2step(self, mo_coeff=None, ci0=None, callback=None):
        '''Run the two-step GVB orbital and pair-CI optimization.

        One exact orbital-rotation step is taken with fixed pair-CI
        coefficients, followed by a full pair-CI solve, and the two steps are
        alternated until convergence.

        Args:
            mo_coeff : ndarray or None
                Starting orbitals in the GVB internal ordering.  Defaults to
                ``self.mo_coeff`` set by the constructor or initial guess.
            ci0 : ndarray or None
                Initial pair-CI coefficients with shape ``(npair, 2)``.
            callback : callable or None
                Optional callback called with the local macro-iteration
                dictionary after each macro iteration.

        Returns:
            float: total GVB energy.
        '''
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        else:
            self.mo_coeff = numpy.asarray(mo_coeff, dtype=float).copy()
            mo_coeff = self.mo_coeff
        if ci0 is None:
            ci0 = self.ci
        if callback is None:
            callback = self.callback
        log = logger.new_logger(self, self.verbose)
        cput0 = (logger.process_clock(), logger.perf_counter())
        self.check_sanity()
        log.info('******** %s ********', self.__class__.__name__)
        log.info('ncore = %d  npair = %d  nopen = %d  ncas = %d  nmo = %d',
                 self.ncore, self.npair, self.nopen, self.ncas,
                 mo_coeff.shape[1])

        mo = mo_coeff
        eris = self._build_eris(mo)
        e_tot, ci = self._solve_ci(mo, eris, ci0)
        casdm1, casdm2 = self.fcisolver.make_rdm12(ci)
        elast = e_tot
        conv = False
        r0 = None
        conv_tol_ddm = self.conv_tol_grad * 3
        imacro = 0
        for imacro in range(1, self.max_cycle + 1):
            rota = mc1step.rotate_orb_cc(
                self, mo, lambda: ci, lambda: casdm1, lambda: casdm2,
                eris, r0, self.conv_tol_grad * 0.3, self.max_stepsize, log)
            u, g_orb, njk, r0 = next(rota)
            rota.close()
            norm_gorb = numpy.linalg.norm(g_orb)
            norm_t = numpy.linalg.norm(u - numpy.eye(mo.shape[1]))
            log.debug('macro %2d  |g[o]| = %5.3g  |u-1| = %5.3g', imacro,
                      norm_gorb, norm_t)

            mo = self.rotate_mo(mo, u, log)
            eris = self._build_eris(mo)
            e_tot, ci = self._solve_ci(mo, eris, ci)
            new_dm1, new_dm2 = self.fcisolver.make_rdm12(ci)
            norm_ddm = numpy.linalg.norm(new_dm1 - casdm1)
            casdm1, casdm2 = new_dm1, new_dm2
            de = e_tot - elast
            elast = e_tot
            log.info('macro %2d  E = %.15g  dE = % .3e  |g[o]| = %5.3g  |ddm| = %5.3g',
                     imacro, e_tot, de, norm_gorb, norm_ddm)
            if callable(callback):
                callback(locals())
            if (abs(de) < self.conv_tol and norm_gorb < self.conv_tol_grad and
                    norm_ddm < conv_tol_ddm):
                conv = True
                break

        self.converged = conv
        self.e_tot = float(e_tot)
        self.ci = ci
        self.mo_coeff = mo
        self.mo_energy = self._canonicalize_mo_energy(mo, ci, eris, casdm1)
        self._sort_pairs()
        if conv:
            log.info('GVB converged in %d macro steps', imacro)
        else:
            log.warn('GVB not converged in %d macro steps', self.max_cycle)
        log.note('GVB energy = %.15g', self.e_tot)
        log.timer('GVB', *cput0)
        return self.e_tot

    def kernel(self, mo_coeff=None, ci0=None, callback=None):
        '''Run the GVB orbital and pair-CI optimization.

        Currently delegates to :meth:`mc2step`.  Keeping ``kernel`` as a thin
        entry point allows the default driver to change without affecting the
        algorithm-specific two-step API.
        '''
        return self.mc2step(mo_coeff=mo_coeff, ci0=ci0, callback=callback)

    def _sort_pairs(self):
        # Put the more occupied natural orbital first in each pair, then
        # sort pairs by decreasing first-NO coefficient (MOKIT convention).
        ci = self.ci.copy()
        mo = self.mo_coeff.copy()
        occ = self.mo_occ.copy() if self.mo_occ is not None else None
        energy = self.mo_energy.copy() if self.mo_energy is not None else None
        changed = False
        for k in range(self.npair):
            i = self.ncore + 2 * k
            j = i + 1
            if ci[k, 1] > ci[k, 0]:
                ci[k] = ci[k, ::-1]
                mo[:, [i, j]] = mo[:, [j, i]]
                if occ is not None:
                    occ[[i, j]] = occ[[j, i]]
                if energy is not None:
                    energy[[i, j]] = energy[[j, i]]
                changed = True

        if self.npair > 1:
            pair_order = numpy.argsort(-ci[:, 0], kind='stable')
            if not numpy.array_equal(pair_order, numpy.arange(self.npair)):
                sl = slice(self.ncore, self.ncore + 2 * self.npair)
                ci = ci[pair_order]
                mo[:, sl] = mo[:, sl].reshape(
                    mo.shape[0], self.npair, 2)[:, pair_order, :].reshape(
                        mo.shape[0], 2 * self.npair)
                if occ is not None:
                    occ[sl] = occ[sl].reshape(
                        self.npair, 2)[pair_order, :].reshape(2 * self.npair)
                if energy is not None:
                    energy[sl] = energy[sl].reshape(
                        self.npair, 2)[pair_order, :].reshape(2 * self.npair)
                changed = True

        if changed:
            self.ci = ci
            self.mo_coeff = mo
            if occ is not None:
                self.mo_occ = occ
            if energy is not None:
                self.mo_energy = energy
            self.fcisolver.ci = ci
            theta = numpy.arctan2(ci[:, 1], ci[:, 0])
            self.fcisolver._set_theta(theta)

    def get_rdm1(self):
        '''Return the active-space 1-RDM in the MO basis.'''
        return self.fcisolver.make_rdm1(self.ci)

    def get_rdm12(self):
        '''Return the active-space 1- and 2-RDMs in the MO basis.'''
        return self.fcisolver.make_rdm12(self.ci)
