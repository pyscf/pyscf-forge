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
# Author: Fang Sun <fts@ucla.edu>
#

'''
Model-kernel corrected DIIS (MK-DIIS)

Every DIIS cycle diagonalizes an extrapolated Fock matrix and fills the lowest orbitals (the Roothaan step), as if
the Fock matrix did not respond when the electrons move.  MK-DIIS predicts this response with a model kernel K~,
the Hartree kernel fitted in a minimal auxiliary basis, and rotates the Roothaan orbitals by the solution of

    (Omega + K~) kappa = -[K~ (D_R - D_bar)]_vo,

where D_bar is the DIIS-extrapolated density, D_R the density of the Roothaan step and Omega_ai = e_a - e_i.  The
correction needs no extra Fock build and vanishes at convergence, so the SCF solution is unchanged.

The correction is attached to an existing SCF object and runs inside its own kernel, so convergence criteria,
level shifts, checkpoint files, linear-dependency handling, density fitting, solvent models and scanners work as
usual.  Restricted and unrestricted HF and KS are supported.

Ref:
    F. Sun, M. Y. Li, H. Cheng, J. Cong, Y. Sun, Model-kernel corrected DIIS: cheap response information for the
    Roothaan step, J. Chem. Theory Comput. (2026); DOI: 10.1021/acs.jctc.6c02283
    Preprint: https://chemrxiv.org/doi/10.26434/chemrxiv.15011121

Examples:

>>> from pyscf import gto, dft, mkdiis
>>> mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='def2-svp')
>>> mf = mkdiis.mkdiis(dft.RKS(mol, xc='b3lyp'))
>>> mf.kernel()
'''

import numpy
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import diis, hf, uhf, rohf, ghf
from pyscf.mkdiis.model import AuxHartreeModel
from pyscf.mkdiis.solver import solve_woodbury, solve_cg

__all__ = ['mkdiis', 'MKDIIS', 'MKCDIIS']

# Above this number of basis functions, solver='auto' switches to the AO-direct conjugate-gradient solver with
# the lower-triangle store and pair screening.
CG_THRESHOLD_NAO = 1000

# on_grad='auto' delays the correction of UHF/UKS until the orbital-gradient norm drops below this value
ON_GRAD_OPEN_SHELL = 0.05


class MKCDIIS(diis.CDIIS):
    '''Commutator DIIS that also extrapolates the density matrix with the coefficients of the Fock matrix.

    After each update, dm_extrapolated holds D_bar = sum_i c_i D_i.  The (F, D) pairs are stored together, so the
    DIIS subspace takes twice the memory of CDIIS.
    '''
    def __init__(self, mf=None, filename=None, Corth=None):
        diis.CDIIS.__init__(self, mf, filename, Corth)
        self.dm_extrapolated = None

    def update(self, s, d, f, *args, **kwargs):
        errvec = diis.get_err_vec(s, d, f, self.Corth)
        logger.debug1(self, 'diis-norm(errvec)=%g', numpy.linalg.norm(errvec))
        f_prev = kwargs.get('f_prev', None)
        if abs(self.damp) > 1e-6 and f_prev is not None:
            f = f * (1 - self.damp) + f_prev * self.damp
        xnew = lib.diis.DIIS.update(self, numpy.stack((f, numpy.asarray(d))), xerr=errvec)
        if self.rollback > 0 and len(self._bookkeep) == self.space:
            self._bookkeep = self._bookkeep[-self.rollback:]
        self.dm_extrapolated = xnew[1]
        return xnew[0]


class _MKDIIS:
    '''MK-DIIS SCF class

    Attributes for MK-DIIS:
        mk_model : str or AuxHartreeModel or None
            'spd' (default), 's', 'jfit' (def2-universal-jfit, close to the exact Hartree kernel), the name of
            any PySCF auxiliary basis, an AuxHartreeModel, or None (plain DIIS).
        mk_solver : str
            'woodbury', 'cg' or 'auto' (CG above CG_THRESHOLD_NAO basis functions).
        mk_max_rot : float
            Cap on max|kappa| per step (0.3 rad).
        mk_omega_floor : float
            Floor of the orbital-energy differences (1e-3 Eh).
        mk_on_grad : float or None or 'auto'
            If a number, the correction is switched on only once the orbital-gradient norm of the previous cycle
            has dropped below this value, so that DIIS takes the first steps.  None corrects every step.  'auto'
            (default) means 0.05 for UHF and UKS and None for RHF and RKS.
        mk_cg_tol, mk_cg_maxiter :
            Relative residual and iteration limit of the CG solver.

    See also the documents of class for other SCF attributes.
    '''

    __name_mixin__ = 'MKDIIS'

    _keys = {'mk_model', 'mk_solver', 'mk_max_rot', 'mk_omega_floor', 'mk_on_grad', 'mk_cg_tol',
             'mk_cg_maxiter', 'mk_theta'}

    DIIS = MKCDIIS

    def __init__(self, mf, model='spd', solver='auto', max_rot=0.3, omega_floor=1e-3, on_grad='auto',
                 theta=0.2):
        self.__dict__.update(mf.__dict__)
        self.mk_model = model
        self.mk_solver = solver
        self.mk_max_rot = max_rot
        self.mk_omega_floor = omega_floor
        self.mk_on_grad = on_grad
        self.mk_cg_tol = 1e-3
        self.mk_cg_maxiter = 50
        self.mk_theta = theta
        self._mk_kernel = None
        self._mk_dbar = None
        self._mk_gnorm = None

    def undo_mkdiis(self):
        '''Remove the MK-DIIS mixin'''
        obj = lib.view(self, lib.drop_class(self.__class__, _MKDIIS))
        for key in ('_mk_kernel', '_mk_dbar', '_mk_gnorm'):
            obj.__dict__.pop(key, None)
        for key in _MKDIIS._keys:
            obj.__dict__.pop(key, None)
        return obj

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        log = logger.new_logger(self, verbose)
        model = self.mk_model if isinstance(self.mk_model, (str, type(None))) else type(self.mk_model).__name__
        log.info('MK-DIIS: model = %s  solver = %s  max_rot = %g  on_grad = %s',
                 model, self._mk_solver_name(), self.mk_max_rot, self._mk_on_grad())
        return self

    def _mk_on_grad(self):
        if isinstance(self.mk_on_grad, str):
            if self.mk_on_grad != 'auto':
                raise ValueError(f'on_grad = {self.mk_on_grad!r}; a number, None or "auto" is expected')
            return ON_GRAD_OPEN_SHELL if isinstance(self, uhf.UHF) else None
        return self.mk_on_grad

    def _mk_solver_name(self):
        if self.mk_solver != 'auto':
            return self.mk_solver
        return 'cg' if self.mol.nao > CG_THRESHOLD_NAO else 'woodbury'

    def _mk_build(self):
        model = self.mk_model
        if model is None:
            return None
        large = self._mk_solver_name() == 'cg'
        if isinstance(model, str):
            model = AuxHartreeModel(model, theta=self.mk_theta, store='tril' if large else 'dense',
                                    screen=1e-10 if large else 0.0)
        elif not large and model.store != 'dense':
            raise ValueError('The Woodbury solver needs a model with store="dense"')
        return model.build(self.mol)

    def pre_kernel(self, envs):
        super().pre_kernel(envs)
        if getattr(self, 'sigma', 0):
            raise NotImplementedError('MK-DIIS with fractional (smeared) occupations')
        mf_diis = envs.get('mf_diis')
        if mf_diis is not None and not isinstance(mf_diis, MKCDIIS):
            raise TypeError('MK-DIIS needs the density-extrapolating DIIS class mkdiis.MKCDIIS; '
                            f'found {type(mf_diis).__name__}')
        self._mk_kernel = self._mk_build()
        self._mk_dbar = None
        self._mk_gnorm = None

    def get_fock(self, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, diis=None, diis_start_cycle=None,
                 level_shift_factor=None, damp_factor=None, fock_last=None):
        if isinstance(diis, MKCDIIS):
            diis.dm_extrapolated = None
        f = super().get_fock(h1e, s1e, vhf, dm, cycle, diis, diis_start_cycle, level_shift_factor,
                             damp_factor, fock_last)
        if cycle >= 0:
            # Inside the SCF iteration the next call of eig is the Roothaan step of this Fock matrix
            dbar = getattr(diis, 'dm_extrapolated', None)
            self._mk_dbar = (self.make_rdm1() if dm is None else dm) if dbar is None else dbar
        return f

    def get_grad(self, mo_coeff, mo_occ, fock=None):
        g = super().get_grad(mo_coeff, mo_occ, fock)
        self._mk_gnorm = numpy.linalg.norm(g)
        return g

    def eig(self, h, s, overwrite=False, x=None):
        mo_energy, mo_coeff = super().eig(h, s, overwrite, x)
        dbar, self._mk_dbar = self._mk_dbar, None
        if dbar is None or self._mk_kernel is None:
            return mo_energy, mo_coeff
        on_grad = self._mk_on_grad()
        if on_grad is not None and (self._mk_gnorm is None or self._mk_gnorm >= on_grad):
            return mo_energy, mo_coeff
        mo_occ = self.get_occ(mo_energy, mo_coeff)
        dm_change = self.make_rdm1(mo_coeff, mo_occ) - dbar
        if self._mk_solver_name() == 'cg':
            c, kmax, napply = solve_cg(self._mk_kernel, mo_energy, mo_coeff, mo_occ, dm_change,
                                       self.mk_omega_floor, self.mk_max_rot, self.mk_cg_tol, self.mk_cg_maxiter)
        else:
            c, kmax, napply = solve_woodbury(self._mk_kernel, mo_energy, mo_coeff, mo_occ, dm_change,
                                             self.mk_omega_floor, self.mk_max_rot)
        logger.debug(self, 'MK-DIIS correction: max|kappa| = %.3g  K~ products = %d', kmax, napply)
        orbsym = getattr(mo_coeff, 'orbsym', None)
        if orbsym is not None:
            c = lib.tag_array(c, orbsym=orbsym)
        return mo_energy, c


def mkdiis(mf, model='spd', solver='auto', max_rot=0.3, omega_floor=1e-3, on_grad='auto', theta=0.2):
    '''Attach MK-DIIS to mf, so that its SCF iterations correct every Roothaan step.

    A new SCF object is returned.  If mf already uses MK-DIIS, its settings are updated in place and mf is returned.

    Args:
        mf : an RHF, RKS, UHF or UKS object (density fitting and solvent models are allowed)

    Kwargs:
        model : str or AuxHartreeModel or None
            'spd' (default), 's', 'jfit', the name of any PySCF auxiliary basis, an AuxHartreeModel, or None
            (plain DIIS)
        solver : str
            'auto' (default), 'woodbury' or 'cg'
        max_rot : float
            Cap on max|kappa| per step
        omega_floor : float
            Floor of the orbital-energy differences
        on_grad : float or None or 'auto'
            Switch the correction on only below this orbital-gradient norm; None corrects every step and 'auto'
            (default) means 0.05 for UHF and UKS and None for RHF and RKS
        theta : float
            Exponent scale of the 's' and 'spd' models

    Returns:
        An SCF object of the same type whose kernel uses MK-DIIS.  mf.undo_mkdiis() removes the correction.
    '''
    if isinstance(mf, _MKDIIS):
        mf.mk_model, mf.mk_solver, mf.mk_max_rot = model, solver, max_rot
        mf.mk_omega_floor, mf.mk_on_grad, mf.mk_theta = omega_floor, on_grad, theta
        return mf
    if isinstance(mf, (rohf.ROHF, ghf.GHF)) or not isinstance(mf, (hf.RHF, uhf.UHF)):
        raise NotImplementedError(f'MK-DIIS for {mf.__class__.__name__}; RHF, RKS, UHF and UKS are supported')
    if hasattr(mf, 'cell'):
        raise NotImplementedError('MK-DIIS for periodic systems')
    obj = _MKDIIS(mf, model, solver, max_rot, omega_floor, on_grad, theta)
    return lib.set_class(obj, (_MKDIIS, mf.__class__))

MKDIIS = mkdiis
