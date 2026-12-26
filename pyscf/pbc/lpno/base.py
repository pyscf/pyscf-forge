#!/usr/bin/env python
# Copyright 2024-2026 The PySCF Developers. All Rights Reserved.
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
# Author: Yu Hsuan Liang
#         Gengzhi Yang
#         Hong-Zhou Ye
#         Timothy C. Berkelbach
#

"""Shared base class of the periodic projection-based local MP2 drivers."""

from functools import reduce

import numpy as np

from pyscf import __config__
from pyscf import lib
from pyscf.lib import logger
from pyscf.mp.mp2 import MP2


def kernel(mp, pair_domain):
    log = logger.new_logger(mp)

    cput = (logger.process_clock(), logger.perf_counter())
    converged = False
    t2 = mp.init_guess(pair_domain)
    e_corr_last = 0
    e_corr = mp.energy_corr(pair_domain, t2)
    log.info('Init E_corr= %.10g', e_corr)
    cput = log.timer_debug1('Init guess', *cput)
    for cycle in range(1, mp.max_cycle + 1):
        t2new = mp.update_amp(t2, pair_domain)
        t2, t2new = t2new, None
        e_corr_last, e_corr = e_corr, mp.energy_corr(pair_domain, t2)
        delta_e = e_corr - e_corr_last
        log.info('cycle= %d  E_corr= %.15g  delta_E= %.9g',
                 cycle, e_corr, delta_e)
        cput = log.timer_debug1('%s cycle' % (mp.__class__.__name__), *cput)
        if abs(delta_e) < mp.conv_tol:
            converged = True
            break

    return e_corr, t2, converged


class LocalMP2Base(MP2):
    '''Solver loop, orbital-space partition and logging shared by KPNOMP2 and kdOSVMP2.

    A driver combines this class with
    :class:`pyscf.pbc.lpno.kref.KPointReferenceMixin` and provides
    ``make_pair_domain``, ``init_guess``, ``update_amp``, ``energy_corr`` and
    ``_finalize``.

    Args:
        mf : KSCF object, or the supercell SCF object given by the user
        lo_coeff : localized occupied MO coefficients
        frozen : int or list of frozen core orbitals
    '''
    max_cycle = getattr(__config__, 'lpno_max_cycle', 50)
    conv_tol = getattr(__config__, 'lpno_conv_tol', 1e-8)

    OSV = None
    PairDomain = None

    _keys = {'lo_coeff', 'thresh_osv', 'with_df', 'mo_energy', 'max_cycle',
             'conv_tol', 'converged', '_s1e', '_foo', 'thresh_distpair',
             'OSV', 'PairDomain', 'thresh_foo', '_e_pair', '_e_pair_ss',
             '_e_pair_os', '_pair_mask', 'chkfile', 'dipole_mode', 'kmesh', 'pair_data', 'cell'}

    def __init__(self, mf, lo_coeff, frozen=None):
        MP2.__init__(self, mf, frozen=frozen)

        self.lo_coeff = lo_coeff
        self.mo_energy = mf.mo_energy

        self.thresh_distpair = 1e-6
        self.thresh_foo = 1e-5
        self._s1e = None
        self.chkfile = None
        self._reset_run_state()

    def _reset_run_state(self):
        """Discard everything that an earlier ``kernel()`` call left on the driver."""
        self._e_pair = {}
        self._e_pair_ss = {}
        self._e_pair_os = {}
        self._pair_mask = {}
        self._foo = None
        self._pao = None
        self._dist_density = None
        self._pair_work_summary = None
        self.pair_data = None
        self.e_corr = None
        self.e_corr_ss = None
        self.e_corr_os = None
        self.t2 = None
        self.converged = False

    @property
    def pair_mask(self):
        return self._pair_mask['Strong pair']

    @property
    def s1e(self):
        if self._s1e is None:
            self._s1e = self._scf.get_ovlp()
        return self._s1e

    @property
    def foo(self):
        if self._foo is None:
            occ_coeff = self.split_mo_coeff()[1]
            occ_energy = self.split_mo_energy()[1]
            u = reduce(lib.dot, (self.lo_coeff.T.conj(), self.s1e, occ_coeff))
            self._foo = lib.dot(u * occ_energy, u.T.conj())
        return self._foo

    def dump_flags(self, verbose=None):
        MP2.dump_flags(self, verbose)
        log = logger.new_logger(self, verbose)
        log.info('OSV = %s', self.OSV)
        log.info('PairDomain = %s', self.PairDomain)
        log.info('chkfile = %s', self.chkfile)
        log.info('max_cycle = %d', self.max_cycle)
        log.info('conv_tol = %g', self.conv_tol)
        log.info('thresh_osv = %g', self.thresh_osv)
        log.info('thresh_distpair = %s', self.thresh_distpair)
        log.info('thresh_foo = %g', self.thresh_foo)
        return self

    def kernel(self, eris=None):

        log = logger.new_logger(self)
        cput0 = (logger.process_clock(), logger.perf_counter())

        self._reset_run_state()
        self.check_sanity()
        self.dump_flags()

        if self.chkfile:
            lib.chkfile.dump(self.chkfile, 'lo_coeff', self.lo_coeff)

        self.e_hf = self.get_e_hf()

        timer = {}
        pair_domain = self.make_pair_domain(eris=eris, timer=timer)

        cput1 = (logger.process_clock(), logger.perf_counter())

        self.e_corr, self.t2, self.converged = kernel(self, pair_domain)

        cput2 = log.timer('Residual eqn', *cput1)
        timer['Residual eqn'] = np.asarray(cput2) - np.asarray(cput1)
        timer['Total'] = sum(timer.values())

        self.e_corr_ss = getattr(self.e_corr, 'e_corr_ss', 0)
        self.e_corr_os = getattr(self.e_corr, 'e_corr_os', 0)
        self.e_corr = float(self.e_corr)
        if not self.converged:
            log.warn('%s did not converge within max_cycle = %d (conv_tol = %g).',
                     self.__class__.__name__, self.max_cycle, self.conv_tol)

        log.timer(self.__class__.__name__, *cput0)

        self._timer = timer
        self._finalize(timer)
        return self.e_corr, self.t2

    def _timer_summary(self, timer, verbose=None):
        log = logger.new_logger(self, verbose)

        sep = '-' * 62
        log.info('')
        log.info(sep)
        log.info('CPU and wall time (sec) breakdown')
        log.info(sep)
        steps = sorted((k for k in timer if k != 'Total'),
                       key=lambda k: timer[k][0], reverse=True)
        for k in (*steps, 'Total'):
            tcpu, twall = timer[k]
            rcpu, rwall = timer[k] / timer['Total'] * 100
            log.info('%-15s  %9.2f (%6.2f%%)  %9.2f (%6.2f%%)', k, tcpu, rcpu, twall, rwall)
        log.info(sep)
        log.info('')

    def get_split_mask(self):
        maskact = self.get_frozen_mask()
        maskocc = self.mo_occ > 1e-10
        return (
            ~maskact & maskocc,
            maskact & maskocc,
            maskact & ~maskocc,
            ~maskact & ~maskocc
        )

    def split_mo_coeff(self):
        return [self.mo_coeff[:, m] for m in self.get_split_mask()]

    def split_mo_energy(self):
        return [self.mo_energy[m] for m in self.get_split_mask()]

    def check_sanity(self):
        log = logger.new_logger(self)
        occ_coeff = self.split_mo_coeff()[1]
        if not is_unitary_rotation(occ_coeff, self.lo_coeff, self.s1e):
            msg = ('localized orbitals are not unitary rotations of active occupied orbitals, '
                   'or are not orthonormal.')
            log.error(msg)
            raise RuntimeError(msg)

    def make_rdm2(self, *args, **kwargs):
        raise NotImplementedError(_T2_IS_LOCAL)

    def energy(self, *args, **kwargs):
        raise NotImplementedError(_T2_IS_LOCAL)

    def update_amps(self, *args, **kwargs):
        raise NotImplementedError(_T2_IS_LOCAL)

    def init_amps(self, *args, **kwargs):
        raise NotImplementedError(_T2_IS_LOCAL)

    def nuc_grad_method(self):
        raise NotImplementedError(_T2_IS_LOCAL)

    def density_fit(self, *args, **kwargs):
        raise NotImplementedError(
            'density_fit() would build canonical DF-MP2; '
            'this class already uses density fitting through with_df.')

    def as_scanner(self):
        raise NotImplementedError(
            'lo_coeff is fixed to one geometry, so a scanner would reuse stale orbitals.')


_T2_IS_LOCAL = ('t2 holds per-pair amplitudes in local PNO or OSV bases, '
                'not the canonical t2 array this MP2 method needs.')


def is_unitary_rotation(c1, c2, s, tol=1e-6):
    """Whether ``c2`` is orthonormal and spans the same space as the orthonormal ``c1``."""
    if c1.shape != c2.shape:
        return False
    s_c2 = lib.dot(s, c2)
    u = lib.dot(c1.T.conj(), s_c2)
    eye = np.eye(c2.shape[1])
    return (abs(c2 - lib.dot(c1, u)).max() < tol
            and abs(lib.dot(c2.T.conj(), s_c2) - eye).max() < tol
            and abs(lib.dot(u.T.conj(), u) - eye).max() < tol)
