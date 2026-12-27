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
#
# Author: Yu Hsuan Liang
#

"""Restricted periodic double-hybrid DFT with k-point sampling."""
from __future__ import annotations

import inspect
import numbers
import tempfile
from collections.abc import Mapping

import numpy as np

from pyscf import gto, lib
from pyscf.dft import libxc
from pyscf.lib import logger
from pyscf.pbc import dft, mp, scf
from pyscf.pbc.df import mdf
from pyscf.pbc.df.df import _load3c
from pyscf.pbc.lib import kpts as libkpts
from pyscf.pbc.lib.kpts_helper import gamma_point
from pyscf.pbc.tools.k2gamma import kpts_to_kmesh, translation_vectors_for_kmesh

from . import dispersion
from .kappa_mp2 import (
    KPT_TOL,
    OCC_TOL,
    KappaKMP2,
    as_real,
    check_frozen,
    check_time_reversal_only,
    closed_shell_kmf,
    configure_kmp2,
    has_fractional_occ,
    momentum_conservation,
)
from .xc import check_kappa, is_pure_hf, parse_dh_xc

LO_NORM_TOL = 1e-6
LO_LEAK_TOL = 1e-5
_PT2_BACKENDS = {
    'kmp2': 'kmp2',
    'kpnomp2': 'kpnomp2',
    'kpno': 'kpnomp2',
    'kdosvmp2': 'kdosvmp2',
    'kdosv': 'kdosvmp2',
}
_LPNO_CLASSES = {'kpnomp2': 'KPNOMP2', 'kdosvmp2': 'kdOSVMP2'}
_LPNO_LO_METHODS = {'kscdm': 'make_lo_kscdm', 'kpipek': 'make_lo_kpipek'}
_LPNO_ADAPTER_KEYS = ('kmesh', 'lo_method', 'lo_builder', 'lo_coeff')
_LPNO_RESERVED_KEYS = {
    'frozen', 'kappa',
    'cell', 'mf', 'mol', 'kpts', 'nkpts', 'with_df',
    'mo_coeff', 'mo_energy', 'mo_occ', 'nocc', 'nmo', 'nlo', 'nlo_per_cell', 'foo', 's1e',
    'converged', 't1', 't2', 'pair_data', 'pno_coeff', 'osv_coeff',
    'e_hf', 'e_tot', 'e_corr', 'e_corr_os', 'e_corr_ss', 'e_corr_singles',
}
_CELL_ARRAYS = ('_atm', '_bas', '_env', '_ecpbas')
_CELL_SETTINGS = ('charge', 'spin', 'cart', 'dimension', 'low_dim_ft_type', 'mesh', 'rcut',
                  'precision', 'exp_to_discard', '_pseudo')


def _normalize_pt2_backend(backend):
    if callable(backend):
        return backend
    key = backend.strip().lower() if isinstance(backend, str) else None
    if key not in _PT2_BACKENDS:
        raise ValueError(
            "pt2_backend must be 'kmp2', 'kpnomp2' ('kpno'), 'kdosvmp2' ('kdosv'), "
            f'or a callable (mf_s, frozen, kappa) -> mp_obj; got {backend!r}.')
    return _PT2_BACKENDS[key]


def _cell_settings(cell):
    """Content of a Cell that determines its SCF, for detecting in-place changes."""
    return (
        id(cell), np.asarray(cell.lattice_vectors(), dtype=float).tobytes(),
        *(np.asarray(getattr(cell, name, ())).tobytes() for name in _CELL_ARRAYS),
        *(repr(getattr(cell, name, None)) for name in _CELL_SETTINGS),
    )


def _check_kpts(kpts):
    """Return an (nkpts, 3) array, or a KPoints reduced by time reversal only."""
    if isinstance(kpts, libkpts.KPoints):
        check_time_reversal_only(kpts, 'KRDH')
        return kpts
    kpts = np.asarray(kpts, dtype=float)
    if kpts.shape == (3,):
        kpts = kpts.reshape(1, 3)
    if kpts.ndim != 2 or kpts.shape[1] != 3:
        raise ValueError(f'kpts must have shape (nkpts, 3), got {kpts.shape}')
    if len(kpts) == 0:
        raise ValueError('kpts must contain at least one k-point.')
    return kpts


def _full_bz_kpts(kpts):
    return kpts.kpts if isinstance(kpts, libkpts.KPoints) else kpts


def _has_offdiagonal_df(with_df):
    """Whether the stored DF tensor has a k != k' block, whatever ``_j_only`` says."""
    if with_df._cderi is None:
        return False
    with _load3c(with_df._cderi, with_df._dataname) as load_pair:
        try:
            load_pair(*with_df.kpts[:2])
        except (KeyError, RuntimeError):
            return False
    return True


def _resolve_lpno_kmesh(cell, kpts, kmesh, backend):
    """Return the k-mesh of ``kpts``, which must be in the order of ``cell.make_kpts``."""
    kpts = _full_bz_kpts(kpts)
    if not gamma_point(kpts[0]):
        raise NotImplementedError(
            f'pt2_backend={backend!r} requires a uniform Gamma-inclusive k-mesh '
            'with Gamma at kpts[0].')
    if kmesh is None:
        kmesh = kpts_to_kmesh(cell, kpts)
    elif len(kmesh) != 3 or any(isinstance(n, bool) or not isinstance(n, numbers.Integral) or n <= 0
                                for n in kmesh):
        raise ValueError(f'kmesh must be 3 positive ints, got {kmesh!r}.')
    kmesh = [int(n) for n in kmesh]

    expected = cell.make_kpts(kmesh)
    ordered = len(kpts) == len(expected)
    if ordered:
        diff = cell.get_scaled_kpts(kpts - expected)
        ordered = np.all(abs(diff - np.round(diff)) < KPT_TOL)
    if not ordered:
        raise NotImplementedError(
            f'pt2_backend={backend!r} requires the Gamma-inclusive k-points of '
            f'cell.make_kpts(kmesh) in that order; kpts do not match kmesh={kmesh}.')
    return kmesh


def _resolve_lpno_frozen(frozen, nocc_k, backend):
    """Return the number of frozen core orbitals per k-point."""
    if frozen is None:
        return 0
    if isinstance(frozen, bool) or not isinstance(frozen, numbers.Integral):
        raise NotImplementedError(
            f'pt2_backend={backend!r} only supports frozen=None or an integer '
            f'number of lowest core orbitals per k-point, got {frozen!r}.')
    if not 0 <= frozen < nocc_k:
        raise ValueError(
            f'frozen={frozen!r} is out of range for nocc_k={nocc_k}; '
            'expected an integer with 0 <= frozen < nocc_k.')
    return int(frozen)


def _unknown_lpno_option(mp_cls, key):
    return ValueError(f'Unknown {mp_cls.__name__} option in lpno_kwargs: {key!r}.')


def _check_lpno_solver_options(mp_cls, options):
    """Refuse options that ``mp_cls`` does not declare, before the SCF.

    ``mp_cls`` cannot be built without the SCF, so a name is known if it is in
    ``_keys``, a class attribute or an optional constructor argument.
    """
    declared = {name for cls in mp_cls.__mro__ for name in vars(cls).get('_keys', ())}
    declared.update(
        name for name, parameter in inspect.signature(mp_cls.__init__).parameters.items()
        if parameter.default is not parameter.empty)
    for key in options:
        attr = inspect.getattr_static(mp_cls, key, None)
        read_only = isinstance(attr, property) and attr.fset is None
        known = key in declared or hasattr(mp_cls, key)
        if not known or read_only or callable(getattr(mp_cls, key, None)):
            raise _unknown_lpno_option(mp_cls, key)


def _same_kpts(kpts, other):
    """Whether two k-point inputs have the same kind, order, symmetry and coordinates."""
    if isinstance(kpts, libkpts.KPoints) != isinstance(other, libkpts.KPoints):
        return False
    pairs = [(_full_bz_kpts(kpts), _full_bz_kpts(other))]
    if isinstance(kpts, libkpts.KPoints):
        if kpts.time_reversal != other.time_reversal:
            return False
        pairs.append((kpts.kpts_ibz, other.kpts_ibz))
    return all(np.shape(a) == np.shape(b) and np.allclose(a, b, rtol=0, atol=KPT_TOL)
               for a, b in pairs)


def _same_xc(xc, other):
    """Whether two libxc code strings name the same functional."""
    if xc == other:
        return True
    try:
        (hyb, terms), (other_hyb, other_terms) = libxc.parse_xc(xc), libxc.parse_xc(other)
    except (KeyError, ValueError):
        return False
    return np.allclose(hyb, other_hyb) and sorted(terms) == sorted(other_terms)


def _check_lo_coeff(kmf, kmesh, frozen_per_kpt, lo_coeff):
    """Refuse localized orbitals that do not exactly span the active occupied space of ``kmf``.

    The orbitals must be orthonormal and have no component on the frozen or
    virtual orbitals. That component is bounded directly because PT2 changes
    linearly with it, while the norm changes only quadratically.
    """
    if isinstance(kmf.kpts, libkpts.KPoints):
        kmf = kmf.to_khf()
    ovlp = np.asarray(kmf.get_ovlp())
    nkpts, nao = ovlp.shape[:2]
    active = [np.flatnonzero(np.asarray(occ) > OCC_TOL)[frozen_per_kpt:] for occ in kmf.mo_occ]
    expected = (nkpts * nao, sum(len(idx) for idx in active))
    if np.shape(lo_coeff) != expected:
        raise ValueError(
            f'lo_coeff has shape {np.shape(lo_coeff)}, expected {expected} for the active '
            'occupied orbitals of this reference.')
    translations = translation_vectors_for_kmesh(kmf.cell, kmesh)
    phase = np.exp(1j * translations @ np.asarray(kmf.kpts).T) / np.sqrt(nkpts)
    lo_k = np.einsum('Rk,Rpi->kpi', phase.conj(), np.reshape(lo_coeff, (nkpts, nao, -1)))
    s_lo_k = ovlp @ lo_k
    gram = np.tensordot(lo_k.conj(), s_lo_k, axes=((0, 1), (0, 1)))
    outside = np.concatenate([np.delete(np.asarray(c), idx, axis=1).conj().T @ s_lo
                              for c, idx, s_lo in zip(kmf.mo_coeff, active, s_lo_k)])
    norm_error = abs(gram - np.eye(expected[1])).max()
    leak = abs(outside).max(initial=0.0)
    if not (norm_error < LO_NORM_TOL and leak < LO_LEAK_TOL):
        raise ValueError(
            'lo_coeff is not a unitary rotation of the active occupied orbitals of this '
            f'reference (orthonormality error {norm_error:.1e}, frozen or virtual component '
            f'{leak:.1e}). It belongs to one geometry and one SCF, so omit it or pass '
            'lo_builder when running as_scanner() or reset(cell).')


class KRDH(lib.StreamObject):
    """Restricted (closed-shell) k-point periodic double-hybrid DFT.

    E_tot = E_DFA + E_PT2 + E_disp per cell. The orbitals come from an SCF with
    ``xc_dh.xc_scf``, and E_DFA is the SCF energy or ``xc_dh.xc_nscf`` evaluated
    on the SCF density.

    KMP2 does not run on a reference whose indirect gap is below ``min_gap_ha``
    unless ``allow_small_gap`` is set, and never on a reference whose number of
    occupied orbitals differs between k-points. With kappa-MP2, the small-gap
    guard only stops on an inverted (negative) gap. The built-in PT2 backends
    need occupations of 0 or 2. With a callable ``pt2_backend``,
    ``allow_fractional_occ`` turns off all of these checks, so the callable must
    handle metallic and smeared references itself.

    PT2 needs a complete uniform k-mesh, shifted or not, with each k-point
    once. 'kmp2' accepts its k-points in any order. The local backends need the
    Gamma-inclusive k-points of ``cell.make_kpts`` in that order.

    Assigning ``mf_s`` clears the results of the previous reference. ``kernel``
    starts from a clean state when it has an energy already or when SCF keyword
    arguments (e.g. ``dm0``) are given; otherwise it reuses an SCF
    reference from an earlier :meth:`run_scf` or one assigned to ``mf_s``. The
    SCF is run again if a setting that defines it (such as the cell, the
    k-points, ``xc_scf`` or ``conv_tol``) has changed since then.

    An object assigned to ``mf_s`` must be a converged KRHF or KRKS with the
    cell and k-points of this driver. A functional other than ``xc_scf`` is accepted with
    a warning. Its other settings, such as density fitting and ``exxdiv``, are
    not checked. If its density fitting only has the k = k' integrals, PT2 runs
    on a copy with the full tensor, and the assigned object does not change.

    Args:
        cell : Cell
        xc : str, tuple or DoubleHybridFunctional
            See :func:`pyscf.pbc.dh.parse_dh_xc`. The parsed functional is in
            ``xc_dh``.

    Attributes:
        kpts : (nkpts, 3) ndarray or KPoints
            Absolute k-points, or a KPoints object reduced by time-reversal
            symmetry only. With KPoints, ``mf_s`` holds the irreducible
            k-points and KMP2 runs on the full BZ. ``reset(cell)`` keeps the
            fractional coordinates fixed, so scanners follow lattice changes.
        df_backend : str
            'gdf', 'rsdf' or 'fft'.
        auxbasis : str, dict or None
            Auxiliary basis for 'gdf' and 'rsdf'; None keeps the PySCF default.
            Not allowed with 'fft'.
        conv_tol, conv_tol_grad, grids_level :
            Applied to the SCF object when not None.
        kappa : float or None
            kappa-MP2 regularization strength (1/Hartree); overrides
            ``xc_dh.kappa``. None in both means plain MP2.
        dispersion_correction : callable (cell, functional) -> float
            Overrides the D3 correction selected by ``xc_dh.dispersion``.
        min_gap : float or None
            Indirect (fundamental) gap in Hartree, the lowest virtual minus the
            highest occupied orbital energy over all k-points; set by
            :meth:`check_reference`.
        min_direct_gap : float or None
            Smallest occupied-virtual gap at a single k-point.
        pt2_backend : str or callable
            'kmp2' (default), 'kpnomp2' ('kpno'), 'kdosvmp2' ('kdosv'), or a
            callable factory ``(mf_s, frozen, kappa) -> mp_obj``, where
            ``mp_obj`` has the interface of PySCF MP2: ``kernel(with_t2=...)``,
            ``e_corr_os`` and ``e_corr_ss``. The local backends load
            ``pyscf.pbc.lpno`` lazily. A callable gets the k-points of ``mf_s``
            in the given order, while PySCF KMP2 itself is only correct in the
            order of ``cell.make_kpts``.
        lpno_kwargs : dict or None
            Options for the local backends. Supports ``kmesh``, ``lo_method``
            ('kscdm' by default, or 'kpipek'), ``lo_builder``, ``lo_coeff``,
            and solver options of the local MP2 object such as ``thresh_pno``,
            ``thresh_distpair``, ``thresh_coupling``, and ``pbc_osv_mode``.
            Reference data, results, methods and private attributes are
            rejected.

    Saved results:
        e_tot, e_scf, e_dfa, e_pt2, e_disp : float
            Total energy and its parts. ``e_pt2`` is scaled by the functional.
        e_corr_os, e_corr_ss : float
            Unscaled opposite-spin and same-spin PT2 energies.
        mf_s, mf_n, mmp :
            SCF object, object that evaluates ``xc_nscf``, and MP2 object.
    """
    _keys = {
        'mol', 'xc_dh', 'df_backend', 'auxbasis', 'exxdiv', 'frozen', 'with_t2',
        'dispersion_correction', 'conv_tol', 'conv_tol_grad', 'grids_level', 'min_gap_ha',
        'allow_small_gap', 'allow_fractional_occ', 'lpno_kwargs', 'min_gap', 'min_direct_gap',
        'mf_n', 'mmp', 'e_scf', 'e_dfa', 'e_pt2', 'e_disp', 'e_tot', 'e_corr_os', 'e_corr_ss',
    }

    def __init__(self, cell, xc='B2PLYP', *, kpts=None, df_backend='gdf',
                 auxbasis=None, exxdiv='ewald', frozen=None, kappa=None, with_t2=False,
                 pt2_backend='kmp2', lpno_kwargs=None, dispersion_correction=None,
                 conv_tol=None, conv_tol_grad=None, grids_level=None,
                 min_gap_ha=0.01, allow_small_gap=False, allow_fractional_occ=False):
        self._check_spin(cell)
        self.mol = cell
        self.stdout = cell.stdout
        self.verbose = cell.verbose
        self.max_memory = cell.max_memory
        self.xc_dh = parse_dh_xc(xc)
        self.kpts = cell.make_kpts([1, 1, 1]) if kpts is None else kpts
        self.df_backend = df_backend
        self.auxbasis = auxbasis
        self.exxdiv = exxdiv
        self.frozen = frozen
        self.kappa = kappa
        self.with_t2 = with_t2
        self.pt2_backend = pt2_backend
        self.lpno_kwargs = lpno_kwargs
        self.dispersion_correction = dispersion_correction
        self.conv_tol = conv_tol
        self.conv_tol_grad = conv_tol_grad
        self.grids_level = grids_level
        self.min_gap_ha = min_gap_ha
        self.allow_small_gap = allow_small_gap
        self.allow_fractional_occ = allow_fractional_occ
        self._check_lpno_kwargs()
        self.reset()

    def _check_spin(self, cell):
        if cell.spin != 0:
            raise NotImplementedError(
                f'{self.__class__.__name__} only supports closed-shell (spin=0) systems.')

    @property
    def cell(self):
        return self.mol

    @property
    def kpts(self):
        return self._kpts

    @kpts.setter
    def kpts(self, kpts):
        self._kpts = _check_kpts(kpts)
        self._scaled_kpts = self.cell.get_scaled_kpts(_full_bz_kpts(self._kpts))

    @property
    def pt2_backend(self):
        return self._pt2_backend

    @pt2_backend.setter
    def pt2_backend(self, backend):
        self._pt2_backend = _normalize_pt2_backend(backend)

    @property
    def kappa(self):
        return self._kappa

    @kappa.setter
    def kappa(self, kappa):
        self._kappa = check_kappa(kappa)

    @property
    def effective_kappa(self):
        return self.kappa if self.kappa is not None else self.xc_dh.kappa

    @property
    def converged(self):
        return bool(self.mf_s is not None and self.mf_s.converged)

    @property
    def mf_s(self):
        return self._mf_s

    @mf_s.setter
    def mf_s(self, mf):
        if mf is not None:
            self._check_mf_s(mf)
            xc = getattr(mf, 'xc', 'HF')
            if not _same_xc(xc, self.xc_dh.xc_scf):
                logger.warn(self, 'mf_s has the functional %s, but %s takes its orbitals from %s.',
                            xc, self.xc_dh.name, self.xc_dh.xc_scf)
        self._mf_s = mf
        self._mf_s_settings = None if mf is None else self._reference_settings()
        self.e_scf = None if mf is None else mf.e_tot
        self.mf_n = self.mmp = self._full_df = None
        self.e_dfa = self.e_pt2 = self.e_disp = self.e_tot = None
        self.e_corr_os = self.e_corr_ss = None
        self.min_gap = self.min_direct_gap = None

    def _check_mf_s(self, mf):
        """Refuse a reference that is unconverged or of another cell or k-points."""
        name = self.__class__.__name__
        if not isinstance(mf, scf.khf.KRHF) or isinstance(mf, scf.krohf.KROHF):
            raise TypeError(f'{name}.mf_s must be a KRHF or KRKS object, got {type(mf).__name__}.')
        kpts = mf.kpts
        if _cell_settings(mf.cell)[1:] != _cell_settings(self.cell)[1:]:
            raise ValueError(f'{name}.mf_s was built for a different cell.')
        if isinstance(kpts, libkpts.KPoints):
            check_time_reversal_only(kpts, name)
        if not _same_kpts(kpts, self.kpts):
            raise ValueError(
                f'{name}.mf_s has other k-points than {name}.kpts. Both need the same k-points '
                'in the same order, and the same use of symmetry.')
        if not mf.converged:
            raise RuntimeError(f'{name}.mf_s SCF did not converge')

    def _reference_settings(self):
        """Settings that define ``mf_s``, as a tuple that compares by value."""
        return (
            _cell_settings(self.cell), self.xc_dh.xc_scf,
            self.conv_tol, self.conv_tol_grad, self.grids_level,
            type(self.kpts).__name__, getattr(self.kpts, 'time_reversal', None),
            len(self.kpts), _full_bz_kpts(self.kpts).tobytes(),
            self.df_backend, repr(self.auxbasis), self.exxdiv,
        )

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        xc = self.xc_dh
        log.info('')
        log.info('******** %s ********', self.__class__)
        log.info('xc = %s', xc.name)
        log.info('xc_scf = %s', xc.xc_scf)
        if xc.xc_nscf is not None:
            log.info('xc_nscf = %s', xc.xc_nscf)
        log.info('c_pt2 = %s  c_os = %s  c_ss = %s', xc.c_pt2, xc.c_os, xc.c_ss)
        if self.effective_kappa is not None:
            log.info('kappa = %s', self.effective_kappa)
        log.info('dispersion = %s', xc.dispersion)
        log.info('frozen = %s', self.frozen)
        if isinstance(self.kpts, libkpts.KPoints):
            log.info('nkpts = %d (%d irreducible)', self.kpts.nkpts, self.kpts.nkpts_ibz)
        else:
            log.info('nkpts = %d', len(self.kpts))
        log.info('df_backend = %s', self.df_backend)
        log.info('auxbasis = %s', self.auxbasis)
        log.info('exxdiv = %s', self.exxdiv)
        log.info('min_gap_ha = %s', self.min_gap_ha)
        log.info('pt2_backend = %s', self.pt2_backend)
        log.info('lpno_kwargs = %s', self.lpno_kwargs)
        return self

    def reset(self, cell=None):
        """Clear SCF and PT2 results and move to ``cell``, keeping fractional k-points.

        A KPoints object is rebuilt, so the caller's object does not change.
        """
        if cell is not None:
            self._check_spin(cell)
            self.mol = cell
            kpts = cell.get_abs_kpts(self._scaled_kpts)
            if isinstance(self._kpts, libkpts.KPoints):
                kpts = libkpts.make_kpts(
                    cell, kpts, time_reversal_symmetry=self._kpts.time_reversal)
            self._kpts = kpts
        self.mf_s = None
        return self

    def check_sanity(self):
        super().check_sanity()
        if self.xc_dh.eval_pt2:
            self._check_pt2_options()
        return self

    def _uses_lpno(self):
        return isinstance(self.pt2_backend, str) and self.pt2_backend in _LPNO_CLASSES

    def _check_lpno_kwargs(self):
        if self.lpno_kwargs is None:
            return
        if not self._uses_lpno():
            raise ValueError("lpno_kwargs requires pt2_backend 'kpnomp2' or 'kdosvmp2', "
                             f'got {self.pt2_backend!r}.')
        if not isinstance(self.lpno_kwargs, Mapping):
            raise TypeError('lpno_kwargs must be a mapping or None, '
                            f'got {type(self.lpno_kwargs).__name__}.')
        reserved = sorted(key for key in self.lpno_kwargs
                          if key in _LPNO_RESERVED_KEYS or key.startswith('_'))
        if reserved:
            raise ValueError('lpno_kwargs cannot set KRDH-managed or private attribute(s): '
                             f"{', '.join(reserved)}.")

    def _check_pt2_options(self):
        check_kappa(self.effective_kappa)
        self._check_lpno_kwargs()
        if self._uses_lpno():
            if self.cell.dimension != 3:
                raise NotImplementedError(
                    f'pt2_backend={self.pt2_backend!r} only supports 3D periodic cells '
                    f'(dimension=3), got dimension={self.cell.dimension}.')
            if self.df_backend == 'fft':
                raise NotImplementedError(
                    f"pt2_backend={self.pt2_backend!r} requires df_backend 'gdf' or 'rsdf', "
                    "got 'fft'.")
            if self.allow_fractional_occ:
                raise NotImplementedError(
                    f'pt2_backend={self.pt2_backend!r} does not support allow_fractional_occ=True.')
            if self.pt2_backend == 'kdosvmp2' and self.effective_kappa is not None:
                raise NotImplementedError(
                    "pt2_backend='kdosvmp2' does not support kappa regularization; use 'kpnomp2'.")
        if not callable(self.pt2_backend):
            check_frozen(self.frozen)
        momentum_conservation(self.cell, _full_bz_kpts(self.kpts))
        if self._uses_lpno():
            self._prepare_lpno()

    def _prepare_lpno(self):
        """Check ``lpno_kwargs`` and return the inputs of the local MP2 object.

        Nothing here needs the SCF.
        """
        backend = self.pt2_backend
        try:
            from pyscf.pbc import lpno
        except ImportError as err:
            raise ImportError(f'pt2_backend={backend!r} requires pyscf.pbc.lpno.') from err

        options = dict(self.lpno_kwargs or {})
        adapter = {key: options.pop(key, None) for key in _LPNO_ADAPTER_KEYS}
        kmesh = _resolve_lpno_kmesh(self.cell, self.kpts, adapter.pop('kmesh'), backend)
        frozen_per_kpt = _resolve_lpno_frozen(self.frozen, self.cell.nelectron // 2, backend)
        lo_method, lo_builder, lo_coeff = (adapter[k] for k in ('lo_method', 'lo_builder', 'lo_coeff'))
        if lo_coeff is not None:
            if lo_builder is not None:
                raise ValueError("Pass at most one of 'lo_coeff' and 'lo_builder' in lpno_kwargs.")
        elif lo_builder is not None:
            if not callable(lo_builder):
                raise ValueError(f"lpno_kwargs['lo_builder'] must be callable, got {lo_builder!r}.")
        elif lo_method is not None and lo_method not in _LPNO_LO_METHODS:
            raise ValueError("lpno_kwargs['lo_method'] must be 'kscdm' or 'kpipek', "
                             f'got {lo_method!r}.')
        mp_cls = getattr(lpno, _LPNO_CLASSES[backend])
        _check_lpno_solver_options(mp_cls, options)
        return lpno, mp_cls, kmesh, frozen_per_kpt, adapter, options

    def _inherit(self, obj):
        """Give a child SCF/MP2 object this driver's output and memory settings."""
        obj.verbose = self.verbose
        obj.stdout = self.stdout
        obj.max_memory = self.max_memory
        return obj

    def _new_ks(self, xc):
        if is_pure_hf(xc):
            mf = scf.KRHF(self.cell, kpts=self.kpts)
        else:
            mf = dft.KRKS(self.cell, kpts=self.kpts, xc=xc)
        mf.exxdiv = self.exxdiv
        if self.df_backend == 'gdf':
            mf = mf.density_fit(auxbasis=self.auxbasis)
        elif self.df_backend == 'rsdf':
            mf = mf.rs_density_fit(auxbasis=self.auxbasis)
        elif self.df_backend != 'fft':
            raise ValueError("df_backend must be 'gdf', 'rsdf', or 'fft'")
        elif self.auxbasis is not None:
            raise ValueError("auxbasis has no effect with df_backend='fft'; "
                             "use 'gdf' or 'rsdf', or leave auxbasis=None")
        return self._inherit(mf)

    def run_scf(self, **kwargs):
        mf = self._new_ks(self.xc_dh.xc_scf)
        if self.conv_tol is not None:
            mf.conv_tol = self.conv_tol
        if self.conv_tol_grad is not None:
            mf.conv_tol_grad = self.conv_tol_grad
        if self.grids_level is not None and hasattr(mf, 'grids'):
            mf.grids.level = self.grids_level
        self.e_scf = mf.kernel(**kwargs)
        if not mf.converged:
            raise RuntimeError(f'{self.__class__.__name__} SCF did not converge')
        self.mf_s = mf
        return mf

    def _ensure_reference(self, **kwargs):
        """Run the SCF if there is none or if its defining settings have changed."""
        if self.mf_s is not None and self._mf_s_settings != self._reference_settings():
            logger.warn(self, 'Reference settings changed after the SCF; running it again.')
            self.reset()
        if self.mf_s is None:
            self.run_scf(**kwargs)
        else:
            self._check_mf_s(self.mf_s)

    def check_reference(self):
        """Return the indirect gap after checking that the reference is gapped and integer-occupied.

        The checks are off for a callable ``pt2_backend`` with ``allow_fractional_occ``.
        """
        self._ensure_reference()
        noccs, homos, lumos, direct_gaps = [], [], [], []
        for e, occ in zip(self.mf_s.mo_energy, self.mf_s.mo_occ):
            e, occ = np.asarray(e).real, np.asarray(occ)
            occupied = occ > OCC_TOL
            noccs.append(int(occupied.sum()))
            if occupied.any():
                homos.append(e[occupied].max())
            if not occupied.all():
                lumos.append(e[~occupied].min())
            if occupied.any() and not occupied.all():
                direct_gaps.append(lumos[-1] - homos[-1])
        self.min_gap = float(min(lumos) - max(homos)) if homos and lumos else None
        self.min_direct_gap = float(min(direct_gaps)) if direct_gaps else None
        if self.min_gap is not None:
            logger.info(self, 'indirect gap = %.6g Ha', self.min_gap)
        if self.min_direct_gap is not None:
            logger.info(self, 'min direct gap = %.6g Ha', self.min_direct_gap)

        if callable(self.pt2_backend) and self.allow_fractional_occ:
            return self.min_gap
        if has_fractional_occ(self.mf_s.mo_occ):
            if not callable(self.pt2_backend):
                raise RuntimeError(
                    'KRDH reference has fractional occupations, and '
                    f'pt2_backend={self.pt2_backend!r} needs occupations of 0 or 2.')
            raise RuntimeError(
                'KRDH reference has fractional occupations. Set '
                'allow_fractional_occ=True to pass it to the callable pt2_backend.')
        if len(set(noccs)) > 1:
            raise RuntimeError(
                'KRDH reference has a different number of occupied orbitals per k-point '
                f'({sorted(set(noccs))}). The reference is metallic and KMP2 cannot run on it.')
        min_gap_ha = -OCC_TOL if self.effective_kappa is not None else self.min_gap_ha
        if (self.min_gap is None or self.min_gap < min_gap_ha) and not self.allow_small_gap:
            raise RuntimeError(
                f'KRDH reference indirect gap {self.min_gap} Ha is below min_gap_ha={min_gap_ha}. '
                'Set allow_small_gap=True to run KMP2 anyway.')
        return self.min_gap

    def _offdiagonal_df(self):
        """Return a DF object with (L|k k') for all k-point pairs.

        PySCF skips the exchange integrals for non-hybrid functionals, but PT2 and a
        hybrid ``xc_nscf`` need them. If ``mf_s.with_df`` is marked as Coulomb-only, the
        result is a copy, so an object from the caller and its ``_cderi_to_save`` file do
        not change. The copy reuses a prebuilt full tensor, and also the only block of a
        single k-point, which serves both. Otherwise it builds a new tensor in a temporary
        file. The copy is kept until ``mf_s`` or its ``with_df`` is replaced.
        """
        source = self.mf_s.with_df
        if not getattr(source, '_j_only', False):
            return source
        if self._full_df is not None and self._full_df[0] is source:
            return self._full_df[1]
        with_df = source.copy()
        if len(source.kpts) == 1 or _has_offdiagonal_df(source):
            with_df._j_only = False
            with_df._rsh_df = {}
        else:
            logger.info(self, 'Building DF integrals for all k-point pairs')
            with_df.reset()
            with_df._cderi_to_save = tempfile.NamedTemporaryFile(dir=lib.param.TMPDIR)
            with_df.build(j_only=False)
        self._full_df = (source, with_df)
        return with_df

    def _pt2_reference(self):
        """Return ``mf_s``, or a shallow copy of it if PT2 needs another DF object."""
        with_df = self._offdiagonal_df()
        if with_df is self.mf_s.with_df:
            return self.mf_s
        mf = self.mf_s.copy()
        mf.with_df = with_df
        return mf

    def energy_dfa(self, **kwargs):
        """Total DFA energy: the SCF energy, or xc_nscf evaluated on the SCF density."""
        self._ensure_reference(**kwargs)
        xc_nscf = self.xc_dh.xc_nscf
        if xc_nscf is None:
            self.mf_n = self.mf_s
            self.e_dfa = as_real(self.mf_s.e_tot, 'E_DFA')
            return self.e_dfa
        self.mf_n = self._new_ks(xc_nscf)
        if hasattr(self.mf_n, 'grids'):
            if hasattr(self.mf_s, 'grids'):
                self.mf_n.grids = self.mf_s.grids
            elif self.grids_level is not None:
                self.mf_n.grids.level = self.grids_level
        self.mf_n.with_df = (self._offdiagonal_df() if libxc.is_hybrid_xc(xc_nscf)
                             else self.mf_s.with_df)
        self.e_dfa = as_real(self.mf_n.energy_tot(dm=self.mf_s.make_rdm1()), 'E_DFA')
        return self.e_dfa

    def _build_lpno_lo(self, mf, lpno, kmesh, frozen_per_kpt, lo_method, lo_builder, lo_coeff):
        if lo_coeff is not None:
            _check_lo_coeff(mf, kmesh, frozen_per_kpt, lo_coeff)
            return lo_coeff
        if lo_builder is None:
            build = getattr(lpno, _LPNO_LO_METHODS[lo_method or 'kscdm'])
        else:
            build = lo_builder
        built = build(self.cell, mf, mf.kpts, kmesh, frozen_per_kpt=frozen_per_kpt)
        if isinstance(built, tuple):
            built, kfrozen = built
            expected = frozen_per_kpt * int(np.prod(kmesh))
            if kfrozen != expected:
                raise ValueError(f'LO builder returned kfrozen={kfrozen}, expected {expected}.')
        if lo_builder is not None:
            _check_lo_coeff(mf, kmesh, frozen_per_kpt, built)
        return built

    def _new_lpno_mp2(self):
        lpno, mp_cls, kmesh, frozen_per_kpt, adapter, options = self._prepare_lpno()
        if isinstance(self.mf_s.with_df, mdf.MDF):
            raise NotImplementedError(
                f'pt2_backend={self.pt2_backend!r} does not support mixed density fitting (MDF), '
                "whose plane-wave part it would leave out. Use a 'gdf' or 'rsdf' reference.")
        mf = self._pt2_reference()
        if getattr(mf.with_df, '_cderi', None) is None:
            raise NotImplementedError(
                f"pt2_backend={self.pt2_backend!r} requires a density-fitted SCF reference "
                "('gdf' or 'rsdf').")
        lo_coeff = self._build_lpno_lo(mf, lpno, kmesh, frozen_per_kpt, **adapter)
        kwargs = {'frozen': frozen_per_kpt * int(np.prod(kmesh)), 'kmesh': kmesh}
        if self.effective_kappa is not None:
            kwargs['kappa'] = self.effective_kappa
        pt = self._inherit(mp_cls(mf, lo_coeff, **kwargs))
        for key, val in options.items():
            if not hasattr(pt, key):
                raise _unknown_lpno_option(mp_cls, key)
            setattr(pt, key, val)
        pt.check_sanity()
        return pt

    def _new_mp2(self):
        if self._uses_lpno():
            return self._new_lpno_mp2()
        mf = self._pt2_reference()
        if callable(self.pt2_backend):
            pt = self.pt2_backend(mf, self.frozen, self.effective_kappa)
        elif self.effective_kappa is not None:
            pt = KappaKMP2(mf, self.effective_kappa, frozen=self.frozen)
        else:
            pt = configure_kmp2(mp.KMP2(closed_shell_kmf(mf, 'KMP2'), frozen=self.frozen))
        return self._inherit(pt)

    def energy_pt2(self, **kwargs):
        """PT2 energy scaled by the functional; 0 if the functional has no PT2 part."""
        xc = self.xc_dh
        if not xc.eval_pt2:
            logger.warn(self, 'Functional %s has no PT2 part (c_pt2 = %s, c_os = %s, c_ss = %s).',
                        xc.name, xc.c_pt2, xc.c_os, xc.c_ss)
            self.e_corr_os = self.e_corr_ss = self.e_pt2 = 0.0
            return self.e_pt2
        self._check_pt2_options()
        self._ensure_reference(**kwargs)
        self.check_reference()
        self.mmp = self._new_mp2()
        self.mmp.kernel(with_t2=self.with_t2)
        if not getattr(self.mmp, 'converged', True):
            raise RuntimeError(f'{self.__class__.__name__} PT2 ({self.mmp.__class__.__name__}) '
                               'did not converge.')
        self.e_corr_os = as_real(self.mmp.e_corr_os, 'e_corr_os')
        self.e_corr_ss = as_real(self.mmp.e_corr_ss, 'e_corr_ss')
        self.e_pt2 = xc.c_pt2 * (xc.c_os * self.e_corr_os + xc.c_ss * self.e_corr_ss)
        return self.e_pt2

    def energy_dispersion(self):
        correction = self.dispersion_correction
        if correction is None and self.xc_dh.dispersion:
            correction = dispersion.correction
        self.e_disp = 0.0 if correction is None else float(correction(self.cell, self.xc_dh))
        return self.e_disp

    def kernel(self, **kwargs):
        if kwargs or self.e_tot is not None:
            self.reset()
        self.check_sanity()
        self.dump_flags()
        e_disp = self.energy_dispersion()
        self.e_tot = self.energy_dfa(**kwargs) + self.energy_pt2() + e_disp
        self.e_disp = e_disp
        logger.note(self, 'E(%s) = %.15g', self.xc_dh.name, self.e_tot)
        return self.e_tot

    def nuc_grad_method(self):
        raise NotImplementedError(
            f'Analytic gradients are not implemented for {self.__class__.__name__}.')

    def as_scanner(self):
        """Return a function of a cell or geometry that gives the total energy."""
        if isinstance(self, lib.SinglePointScanner):
            return self

        class SinglePointScanner(self.__class__, lib.SinglePointScanner):
            def __init__(self, dh):
                self.__dict__.update(dh.__dict__)

            def __call__(self, cell_or_geom, **kwargs):
                if isinstance(cell_or_geom, gto.MoleBase):
                    cell = cell_or_geom
                else:
                    cell = self.cell.set_geom_(cell_or_geom, inplace=False)
                self.reset(cell)
                return self.kernel(**kwargs)

        return SinglePointScanner(self)
