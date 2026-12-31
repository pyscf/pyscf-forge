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

'''Initial orbital guesses for perfect-pairing GVB.

References:
    Q. Wang, J. Zou, E. Xu, P. Pulay, and S. Li, "Automatic Construction of
    the Initial Orbitals for Efficient Generalized Valence Bond Calculations
    of Large Systems", J. Chem. Theory Comput. 15, 141-153 (2019).
'''

import numpy
import scipy.linalg
from scipy.optimize import linear_sum_assignment

from pyscf import gto
from pyscf import scf
from pyscf.data.elements import chemcore
from pyscf.lib import logger
from pyscf.lo.boys import Boys, dipole_integral
from pyscf.lo.pipek import PipekMezey


def estimate_npair(mol, ncore=None, nopen=None, minimal_basis='sto-6g'):
    '''Estimate the number of GVB pairs from the minimal-basis rule.

    Uses the rule of Wang et al. (J. Chem. Theory Comput. 2019, 15, 141):
    the number of pairs is the smaller of the number of virtual orbitals in
    a minimal basis and the number of valence doubly occupied orbitals.

    Args:
        mol : gto.Mole
            Molecule object.
        ncore : int or None
            Number of chemical core orbitals excluded from the valence count.
            Defaults to :func:`pyscf.data.elements.chemcore`.
        nopen : int or None
            Number of high-spin singly occupied orbitals.  Defaults to
            ``mol.spin``.
        minimal_basis : str, default 'sto-6g'
            Minimal basis used to count virtual orbitals.

    Returns:
        int: estimated number of GVB pairs.
    '''
    if nopen is None:
        nopen = int(mol.spin)
    if ncore is None:
        ncore = chemcore(mol)
    nelec = mol.nelectron
    if nelec < nopen or (nelec - nopen) % 2 != 0:
        raise ValueError('Inconsistent electron count and nopen')
    n_val_doubly_occ = (nelec - nopen) // 2 - ncore
    if n_val_doubly_occ < 0:
        raise ValueError('ncore exceeds the number of doubly occupied orbitals')
    mol_min = mol.copy()
    mol_min.basis = minimal_basis
    mol_min.verbose = 0
    mol_min.build()
    n_min_vir = mol_min.nao_nr() - (nelec + nopen) // 2
    return int(max(0, min(n_min_vir, n_val_doubly_occ)))


def _reference_orbitals(mf):
    '''Return (mo, double_occ, single_occ, virt) column indices.'''
    mo = numpy.asarray(mf.mo_coeff)
    if mo.ndim != 2:
        raise NotImplementedError(
            'The RHF-based GVB guess requires restricted or ROHF orbitals')
    nmo = mo.shape[1]
    occ = getattr(mf, 'mo_occ', None)
    if occ is None or numpy.ndim(occ) != 1 or len(occ) != nmo:
        nocc = (mf.mol.nelectron + int(mf.mol.spin)) // 2
        occ = numpy.zeros(nmo)
        occ[:nocc] = 2.0
    occ = numpy.asarray(occ)
    dbl = [i for i in range(nmo) if occ[i] > 1.5]
    sing = [i for i in range(nmo) if 0.5 < occ[i] < 1.5]
    virt = [i for i in range(nmo) if occ[i] < 0.5]
    return mo, dbl, sing, virt


def _localize_stability_loop(loc, backend='newton', max_cycle=10,
                             verbose=0):
    '''Check localizer stability and re-localize if needed.'''
    log = logger.new_logger(loc, verbose)
    if backend == 'jacobi' and hasattr(loc, 'stability_jacobi'):
        stability = loc.stability_jacobi
    else:
        stability = loc.stability
    mo_coeff = loc.mo_coeff
    stable = False
    for icyc in range(max_cycle):
        mo_coeff, stable = stability(verbose=log.verbose, return_status=True)
        if stable:
            break
        log.info('Try to optimize orbitals until stable, attempt %d', icyc + 1)
        mo_coeff = loc.kernel(mo_coeff)
    if not stable:
        log.warn('Stability optimization failed after %d attempts', max_cycle)
    loc.mo_coeff = mo_coeff
    return mo_coeff


def _localize_space(mol, mo, method='pm', verbose=0, check_loc_stability=True):
    '''Localize a set of orthonormal orbitals.'''
    if verbose is None:
        verbose = mol.verbose
    mo = numpy.asarray(mo, dtype=float)
    if method is None or method is False or mo.shape[1] <= 1:
        return mo.copy()
    method = str(method).lower()
    if method in ('boys', 'boy'):
        loc = Boys(mol, mo)
        backend = 'newton'
    elif method in ('pm', 'pipek', 'pipek-mezey', 'pipekmezey'):
        loc = PipekMezey(mol, mo)
        backend = 'jacobi'
    else:
        raise ValueError('Unknown localization method %r' % (method,))
    loc.verbose = verbose
    lo = loc.kernel(mo)
    if check_loc_stability:
        try:
            lo = _localize_stability_loop(
                loc, backend=backend, verbose=verbose)
        except Exception as exc:
            logger.new_logger(mol, verbose).warn(
                'Localization stability check failed: %s', exc)
    return numpy.asarray(lo, dtype=float)


def _pair_by_tdm(mol, occ_mo, vir_mo, npair=None, verbose=0):
    '''Pair localized occupied and virtual orbitals by transition dipoles.'''
    occ_mo = numpy.asarray(occ_mo, dtype=float)
    vir_mo = numpy.asarray(vir_mo, dtype=float)
    nocc = occ_mo.shape[1]
    nvir = vir_mo.shape[1]
    if npair is None:
        npair = min(nocc, nvir)
    if npair > nocc or npair > nvir:
        raise ValueError(
            'Not enough localized orbitals to form %d pairs (%d occ, %d vir)'
            % (npair, nocc, nvir))

    mo = numpy.hstack((occ_mo, vir_mo))
    dip = dipole_integral(mol, mo)
    trans = dip[:, :nocc, nocc:]
    tdm = numpy.einsum('xia,xia->ia', trans, trans)

    rows, cols = linear_sum_assignment(tdm, maximize=True)
    vals = tdm[rows, cols]
    order = numpy.argsort(vals)[::-1]
    rows = rows[order][:npair]
    cols = cols[order][:npair]
    vals = vals[order][:npair]
    pairs = [(int(i), int(j), float(v)) for i, j, v in zip(rows, cols, vals)]
    return pairs, tdm


def _minimal_basis_virtuals(mol, minimal_basis, verbose=0):
    '''Build virtual orbitals in a minimal reference basis.'''
    mol_min = mol.copy()
    mol_min.basis = minimal_basis
    mol_min.verbose = 0
    mol_min.build()
    if mol_min.spin != 0:
        mf_min = scf.ROHF(mol_min)
    else:
        mf_min = scf.RHF(mol_min)
    mf_min.verbose = 0
    mf_min.kernel()
    mo_min, _, _, virt_min = _reference_orbitals(mf_min)
    return mol_min, mo_min[:, virt_min]


def _is_uhf_reference(mf):
    mo = getattr(mf, 'mo_coeff', None)
    if isinstance(mo, (tuple, list)):
        return True
    return mo is not None and numpy.ndim(mo) == 3


def _uno_from_density(mf):
    '''Diagonalize the spin-summed UHF density matrix to get UNOs.'''
    dm = mf.make_rdm1()
    if isinstance(dm, (tuple, list)) or numpy.ndim(dm) == 3:
        dm = dm[0] + dm[1]
    mol = mf.mol
    S = mol.intor_symmetric('int1e_ovlp')
    A = S @ dm @ S
    occ, coeff = scipy.linalg.eigh(A, b=S)
    order = numpy.argsort(occ)[::-1]
    return coeff[:, order], occ[order]


def build_uno_guess(mol, mf, ncore, npair, nopen=0,
                    localize='pm', check_loc_stability=True, verbose=None):
    '''Construct GVB orbitals from UHF natural orbitals (UNOs).

    This is the UHF-based scheme (scheme II of Wang et al. 2019) using the
    simpler total-density diagonalization from pyAutoMR: diagonalize the
    spin-summed UHF density matrix in the AO overlap metric, sort the natural
    orbitals by descending occupation, then localize and transition-dipole
    pair the active occupied/virtual spaces.

    Args:
        mol : gto.Mole
            Molecule object.
        mf : UHF object
            Converged UHF reference calculation.
        ncore : int
            Number of inactive doubly occupied orbitals.
        npair : int
            Number of GVB pairs.
        nopen : int, default 0
            Number of high-spin singly occupied orbitals.
        localize : str or None, default 'pm'
            Localization method for active occupied and active virtual spaces:
            ``'pm'`` (Pipek-Mezey), ``'boys'``, or ``None``.
        check_loc_stability : bool, default True
            Run the PySCF localizer stability check after localization.
        verbose : int or None
            Logging level; defaults to ``mol.verbose``.

    Returns:
        (mo_coeff, info) where ``mo_coeff`` is ordered as inactive core,
        interleaved pairs ``(g_k, u_k)``, open-shell orbitals, and remaining
        virtuals.  ``info`` contains ``scheme='uno'``, ``uno_occ`` (sorted UNO
        occupations), ``pairs``, ``tdm``, and the guess options.
    '''
    if verbose is None:
        verbose = mol.verbose
    log = logger.new_logger(mol, verbose)
    if not _is_uhf_reference(mf):
        raise ValueError('UNO guess requires a UHF reference object')
    if not getattr(mf, 'converged', True):
        log.warn('UHF reference for GVB UNO guess is not converged')
    uno_mo, uno_occ = _uno_from_density(mf)

    nmo = uno_mo.shape[1]
    ncas = 2 * npair + nopen
    if ncore < 0 or npair < 0 or nopen < 0:
        raise ValueError('ncore, npair, and nopen must be non-negative')
    if ncore + ncas > nmo:
        raise ValueError(
            'Not enough UNO orbitals: need ncore+ncas=%d, got %d'
            % (ncore + ncas, nmo))

    core = uno_mo[:, :ncore]
    pair_occ_uno = uno_mo[:, ncore:ncore + npair]
    open_orbs = uno_mo[:, ncore + npair:ncore + npair + nopen]
    pair_vir_uno = uno_mo[:, ncore + npair + nopen:ncore + ncas]
    rest_vir = uno_mo[:, ncore + ncas:]

    if npair == 0:
        columns = [core]
        if nopen > 0:
            columns.append(open_orbs)
        if rest_vir.shape[1] > 0:
            columns.append(rest_vir)
        mo_out = numpy.hstack(columns)
        return numpy.asarray(mo_out, dtype=float), {
            'scheme': 'uno', 'ncore': ncore, 'npair': 0, 'nopen': nopen,
            'localize': localize, 'pairs': [], 'tdm': None,
            'uno_occ': uno_occ,
        }

    loc_occ = _localize_space(
        mol, pair_occ_uno, localize, verbose, check_loc_stability)
    loc_vir = _localize_space(
        mol, pair_vir_uno, localize, verbose, check_loc_stability)
    pairs, tdm = _pair_by_tdm(
        mol, loc_occ, loc_vir, npair=npair, verbose=verbose)
    if len(pairs) != npair:
        raise ValueError('Pairing produced %d pairs, expected %d'
                         % (len(pairs), npair))
    pair_occ = loc_occ[:, [p[0] for p in pairs]]
    pair_vir = loc_vir[:, [p[1] for p in pairs]]

    columns = [core]
    for k in range(npair):
        columns.append(pair_occ[:, k:k + 1])
        columns.append(pair_vir[:, k:k + 1])
    if nopen > 0:
        columns.append(open_orbs)
    if rest_vir.shape[1] > 0:
        columns.append(rest_vir)
    mo_out = numpy.hstack(columns)

    info = {
        'scheme': 'uno',
        'ncore': ncore,
        'npair': npair,
        'nopen': nopen,
        'localize': localize,
        'pairs': pairs,
        'tdm': tdm,
        'uno_occ': uno_occ,
    }
    log.debug('GVB UNO guess: %d pairs, min pair TDM %.3g',
              npair, min(p[2] for p in pairs))
    return numpy.asarray(mo_out, dtype=float), info


def build_rhf_guess(mol, mf, ncore, npair, nopen=0,
                    localize='pm', minimal_basis='sto-6g',
                    pair_method='tdm', check_loc_stability=True, verbose=None):
    '''Construct GVB orbitals from an RHF/ROHF reference.

    Args:
        mol : gto.Mole
            Working-basis molecule.
        mf : RHF or ROHF object
            Converged reference calculation on ``mol``.
        ncore : int
            Number of inactive doubly occupied orbitals.
        npair : int
            Number of GVB pairs.
        nopen : int, default 0
            Number of high-spin singly occupied orbitals.
        localize : str or None, default 'pm'
            Localization method for the active occupied and active virtual
            spaces: ``'pm'`` (Pipek-Mezey), ``'boys'``, or ``None``.
        minimal_basis : str, default 'sto-6g'
            Minimal basis used to project active virtual orbitals.
        pair_method : str, default 'tdm'
            Pairing method.  Currently only ``'tdm'`` (transition-dipole
            assignment) is supported.
        check_loc_stability : bool, default True
            Run the PySCF localizer stability check after localization.
        verbose : int or None
            Logging level; defaults to ``mol.verbose``.

    Returns:
        (mo_coeff, info) where ``mo_coeff`` is ordered as inactive core,
        interleaved pairs ``(g_k, u_k)``, open-shell orbitals, and remaining
        virtuals.  ``info`` is a dict with keys ``scheme``, ``ncore``,
        ``npair``, ``nopen``, ``localize``, ``minimal_basis``,
        ``pair_method``, ``pairs``, ``tdm``, and ``singular_values``.

    Raises:
        ValueError: if the reference occupations, requested pair count, or
            minimal-basis virtual space are incompatible.
    '''
    if verbose is None:
        verbose = mol.verbose
    log = logger.new_logger(mol, verbose)
    if pair_method not in ('tdm',):
        raise ValueError('Unsupported pair_method %r' % (pair_method,))

    mo, dbl, sing, virt = _reference_orbitals(mf)
    if len(dbl) != ncore + npair:
        raise ValueError(
            'Reference has %d doubly occupied orbitals, expected ncore+npair=%d'
            % (len(dbl), ncore + npair))
    if len(sing) < nopen:
        raise ValueError(
            'Reference has %d singly occupied orbitals, expected at least %d'
            % (len(sing), nopen))
    if npair == 0:
        core = dbl[:ncore]
        open_orbs = sing[:nopen]
        used = set(core + open_orbs)
        rest = [i for i in range(mo.shape[1]) if i not in used]
        return numpy.asarray(mo[:, core + open_orbs + rest], dtype=float), {
            'scheme': 'rhf', 'ncore': ncore, 'npair': 0, 'nopen': nopen,
            'localize': localize, 'minimal_basis': minimal_basis,
            'pair_method': pair_method, 'pairs': [], 'tdm': None,
            'singular_values': None,
        }

    if len(virt) < npair:
        raise ValueError(
            'Reference has only %d virtual orbitals for %d pairs'
            % (len(virt), npair))

    # 1. Select active virtuals by maximum overlap with minimal-basis
    #    virtual orbitals.
    mol_min, vir_min = _minimal_basis_virtuals(mol, minimal_basis, verbose)
    if vir_min.shape[1] < npair:
        raise ValueError(
            'Minimal basis %s has only %d virtual orbitals for %d pairs'
            % (minimal_basis, vir_min.shape[1], npair))
    S_cross = gto.intor_cross('int1e_ovlp', mol, mol_min)

    C_vir_work = mo[:, virt]
    overlap = C_vir_work.T @ S_cross @ vir_min
    U, sv, Vt = scipy.linalg.svd(overlap, full_matrices=True)
    C_vir_rot = C_vir_work @ U
    active_vir = C_vir_rot[:, :npair]
    rest_vir = C_vir_rot[:, npair:]

    # 2. Localize active occupied and active virtual spaces separately.
    active_occ = mo[:, dbl[ncore:]]
    loc_occ = _localize_space(
        mol, active_occ, localize, verbose, check_loc_stability)
    loc_vir = _localize_space(
        mol, active_vir, localize, verbose, check_loc_stability)

    # 3. Pair localized occupied and virtual orbitals by transition dipoles.
    pairs, tdm = _pair_by_tdm(
        mol, loc_occ, loc_vir, npair=npair, verbose=verbose)
    if len(pairs) != npair:
        raise ValueError('Pairing produced %d pairs, expected %d'
                         % (len(pairs), npair))
    pair_occ_idx = [p[0] for p in pairs]
    pair_vir_idx = [p[1] for p in pairs]
    pair_occ = loc_occ[:, pair_occ_idx]
    pair_vir = loc_vir[:, pair_vir_idx]

    # 4. Assemble orbitals in the GVB internal order.
    core = mo[:, dbl[:ncore]]
    open_orbs = mo[:, sing[:nopen]]
    columns = [core]
    for k in range(npair):
        columns.append(pair_occ[:, k:k + 1])
        columns.append(pair_vir[:, k:k + 1])
    if nopen > 0:
        columns.append(open_orbs)
    if rest_vir.shape[1] > 0:
        columns.append(rest_vir)
    mo_out = numpy.hstack(columns)

    info = {
        'scheme': 'rhf',
        'ncore': ncore,
        'npair': npair,
        'nopen': nopen,
        'localize': localize,
        'minimal_basis': minimal_basis,
        'pair_method': pair_method,
        'pairs': pairs,
        'tdm': tdm,
        'singular_values': sv,
    }
    log.debug('GVB RHF guess: %d pairs, %d singular values, min pair TDM %.3g',
              npair, len(sv), min(p[2] for p in pairs))
    return mo_out, info
