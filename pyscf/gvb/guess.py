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
#          Junjie Yang <yangjunjie0320@gmail.com>

'''Initial orbital guesses for perfect-pairing GVB.

References:
    Q. Wang, J. Zou, E. Xu, P. Pulay, and S. Li, "Automatic Construction of
    the Initial Orbitals for Efficient Generalized Valence Bond Calculations
    of Large Systems", J. Chem. Theory Comput. 15, 141-153 (2019).
'''

import numpy
import scipy.linalg
from scipy.optimize import linear_sum_assignment

from pyscf import gto, lib, lo, scf
from pyscf.data.elements import chemcore
from pyscf.lib import logger
from pyscf.lo.boys import Boys, dipole_integral
from pyscf.lo.pipek import PipekMezey
from pyscf.scf import hf as scf_hf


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


def _choose_minbas_virtuals(mol, mo, virt, npair, minimal_basis, verbose=0):
    '''Select active virtuals by overlap with the minimal-basis virtuals.'''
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
    return C_vir_rot[:, :npair], C_vir_rot[:, npair:], sv


def _choose_iao_virtuals(mol, mo, virt, npair):
    '''Select candidate active virtuals by overlap with IAO reference space.'''
    c_vir = mo[:, virt]
    c_vir_cand = c_vir
    c_vir_extra = numpy.zeros((mo.shape[0], 0))
    try:
        pmol = lo.iao.reference_mol(mol)
        s12 = gto.intor_cross('int1e_ovlp', mol, pmol)
        s22 = pmol.intor_symmetric('int1e_ovlp')
        e2, v2 = scipy.linalg.eigh(s22)
        s22_inv_half = (v2 / numpy.sqrt(numpy.maximum(e2, 1e-12))) @ v2.T
        proj = c_vir.T @ s12 @ s22_inv_half
        u_v, sv, _ = scipy.linalg.svd(proj, full_matrices=True)
        n_val_vir = int(numpy.sum(sv > 0.3))
        if n_val_vir < npair:
            n_val_vir = int(numpy.sum(sv > 0.1))
        if n_val_vir >= npair:
            c_vir_cand = c_vir @ u_v[:, :n_val_vir]
            c_vir_extra = c_vir @ u_v[:, n_val_vir:]
    except Exception:
        c_vir_cand = c_vir
        c_vir_extra = numpy.zeros((mo.shape[0], 0))
    return c_vir_cand, c_vir_extra


def _pair_by_exchange(mol, mf, loc_occ, c_vir_cand, npair, localize='pm',
                      check_loc_stability=True, with_df=None):
    '''Pair localized occupied/virtual orbitals by exchange coupling.'''
    n_occ_l = loc_occ.shape[1]
    n_vir_c = c_vir_cand.shape[1]
    nao = loc_occ.shape[0]
    common = dict(check_loc_stability=check_loc_stability, verbose=0)

    def _localize(c_sub):
        return _localize_space(mol, c_sub, localize, **common)

    def _exact_jk(dm, with_k=True):
        if getattr(mf, 'with_df', None) is not None:
            return scf_hf.get_jk(mol, dm, hermi=1, with_k=with_k)
        return mf.get_jk(mol, dm, hermi=1, with_k=with_k)

    use_df = with_df is not None
    if use_df and getattr(with_df, '_cderi', None) is None:
        with_df.build()

    fock_ref = mf.get_fock()
    if numpy.ndim(fock_ref) == 3:
        fock_ref = 0.5 * (fock_ref[0] + fock_ref[1])

    if n_vir_c <= 80:
        if use_df:
            k_iab = numpy.zeros((n_occ_l, n_vir_c, n_vir_c), dtype=float)
            v_occ_q = []
            for eri1 in with_df.loop():
                chol_ao = lib.unpack_tril(eri1)
                naux_blk = chol_ao.shape[0]
                half_o = numpy.dot(chol_ao.reshape(-1, nao), loc_occ).reshape(
                    naux_blk, nao, n_occ_l)
                m_ov = numpy.einsum('qui,ua->qia', half_o, c_vir_cand)
                k_iab += numpy.einsum('qia,qib->iab', m_ov, m_ov)
                v_occ_q.append(numpy.einsum('ui,qui->qi', loc_occ, half_o))
            v_occ_all = numpy.vstack(v_occ_q)
        else:
            dm_occ = numpy.einsum('ui,vi->iuv', loc_occ, loc_occ)
            vj_occ, vk_occ = _exact_jk(dm_occ, with_k=True)
            k_iab = numpy.einsum('ua,iuv,vb->iab', c_vir_cand, vk_occ, c_vir_cand)

        npairs_m = min(n_occ_l, n_vir_c)
        if n_occ_l > n_vir_c:
            tr_k = numpy.einsum('iaa->i', k_iab)
            cand_o = numpy.argsort(-tr_k)[:npairs_m].tolist()
        else:
            cand_o = list(range(n_occ_l))

        k_sub = k_iab[cand_o]
        k_diag = numpy.diagonal(k_sub, axis1=1, axis2=2)
        r_idx, c_idx = linear_sum_assignment(-k_diag)
        matched_o = [cand_o[r] for r in r_idx]
        matched_v = c_idx.tolist()
        unmatched_v = [a for a in range(n_vir_c) if a not in set(matched_v)]
        v_order = matched_v + unmatched_v
        k_rot = k_iab[matched_o][:, v_order, :][:, :, v_order].copy()
        u_vir = numpy.eye(n_vir_c, dtype=float)

        for _ in range(40):
            max_ang = 0.0
            for p in range(npairs_m):
                for q in range(p + 1, n_vir_c):
                    a_pp = k_rot[p, p, p] - k_rot[p, q, q]
                    a_pq = k_rot[p, p, q]
                    if q < npairs_m:
                        a_pp -= k_rot[q, p, p] - k_rot[q, q, q]
                        a_pq -= k_rot[q, p, q]
                    th = 0.5 * float(numpy.arctan2(2.0 * a_pq, a_pp))
                    if abs(th) < 1e-10:
                        continue
                    if abs(th) > max_ang:
                        max_ang = abs(th)
                    cs, sn = numpy.cos(th), numpy.sin(th)
                    kp = k_rot[:, :, p].copy()
                    kq = k_rot[:, :, q].copy()
                    k_rot[:, :, p] = cs * kp + sn * kq
                    k_rot[:, :, q] = -sn * kp + cs * kq
                    kp = k_rot[:, p, :].copy()
                    kq = k_rot[:, q, :].copy()
                    k_rot[:, p, :] = cs * kp + sn * kq
                    k_rot[:, q, :] = -sn * kp + cs * kq
                    up = u_vir[:, p].copy()
                    uq = u_vir[:, q].copy()
                    u_vir[:, p] = cs * up + sn * uq
                    u_vir[:, q] = -sn * up + cs * uq
            if max_ang < 1e-8:
                break

        cand_vir = c_vir_cand[:, v_order] @ u_vir
        k_pair = numpy.array([k_rot[p, p, p] for p in range(npairs_m)], dtype=float)
        c_om = loc_occ[:, matched_o]
        c_vm = cand_vir[:, :npairs_m]
        if use_df:
            v_vm_q = []
            for eri1 in with_df.loop():
                chol_ao = lib.unpack_tril(eri1)
                naux_blk = chol_ao.shape[0]
                half_v = numpy.dot(chol_ao.reshape(-1, nao), c_vm).reshape(
                    naux_blk, nao, npairs_m)
                v_vm_q.append(numpy.einsum('ua,qua->qa', c_vm, half_v))
            v_vm = numpy.vstack(v_vm_q)
            v_om = v_occ_all[:, matched_o]
            j_ii = numpy.einsum('qi,qi->i', v_om, v_om)
            j_aa = numpy.einsum('qa,qa->a', v_vm, v_vm)
            j_ia = numpy.einsum('qi,qi->i', v_om, v_vm)
        else:
            vj_om = vj_occ[matched_o]
            j_ii = numpy.einsum('ui,iuv,vi->i', c_om, vj_om, c_om)
            j_ia = numpy.einsum('ua,auv,va->a', c_vm, vj_om, c_vm)
            dm_vm = numpy.einsum('ua,va->auv', c_vm, c_vm)
            vj_vm, _ = _exact_jk(dm_vm, with_k=False)
            j_aa = numpy.einsum('ua,auv,va->a', c_vm, vj_vm, c_vm)

        eps_i = numpy.einsum('ui,uv,vi->i', c_om, fock_ref, c_om)
        eps_a = numpy.einsum('ua,uv,va->a', c_vm, fock_ref, c_vm)
        gap = numpy.maximum(
            2.0 * (eps_a - eps_i) + j_aa + j_ii - 4.0 * j_ia + 2.0 * k_pair,
            1e-4)
        cb_weight = numpy.sin(0.5 * numpy.arctan2(2.0 * k_pair, gap))
        top_order = numpy.argsort(-cb_weight)[:npair]
        sel_rows = numpy.array([matched_o[p] for p in top_order], dtype=int)
        sel_cols = numpy.array([int(p) for p in top_order], dtype=int)
        weights = cb_weight[top_order]
    else:
        cand_vir = _localize(c_vir_cand)
        if use_df:
            k_mat = numpy.zeros((n_occ_l, n_vir_c), dtype=float)
            for eri1 in with_df.loop():
                chol_ao = lib.unpack_tril(eri1)
                naux_blk = chol_ao.shape[0]
                half_o = numpy.dot(chol_ao.reshape(-1, nao), loc_occ).reshape(
                    naux_blk, nao, n_occ_l)
                m_ov = numpy.einsum('qui,ua->qia', half_o, cand_vir)
                k_mat += numpy.einsum('qia,qia->ia', m_ov, m_ov)
        else:
            dm_occ = numpy.einsum('ui,vi->iuv', loc_occ, loc_occ)
            _, vk_occ = _exact_jk(dm_occ, with_k=True)
            k_mat = numpy.einsum('ua,iuv,va->ia', cand_vir, vk_occ, cand_vir)
        eps_occ = numpy.einsum('ui,uv,vi->i', loc_occ, fock_ref, loc_occ)
        eps_vir = numpy.einsum('ua,uv,va->a', cand_vir, fock_ref, cand_vir)
        delta = numpy.maximum(eps_vir[None, :] - eps_occ[:, None], 0.05)
        score = numpy.sin(0.5 * numpy.arctan2(2.0 * k_mat, 2.0 * delta))
        row_ind, col_ind = linear_sum_assignment(-score)
        pair_scores = score[row_ind, col_ind]
        top_order = numpy.argsort(-pair_scores)[:npair]
        sel_rows = row_ind[top_order]
        sel_cols = col_ind[top_order]
        weights = pair_scores[top_order]

    return sel_rows, cand_vir, sel_cols, weights


def _build_localized_guess(mol, mf, ncore, npair, nopen=0, localize='pm',
                    proj='minbas', pairing='tdm', minimal_basis='sto-6g',
                    check_loc_stability=True, with_df=None, verbose=None,
                    scheme='rhf'):
    '''Construct a localized GVB initial guess.

    ``proj`` selects the virtual projection (``'minbas'`` or ``'iao'``);
    ``pairing`` selects the pairing method (``'tdm'`` or ``'exchange'``).
    Core selection and valence-occupied localization are shared between all
    variants.
    '''
    if verbose is None:
        verbose = mol.verbose
    proj = str(proj).lower()
    pairing = str(pairing).lower()
    if proj not in ('minbas', 'iao'):
        raise ValueError('Unsupported proj %r' % (proj,))
    if pairing not in ('tdm', 'exchange'):
        raise ValueError('Unsupported pairing %r' % (pairing,))

    (mo, dbl, sing, virt, inner_core, loc_occ, open_orbs) = (
        _prepare_rhf_valence(
            mol, mf, ncore, npair, nopen, localize,
            check_loc_stability=check_loc_stability, verbose=verbose))
    if npair == 0:
        columns = [inner_core]
        if loc_occ.shape[1] > 0:
            columns.append(loc_occ)
        if open_orbs.shape[1] > 0:
            columns.append(open_orbs)
        used = set(dbl[:ncore] + sing[:nopen])
        rest = [i for i in range(mo.shape[1]) if i not in used]
        columns.append(mo[:, rest])
        return numpy.asarray(numpy.hstack(columns), dtype=float), {
            'scheme': scheme, 'ncore': ncore, 'npair': 0, 'nopen': nopen,
            'localize': localize, 'proj': proj, 'pairing': pairing,
            'minimal_basis': minimal_basis, 'pairs': [], 'tdm': None,
            'singular_values': None,
        }
    if len(virt) < npair:
        raise ValueError(
            'Reference has only %d virtual orbitals for %d pairs'
            % (len(virt), npair))

    vir_extra = numpy.zeros((mo.shape[0], 0))
    sv = None
    if proj == 'minbas':
        cand_vir, rest_vir, sv = _choose_minbas_virtuals(
            mol, mo, virt, npair, minimal_basis, verbose)
    else:
        cand_vir, vir_extra = _choose_iao_virtuals(mol, mo, virt, npair)
        rest_vir = numpy.zeros((mo.shape[0], 0))
    if cand_vir.shape[1] < npair:
        raise ValueError(
            'Virtual projection produced %d orbitals for %d pairs'
            % (cand_vir.shape[1], npair))

    tdm = None
    pairs = []
    if pairing == 'tdm':
        vir_loc = _localize_space(
            mol, cand_vir, localize, verbose, check_loc_stability)
        pairs, tdm = _pair_by_tdm(
            mol, loc_occ, vir_loc, npair=npair, verbose=verbose)
        sel_rows = [p[0] for p in pairs]
        sel_vir_cols = [p[1] for p in pairs]
        cand_vir = vir_loc
        weights = [p[2] for p in pairs]
    else:
        sel_rows, cand_vir, sel_vir_cols, weights = _pair_by_exchange(
            mol, mf, loc_occ, cand_vir, npair, localize=localize,
            check_loc_stability=check_loc_stability, with_df=with_df)
        pairs = [(int(r), int(c), float(w))
                 for r, c, w in zip(sel_rows, sel_vir_cols, weights)]

    pair_occ = loc_occ[:, sel_rows]
    pair_vir = cand_vir[:, sel_vir_cols]
    rem_occ = [i for i in range(loc_occ.shape[1]) if i not in set(sel_rows)]
    rem_vir = cand_vir[:, [j for j in range(cand_vir.shape[1])
                           if j not in set(sel_vir_cols)]]

    columns = [inner_core]
    if rem_occ:
        columns.append(loc_occ[:, rem_occ])
    if nopen > 0:
        columns.append(open_orbs)
    for k in range(npair):
        columns.append(pair_occ[:, k:k + 1])
        columns.append(pair_vir[:, k:k + 1])
    if rem_vir.shape[1] > 0:
        columns.append(rem_vir)
    if rest_vir.shape[1] > 0:
        columns.append(rest_vir)
    if vir_extra.shape[1] > 0:
        columns.append(vir_extra)
    mo_out = numpy.hstack(columns)
    info = {
        'scheme': scheme,
        'ncore': ncore,
        'npair': npair,
        'nopen': nopen,
        'localize': localize,
        'proj': proj,
        'pairing': pairing,
        'minimal_basis': minimal_basis,
        'pairs': pairs,
        'tdm': tdm,
        'singular_values': sv,
    }
    log = logger.new_logger(mol, verbose)
    log.debug('GVB localized guess (%s/%s): %d pairs', proj, pairing, npair)
    return numpy.asarray(mo_out, dtype=float), info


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


def _generate_uno(mf):
    '''Generate UHF natural orbitals in the canonical orthonormal subspace.

    Returns ``(c_uno, occ, dm_spin, s1e)`` sorted by descending occupation.
    Working in the retained canonical subspace keeps the construction safe for
    linearly dependent bases (``nmo < nao``).
    '''
    s1e = mf.get_ovlp()
    dm = mf.make_rdm1()
    if isinstance(dm, (tuple, list)):
        dm = numpy.asarray(dm)
    if numpy.ndim(dm) == 3:
        dm_a, dm_b = dm[0], dm[1]
    else:
        dm = 0.5 * (dm + dm.T)
        dm_a = dm_b = 0.5 * dm
    dm_tot = dm_a + dm_b
    dm_spin = dm_a - dm_b

    mf_mo = numpy.asarray(mf.mo_coeff, dtype=float)
    nmo_ref = mf_mo.shape[2] if numpy.ndim(mf_mo) == 3 else mf_mo.shape[1]
    e_s, v_s = scipy.linalg.eigh(s1e)
    idx_s = numpy.argsort(e_s)[::-1][:nmo_ref]
    v_keep = v_s[:, idx_s]
    sqrt_e = numpy.sqrt(numpy.maximum(e_s[idx_s], 1e-14))
    x_can = v_keep / sqrt_e
    s_x = v_keep * sqrt_e
    dm_orth = s_x.T @ dm_tot @ s_x
    occ, u_mat = scipy.linalg.eigh(dm_orth)
    order = numpy.argsort(occ)[::-1]
    c_uno = x_can @ u_mat[:, order]
    return c_uno, occ[order], dm_spin, s1e


def _uno_from_density(mf):
    '''Diagonalize the spin-summed UHF density matrix to get UNOs.'''
    c_uno, occ, _, _ = _generate_uno(mf)
    return c_uno, occ


def build_uno_guess(mf, npair, nopen=None):
    '''Construct UNO-based GVB orbitals with direct spin-density alignment.'''
    mol = mf.mol
    if nopen is None:
        nopen = mol.spin
    c_uno, occ, dm_spin, s1e = _generate_uno(mf)
    nmo = c_uno.shape[1]
    _, nelec_b = mol.nelec
    ncore = nelec_b - npair
    if ncore < 0 or ncore + nopen + 2 * npair > nmo:
        raise ValueError(
            'Invalid GVB partition for UNO: ncore=%d, nopen=%d, npair=%d, nmo=%d'
            % (ncore, nopen, npair, nmo))
    if npair == 0:
        return c_uno.copy()

    c_core = c_uno[:, :ncore]
    c_a = c_uno[:, ncore:ncore + npair]
    c_open = c_uno[:, ncore + npair:ncore + npair + nopen]
    c_b = c_uno[:, ncore + npair + nopen:ncore + 2 * npair + nopen]
    c_vir = c_uno[:, ncore + 2 * npair + nopen:]

    m_spin = c_a.T @ s1e @ dm_spin @ s1e @ c_b
    u_sv, sigma, vt_sv = scipy.linalg.svd(m_spin)
    if numpy.max(sigma) > 1e-4:
        c_a_aligned = c_a @ u_sv
        c_b_aligned = c_b @ vt_sv.T
    else:
        c_a_aligned = c_a[:, ::-1]
        c_b_aligned = c_b

    columns = [c_core]
    if nopen > 0:
        columns.append(c_open)
    for k in range(npair):
        columns.append(c_a_aligned[:, k:k + 1])
        columns.append(c_b_aligned[:, k:k + 1])
    if c_vir.shape[1] > 0:
        columns.append(c_vir)
    return numpy.asarray(numpy.hstack(columns), dtype=float)


def build_loc_uno_guess(mol, mf, ncore, npair, nopen=0,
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
        (mo_coeff, info) where ``mo_coeff`` is in GAMESS order: inactive core,
        open-shell orbitals, interleaved pairs ``(g_k, u_k)``, and remaining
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
    if nopen > 0:
        columns.append(open_orbs)
    for k in range(npair):
        columns.append(pair_occ[:, k:k + 1])
        columns.append(pair_vir[:, k:k + 1])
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


def _prepare_rhf_valence(mol, mf, ncore, npair, nopen, localize,
                         check_loc_stability=True, verbose=None):
    '''Return the shared RHF core/valence/open orbitals for GVB guesses.

    Chemical-core and inactive valence orbitals are kept in the core block;
    the remaining valence doubly occupied orbitals are localized together so
    that the RHF-based (``proj_loc``) and LMO-style guesses share the same
    core and localization step.  The lmo guess in PR #255 corresponds to
    ``proj='iao', pairing='exchange'``.
    '''
    if verbose is None:
        verbose = mol.verbose
    mo, dbl, sing, virt = _reference_orbitals(mf)
    if len(dbl) != ncore + npair:
        raise ValueError(
            'Reference has %d doubly occupied orbitals, expected ncore+npair=%d'
            % (len(dbl), ncore + npair))
    if len(sing) < nopen:
        raise ValueError(
            'Reference has %d singly occupied orbitals, expected at least %d'
            % (len(sing), nopen))
    n_inner = min(chemcore(mol), ncore)
    inner_core = mo[:, dbl[:n_inner]]
    valence_occ = mo[:, dbl[n_inner:]]
    if valence_occ.shape[1] > 1:
        loc_occ = _localize_space(
            mol, valence_occ, localize, verbose, check_loc_stability)
    else:
        loc_occ = valence_occ.copy()
    open_orbs = mo[:, sing[:nopen]]
    return mo, dbl, sing, virt, inner_core, loc_occ, open_orbs



def build_proj_loc_guess(mol, mf, ncore, npair, nopen=0,
                    localize='pm', minimal_basis='sto-6g',
                    pair_method='tdm', check_loc_stability=True, verbose=None,
                    proj='minbas', pairing=None, with_df=None):
    """Construct a localized GVB initial guess from an RHF/ROHF reference.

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
            Localization method: ``'pm'``, ``'boys'``, or ``None``.
        minimal_basis : str, default 'sto-6g'
            Minimal basis used by ``proj='minbas'``.
        pair_method : str, default 'tdm'
            Backward-compatible alias for ``pairing``.
        check_loc_stability : bool, default True
            Run the localizer stability check after localization.
        verbose : int or None
            Logging level; defaults to ``mol.verbose``.
        proj : str, default 'minbas'
            Virtual projection method: ``'minbas'`` or ``'iao'``.
        pairing : str or None
            Pairing method: ``'tdm'`` or ``'exchange'``.  Defaults to
            ``pair_method``.
        with_df : DF object or None
            Optional density-fitting object for exchange pairing.

    Returns:
        (mo_coeff, info) with orbitals in GAMESS order: core, open-shell
        orbitals, interleaved pairs, and remaining virtuals.
    """
    if pairing is None:
        pairing = pair_method
    return _build_localized_guess(
        mol, mf, ncore, npair, nopen=nopen, localize=localize,
        proj=proj, pairing=pairing, minimal_basis=minimal_basis,
        check_loc_stability=check_loc_stability, with_df=with_df,
        verbose=verbose, scheme='rhf')



