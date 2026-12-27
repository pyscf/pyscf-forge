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

"""Strong-pair kappa-MP2 solver on the projected periodic PNO operator D_P.

For finite PNO domains, the strong-pair denominator operator projected onto the
strong-pair subspace is ``D_P = W^T (D_v - F_o) W``, which is strictly real
symmetric in the unweighted strong-pair inner product
``<X, Y> = sum_{(i, j) in strong} Tr(X_{ij}^T Y_{ij})`` and commutes with the
virtual-index transpose ``X_{ij} -> X_{ij}^T``.

Decomposing ``K = K^+ + K^-`` into symmetric and antisymmetric virtual blocks
separates opposite-spin and same-spin channels into orthogonal invariant
subspaces. The matrix functions ``g_kappa(D_P) K`` and ``f_kappa(D_P) K``
(equivalently the exact bounded-interval ``[0, 2*kappa]`` Laplace transforms
of ``exp(-t D_P)``) are evaluated via Lanczos on ``D_P`` when
``kappa * Delta_max`` is moderate, and via shift-and-invert Lanczos on
``(D_P + sigma I)^{-1}`` (solved by diagonally preconditioned CG) when
``kappa * Delta_max`` is large. This guarantees strict occupied-orbital
rotation invariance at zero thresholds, exact convergence to unregularized
finite-PNO KPNOMP2 without screened-pair promotion
(``promote_screened_pairs = False``) as ``kappa -> infinity``, and analytic
stability down to zero band gap.
"""

import numpy as np

from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.lpno.kappa import check_kappa, kappa_amp_factor, kappa_g


def build_symmetric_dp_plans(mp, pair_domain, foo_mask, canonical_only=False):
    """Build packed overlap plans for the exact symmetric projected operator D_P.

    Every strong pair ``(i, j)``, including diagonal pairs ``i == j``, couples
    explicitly to both ``(i, k)`` and ``(k_ref, j_rel)`` so ``D_P`` is strictly
    symmetric on the full strong-pair space without assuming pair-swap symmetry
    of arbitrary test vectors.
    """
    foo = mp.foo
    moe_lo = np.diag(foo)
    plans = {}
    pair_index = mp._get_pair_index()
    osv = pair_domain.osv
    s_osv = osv.S
    w_all = pair_domain.w
    nosv = osv.nosv
    strong_pairs = list(pair_domain.loop_strong_pairs())
    strong_set = set(strong_pairs)

    if canonical_only and not np.iscomplexobj(foo):
        target_pairs, swap_map = pair_index.split_canonical_pairs(strong_pairs)
    else:
        target_pairs, swap_map = strong_pairs, {}
    swap_to_canon = {swap: canon for canon, swap in swap_map.items()}
    sqrt_mult = {p: (np.sqrt(2.0) if p in swap_map else 1.0) for p in target_pairs}

    def _resolve_entry(tgt_pair, t2key, f):
        canon = swap_to_canon.get(t2key)
        if canon is not None:
            src_key, src_trans = canon, True
        else:
            src_key, src_trans = t2key, False
        f_eff = f * (sqrt_mult[tgt_pair] / sqrt_mult[src_key]) if swap_map else f
        return src_key, src_trans, f_eff

    k_lists = pair_domain.precompute_k_lists(foo_mask)
    meta = {}
    for i, j in target_pairs:
        k_list = k_lists.get((i, j))
        if k_list is None:
            k_list = pair_domain.loop_k(i, j, foo_mask)
        ent = []
        for k in k_list:
            if k != j and foo_mask[k, j] and (i, k) in strong_set:
                ent.append(((i, k), (i, k), foo[k, j]))
            if k != i and foo_mask[i, k]:
                k_ref, k_cell = pair_index.ref_cell(k)
                j_rel = pair_index.relative_lo(j, k_cell)
                if (k_ref, j_rel) in strong_set:
                    ent.append(((k_ref, j_rel), (k, j), foo[i, k]))
        meta[(i, j)] = ent

    def osv_s(x, y):
        blk = s_osv[max(x, y), min(x, y)]
        if x < y:
            blk = blk.T.conj()
        if blk.shape != (nosv[x], nosv[y]):
            raise ValueError(
                f'Missing OSV overlap block S[{x}, {y}]: '
                f'expected {(nosv[x], nosv[y])}, got {blk.shape}'
            )
        return blk

    h_cache = {}

    def get_h(x, t2key, orb):
        x_ref, x_cell = pair_index.ref_cell(x)
        ko, lo = orb
        ko_rel = pair_index.relative_lo(ko, x_cell)
        lo_rel = pair_index.relative_lo(lo, x_cell)
        p, q = t2key
        swap = pair_index.swap_ref_pair(p, q)
        if swap != (p, q) and swap < (p, q) and swap[1] in w_all[swap[0]]:
            key = (x_ref, lo_rel, ko_rel)
            p, q = swap
            ko_rel, lo_rel = lo_rel, ko_rel
        else:
            key = (x_ref, ko_rel, lo_rel)
        val = h_cache.get(key)
        if val is None:
            w = w_all[p][q]
            wt = w[:nosv[p]]
            wb = w[nosv[p]:]
            sxk = osv_s(x_ref, ko_rel)
            val = lib.dot(sxk, wt) if sxk.size else None
            if wb.shape[0]:
                sxl = osv_s(x_ref, lo_rel)
                if sxl.size:
                    contrib = lib.dot(sxl, wb)
                    val = contrib if val is None else val + contrib
            if val is None:
                val = np.zeros((nosv[x_ref], w.shape[1]))
            h_cache[key] = val
        return val

    max_bt_size = 0
    for (i, j), ent in meta.items():
        k_mat = pair_domain.K[i][j]
        vij = pair_domain.e[i][j]
        diag = (vij[:, None] + vij) - (moe_lo[i] + moe_lo[j])

        if not ent:
            plans[(i, j)] = {
                'K': k_mat,
                'diag': diag,
                't2_keys': [],
                't2_trans': [],
            }
            continue

        hi = np.hstack([get_h(i, t2key, orb) for t2key, orb, _ in ent])
        w_tgt = w_all[i][j]
        wt = w_tgt[:nosv[i]]
        wb = w_tgt[nosv[i]:]
        s_concat = lib.dot(wt.T.conj(), hi)
        if wb.shape[0]:
            hj = np.hstack([get_h(j, t2key, orb) for t2key, orb, _ in ent])
            s_concat += lib.dot(wb.T.conj(), hj)

        offs = np.cumsum([0] + [w_all[p][q].shape[1] for (p, q), _, _ in ent])
        s_concat_t = np.ascontiguousarray(s_concat.T.conj())
        del s_concat
        bt_size = int(offs[-1]) * k_mat.shape[0]
        if bt_size > max_bt_size:
            max_bt_size = bt_size

        resolved = [_resolve_entry((i, j), t2key, f) for t2key, _, f in ent]
        plans[(i, j)] = {
            'K': k_mat,
            'diag': diag,
            'S_concat_T': s_concat_t,
            't2_keys': [k for k, _, _ in resolved],
            't2_trans': [tr for _, tr, _ in resolved],
            'f_vals': np.asarray([fv for _, _, fv in resolved], dtype=np.float64),
            'offs': offs,
        }

    h_cache.clear()
    bt_buf = np.empty(max_bt_size, dtype=np.float64)
    for plan in plans.values():
        if plan['t2_keys']:
            plan['bt_buf'] = bt_buf

    if canonical_only:
        return plans, target_pairs, swap_map, sqrt_mult
    return plans


def apply_dp(x, plans, strong_pairs):
    """Apply the symmetric projected strong-pair operator D_P to pair dict x."""
    y = {}
    for p in strong_pairs:
        plan = plans[p]
        out = plan['diag'] * x[p]
        t2_keys = plan['t2_keys']
        if t2_keys and out.size:
            offs = plan['offs']
            s_t = plan['S_concat_T']
            f_vals = plan['f_vals']
            t2_trans = plan.get('t2_trans')
            n_pno = plan['K'].shape[0]
            total_k = int(offs[-1])
            if total_k:
                bt = plan['bt_buf'][:total_k * n_pno].reshape(total_k, n_pno)
                for idx, key in enumerate(t2_keys):
                    a0 = int(offs[idx])
                    a1 = int(offs[idx + 1])
                    if a0 == a1:
                        continue
                    blk = bt[a0:a1]
                    x_src = x[key] if (t2_trans is not None and t2_trans[idx]) else x[key].T
                    np.matmul(x_src, s_t[a0:a1], out=blk)
                    blk *= f_vals[idx]
                out = out - np.matmul(bt.T, s_t)
        y[p] = out
    return y


def _pair_dot(a, b, strong_pairs):
    return sum(float(np.sum(a[p] * b[p])) for p in strong_pairs)


def _pcg_shifted_solve(b, plans, strong_pairs, sigma, tol=1e-14, max_iter=100):
    """Solve ``(D_P + sigma * I) x = b`` via diagonally preconditioned CG."""
    m_inv = {p: 1.0 / (plans[p]['diag'] + sigma) for p in strong_pairs}
    x = {p: m_inv[p] * b[p] for p in strong_pairs}
    ax = apply_dp(x, plans, strong_pairs)
    r = {p: b[p] - (ax[p] + sigma * x[p]) for p in strong_pairs}
    z = {p: m_inv[p] * r[p] for p in strong_pairs}
    pvec = {p: z[p].copy() for p in strong_pairs}
    rz = _pair_dot(r, z, strong_pairs)
    bnorm = np.sqrt(max(_pair_dot(b, b, strong_pairs), 0.0))
    if bnorm == 0.0:
        return x, 0, True
    for it in range(1, max_iter + 1):
        if np.sqrt(max(_pair_dot(r, r, strong_pairs), 0.0)) <= tol * bnorm:
            return x, it - 1, True
        ap = apply_dp(pvec, plans, strong_pairs)
        for key in strong_pairs:
            ap[key] += sigma * pvec[key]
        pap = _pair_dot(pvec, ap, strong_pairs)
        if pap <= 0.0:
            raise RuntimeError(
                'kappa-MP2 found a non-positive shifted strong-pair denominator '
                f'operator (sigma={sigma:.3g} Ha); check for an inverted reference.'
            )
        alpha = rz / pap
        for key in strong_pairs:
            x[key] += alpha * pvec[key]
            r[key] -= alpha * ap[key]
            z[key] = m_inv[key] * r[key]
        rz_new = _pair_dot(r, z, strong_pairs)
        beta = rz_new / rz
        for key in strong_pairs:
            pvec[key] = z[key] + beta * pvec[key]
        rz = rz_new
    converged = np.sqrt(max(_pair_dot(r, r, strong_pairs), 0.0)) <= tol * bnorm
    return x, max_iter, bool(converged)


def _lanczos_subspace(rhs, plans, strong_pairs, kappa, with_t2,
                      shift_sigma=None, tol=1e-13, max_iter=60):
    """Evaluate ``g_kappa(D_P) rhs`` and optionally ``-f_kappa(D_P) rhs``."""
    norm0 = np.sqrt(max(_pair_dot(rhs, rhs, strong_pairs), 0.0))
    if norm0 < 1e-15:
        zero = {p: np.zeros_like(rhs[p]) for p in strong_pairs}
        return zero, (zero if with_t2 else None), True, 0

    basis = [{p: rhs[p] / norm0 for p in strong_pairs}]
    alphas = []
    betas = []
    e_prev = None
    converged = False
    pcg_converged = True
    c_y = None
    c_t = None

    for m in range(max_iter):
        if shift_sigma is None:
            w = apply_dp(basis[-1], plans, strong_pairs)
        else:
            w, _, inner_ok = _pcg_shifted_solve(
                basis[-1], plans, strong_pairs, shift_sigma)
            pcg_converged = pcg_converged and inner_ok

        if m > 0:
            b_prev = betas[-1]
            v_prev = basis[-2]
            for p in strong_pairs:
                w[p] -= b_prev * v_prev[p]
        alpha = _pair_dot(basis[-1], w, strong_pairs)
        alphas.append(alpha)
        for p in strong_pairs:
            w[p] -= alpha * basis[-1][p]

        for _ in range(2):
            for v_old in basis:
                ov = _pair_dot(v_old, w, strong_pairs)
                for p in strong_pairs:
                    w[p] -= ov * v_old[p]
        beta = np.sqrt(max(_pair_dot(w, w, strong_pairs), 0.0))

        h_mat = np.diag(alphas)
        if betas:
            h_mat += np.diag(betas, 1) + np.diag(betas, -1)
        ritz_raw, eigvecs = np.linalg.eigh(h_mat)
        if shift_sigma is None:
            lam_vals = ritz_raw
        else:
            if float(ritz_raw.min()) <= 0.0:
                raise RuntimeError(
                    'kappa-MP2 shift-and-invert Lanczos encountered a non-positive '
                    f'Ritz value ({ritz_raw.min():.3g}); check for an inverted reference.'
                )
            lam_vals = (1.0 / ritz_raw) - shift_sigma

        w_eigs = kappa_g(lam_vals, kappa)
        c_y = eigvecs @ (w_eigs * eigvecs[0, :])
        e_est = (norm0**2) * float(c_y[0])
        if with_t2:
            f_eigs = kappa_amp_factor(lam_vals, kappa)
            c_t = eigvecs @ (f_eigs * eigvecs[0, :])

        energy_ok = (
            e_prev is not None
            and abs(e_est - e_prev) <= tol * max(1.0, abs(e_est))
        )
        amp_ok = (
            not with_t2
            or (m >= 2 and abs(float(c_t[-1])) * beta * norm0 <= tol * max(1.0, norm0))
        )
        if beta < 1e-14 or (energy_ok and amp_ok):
            converged = True
            break

        e_prev = e_est
        if m + 1 < max_iter:
            betas.append(beta)
            basis.append({p: w[p] / beta for p in strong_pairs})

    n_vec = len(alphas)
    y = {p: np.zeros_like(rhs[p]) for p in strong_pairs}
    for idx in range(n_vec):
        scale = norm0 * float(c_y[idx])
        v_cur = basis[idx]
        for p in strong_pairs:
            y[p] += scale * v_cur[p]

    t = None
    if with_t2:
        t = {p: np.zeros_like(rhs[p]) for p in strong_pairs}
        for idx in range(n_vec):
            scale = -norm0 * float(c_t[idx])
            v_cur = basis[idx]
            for p in strong_pairs:
                t[p] += scale * v_cur[p]

    return y, t, bool(converged and pcg_converged), n_vec


def solve_strong_pairs_kappa(mp, pair_domain, kappa, with_t2=True,
                             tol=1e-13, max_iter=60, direct_cutoff=120.0):
    """Solve kappa-regularized strong pairs on the projected symmetric operator D_P.

    Returns ``(e_corr_os, e_corr_ss, t2, converged)`` where ``e_corr_os`` and
    ``e_corr_ss`` are ``{(i, j): float}`` dicts with the standard ``KPNOMP2``
    per-pair multiplicity factor (``1`` for ``i == j``, ``2`` for ``i != j``),
    and ``t2`` is ``{(i, j): ndarray}`` when ``with_t2=True`` or ``None``
    otherwise.
    """
    kappa = check_kappa(kappa)
    log = logger.new_logger(mp)
    strong_pairs = list(pair_domain.loop_strong_pairs())
    if not strong_pairs:
        return {}, {}, ({} if with_t2 else None), True

    foo_mask = np.abs(mp.foo) > mp.thresh_foo
    plans, canon_pairs, swap_map, sqrt_mult = build_symmetric_dp_plans(
        mp, pair_domain, foo_mask, canonical_only=True
    )

    d_max = max(
        (float(plans[p]['diag'].max()) for p in canon_pairs if plans[p]['diag'].size),
        default=0.0,
    )
    off_foo = np.abs(mp.foo) * foo_mask
    np.fill_diagonal(off_foo, 0.0)
    f_row_sum = float(np.max(np.sum(off_foo, axis=1)))
    lam_max_est = max(d_max + 2.0 * f_row_sum, 0.0)

    k_plus = {
        p: (0.5 * sqrt_mult[p]) * (plans[p]['K'] + plans[p]['K'].T)
        for p in canon_pairs
    }
    k_minus = {
        p: (0.5 * sqrt_mult[p]) * (plans[p]['K'] - plans[p]['K'].T)
        for p in canon_pairs
    }

    use_shift = (kappa * lam_max_est) > direct_cutoff
    shift_sigma = max(1.0 / kappa, 0.25) if use_shift else None

    yp, tp, conv_p, it_p = _lanczos_subspace(
        k_plus, plans, canon_pairs, kappa, with_t2,
        shift_sigma=shift_sigma, tol=tol, max_iter=max_iter,
    )
    ym, tm, conv_m, it_m = _lanczos_subspace(
        k_minus, plans, canon_pairs, kappa, with_t2,
        shift_sigma=shift_sigma, tol=tol, max_iter=max_iter,
    )

    if not use_shift and not (conv_p and conv_m):
        shift_sigma = max(1.0 / kappa, 0.25)
        log.debug(
            'Direct Lanczos did not converge in %d steps (k*Dmax~%.1f); '
            'switching to shift-and-invert Lanczos (sigma=%.3g)',
            max_iter, kappa * lam_max_est, shift_sigma,
        )
        if not conv_p:
            yp, tp, conv_p, it_p = _lanczos_subspace(
                k_plus, plans, canon_pairs, kappa, with_t2,
                shift_sigma=shift_sigma, tol=tol, max_iter=max_iter,
            )
        if not conv_m:
            ym, tm, conv_m, it_m = _lanczos_subspace(
                k_minus, plans, canon_pairs, kappa, with_t2,
                shift_sigma=shift_sigma, tol=tol, max_iter=max_iter,
            )

    converged = bool(conv_p and conv_m)
    mode_label = f'shift-invert(sigma={shift_sigma:.3g})' if shift_sigma else 'direct'
    log.info(
        'Kappa strong-pair Lanczos (%s, kappa=%g, k*Dmax~%.1f): '
        'iters=(%d, %d) converged=%s',
        mode_label, kappa, kappa * lam_max_est, it_p, it_m, converged,
    )
    if not converged:
        log.warn(
            'Kappa strong-pair Lanczos did not reach tolerance (%s, kappa=%g, '
            'iters=(%d, %d)).',
            mode_label, kappa, it_p, it_m,
        )

    e_corr_os = {}
    e_corr_ss = {}
    t2 = {} if with_t2 else None
    for i, j in canon_pairs:
        fac = 1.0 if i == j else 2.0
        inv_sm = 1.0 / sqrt_mult[(i, j)]
        yij = (yp[i, j] + ym[i, j]) * inv_sm
        kij = plans[i, j]['K']
        if kij.size:
            ed = -float(np.sum(kij * yij)) * fac
            ex = -float(np.sum(kij.T * yij)) * fac
        else:
            ed = 0.0
            ex = 0.0
        e_corr_os[i, j] = ed
        e_corr_ss[i, j] = ed - ex
        if with_t2:
            tij = (tp[i, j] + tm[i, j]) * inv_sm
            t2[i, j] = tij
        swap = swap_map.get((i, j))
        if swap is not None:
            e_corr_os[swap] = ed
            e_corr_ss[swap] = ed - ex
            if with_t2:
                t2[swap] = np.ascontiguousarray(tij.T)

    return e_corr_os, e_corr_ss, t2, converged
