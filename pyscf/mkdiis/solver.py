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
Solvers for the model-kernel correction of the Roothaan step.

In the basis of the Roothaan orbitals of the extrapolated Fock matrix, the correction solves

    (Omega + K~) kappa = -g,    g = [K~ (D_R - D_bar)]_vo,    Omega_ai = e_a - e_i,

and rotates the occupied orbitals into the virtual ones by kappa.  Omega is floored at omega_floor and max|kappa|
is capped at max_rot.  Both solvers return (mo_coeff, max|kappa| before the cap, number of K~ applications).

    solve_woodbury  exact solve with the Woodbury identity (dense-store model)
    solve_cg        Omega-preconditioned conjugate gradients in the AO basis (any store), for large molecules
'''

import numpy


def _channels(mo_energy, mo_coeff, mo_occ):
    '''Per spin channel (e_occ, e_vir, C_occ, C_vir, occ_idx, vir_idx); restricted orbitals give one channel.'''
    if mo_coeff[0].ndim == 1:
        chans = [(mo_energy, mo_coeff, mo_occ)]
    else:
        chans = [(mo_energy[s], mo_coeff[s], mo_occ[s]) for s in range(2)]
    out = []
    for e, c, occ in chans:
        o, v = numpy.where(occ > 0)[0], numpy.where(occ == 0)[0]
        out.append((e[o], e[v], c[:, o], c[:, v], o, v))
    return out


def _rotate(c, o, v, kappa):
    '''exp of the vo generator [[0, -kappa^T], [kappa, 0]] applied to the orbitals, from the thin SVD of kappa.'''
    if kappa.size == 0:
        return numpy.array(c, copy=True)
    u, s, vt = numpy.linalg.svd(kappa, full_matrices=False)
    co, cv = c[:, o], c[:, v]
    cov, cvu = co @ vt.T, cv @ u
    cnew = numpy.array(c, copy=True)
    cnew[:, o] = co + (cov * (numpy.cos(s) - 1.0)) @ vt + (cvu * numpy.sin(s)) @ vt
    cnew[:, v] = cv + (cvu * (numpy.cos(s) - 1.0)) @ u.T - (cov * numpy.sin(s)) @ u.T
    return cnew


def _cap(kappas, max_rot):
    m = max(abs(k).max() if k.size else 0.0 for k in kappas)
    if m > max_rot:
        kappas = [k * (max_rot / m) for k in kappas]
    return kappas, m


def _finish(mo_coeff, chans, kappas, restricted):
    if restricted:
        return _rotate(mo_coeff, chans[0][4], chans[0][5], kappas[0])
    return numpy.array([_rotate(mo_coeff[s], chans[s][4], chans[s][5], kappas[s]) for s in range(2)])


def solve_woodbury(model, mo_energy, mo_coeff, mo_occ, dm_change, omega_floor=1e-3, max_rot=0.3):
    '''Exact solve.  The model is low rank in the vo space, K~ = f B^T W B with f = 4 (restricted) or 2
    (unrestricted orbitals) and B_P,ai = (P|ai), so (Omega + K~)^-1 follows from the Woodbury identity.'''
    restricted = mo_coeff[0].ndim == 1
    f = 4.0 if restricted else 2.0
    chans = _channels(mo_energy, mo_coeff, mo_occ)
    dm_total = dm_change if restricted else dm_change[0] + dm_change[1]
    u = model.W @ model.tvec(dm_total)
    A, D, g, shapes = [], [], [], []
    for eo, ev, co, cv, o, v in chans:
        B = model.vo(co, cv)
        A.append(B.reshape(B.shape[0], -1))
        g.append(numpy.einsum('Pvo,P->vo', B, u).ravel())
        D.append(numpy.maximum(ev[:, None] - eo[None, :], omega_floor).ravel())
        shapes.append((len(v), len(o)))
    A, D, r = numpy.hstack(A), numpy.concatenate(D), -numpy.concatenate(g)
    dinv_r, ad = r / D, A / D
    fw = f * model.W
    M = numpy.eye(A.shape[0]) + (ad @ A.T) @ fw
    x = dinv_r - ad.T @ (fw @ numpy.linalg.solve(M, A @ dinv_r))
    kappas, i0 = [], 0
    for nv, no in shapes:
        kappas.append(x[i0:i0 + nv * no].reshape(nv, no))
        i0 += nv * no
    kappas, kmax = _cap(kappas, max_rot)
    return _finish(mo_coeff, chans, kappas, restricted), kmax, 1


def solve_cg(model, mo_energy, mo_coeff, mo_occ, dm_change, omega_floor=1e-3, max_rot=0.3, rtol=1e-3, maxiter=50):
    '''The same correction, solved by conjugate gradients preconditioned with Omega.  Each product applies K~
    once in the AO basis, (Omega + K~) x = Omega x + [K~[c (C_v x C_o^T + h.c.)]]_vo with c = 2 for restricted
    orbitals, so only model.apply is needed and the (naux, nvir, nocc) tensor B is never formed.'''
    restricted = mo_coeff[0].ndim == 1
    chans = _channels(mo_energy, mo_coeff, mo_occ)
    c = 2.0 if restricted else 1.0
    om = [numpy.maximum(ch[1][:, None] - ch[0][None, :], omega_floor) for ch in chans]
    napply = [0]

    def kvo(V):
        return [ch[3].T @ (V @ ch[2]) for ch in chans]

    def kmat(xs):
        dm = sum((ch[3] @ x) @ ch[2].T for ch, x in zip(chans, xs))
        napply[0] += 1
        return kvo(model.apply(c * (dm + dm.T)))

    def dot(a, b):
        return sum(numpy.vdot(x, y) for x, y in zip(a, b))

    dm_total = dm_change if restricted else dm_change[0] + dm_change[1]
    napply[0] += 1
    b = [-g for g in kvo(model.apply(dm_total))]
    bnorm = numpy.sqrt(dot(b, b))
    x = [bi / o for bi, o in zip(b, om)]
    if bnorm > 0:
        r = [bi - o * xi - ki for bi, o, xi, ki in zip(b, om, x, kmat(x))]
        z = [ri / o for ri, o in zip(r, om)]
        p, rz = [zi.copy() for zi in z], dot(r, z)
        for _ in range(maxiter):
            if numpy.sqrt(dot(r, r)) < rtol * bnorm:
                break
            ap = [o * pi + ki for o, pi, ki in zip(om, p, kmat(p))]
            alpha = rz / dot(p, ap)
            x = [xi + alpha * pi for xi, pi in zip(x, p)]
            r = [ri - alpha * api for ri, api in zip(r, ap)]
            z = [ri / o for ri, o in zip(r, om)]
            rz, rz_old = dot(r, z), rz
            p = [zi + (rz / rz_old) * pi for zi, pi in zip(z, p)]
    kappas, kmax = _cap(x, max_rot)
    return _finish(mo_coeff, chans, kappas, restricted), kmax, napply[0]
