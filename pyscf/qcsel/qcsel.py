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

'''Selected CI driver with an exact Epstein-Nesbet PT2 summation.

The determinant space is grown from the Hartree-Fock reference by selecting the
external determinants with the largest weight. Four weights are available:
``pt2`` (Epstein-Nesbet, the default), ``res`` (the residual ``|sigma_i|``),
``gain`` (the exact variational lowering from the bordered eigenvalue problem)
and ``dress`` (PT2 with an intra-channel self-energy). With ``weight='closure'``
every external determinant of the current space is added, i.e. the growth is
threshold-free and the fixed point is the symmetry sector of the reference.

The kernel returns the variational energy and the PT2 correction; it does not
build the dense CI vector, which defeats the purpose of a selected CI. Call
:func:`to_fcivec` explicitly when a dense vector is needed.

Simple usage::

    >>> from pyscf import gto, scf, ao2mo
    >>> from pyscf.qcsel import kernel
    >>> mol = gto.M(atom='O 0 0 0; H 0.757 0.587 0; H -0.757 0.587 0',
    ...             basis='sto-3g')
    >>> mf = scf.RHF(mol).run()
    >>> h1e = mf.mo_coeff.T.dot(mf.get_hcore()).dot(mf.mo_coeff)
    >>> eri = ao2mo.restore(1, ao2mo.kernel(mol, mf.mo_coeff), mf.mo_coeff.shape[1])
    >>> e, pt2, info = kernel(h1e, eri, mf.mo_coeff.shape[1], mol.nelectron)
'''

import ctypes
import sys

import numpy

from pyscf import lib
from pyscf.lib import logger

libqcsel = lib.load_library('libqcsel')

c_dblp = ctypes.POINTER(ctypes.c_double)
c_u64p = ctypes.POINTER(ctypes.c_uint64)
c_longp = ctypes.POINTER(ctypes.c_long)

libqcsel.eng_new.argtypes = [c_dblp, c_dblp, ctypes.c_int]
libqcsel.eng_new.restype = ctypes.c_void_p
libqcsel.eng_free.argtypes = [ctypes.c_void_p]
libqcsel.eng_add_v.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
libqcsel.eng_add_sources.argtypes = [ctypes.c_void_p]
libqcsel.eng_build_h.argtypes = [ctypes.c_void_p, ctypes.c_long, c_dblp]
libqcsel.eng_sigma.argtypes = [ctypes.c_void_p, c_dblp, ctypes.c_long]
libqcsel.eng_T.argtypes = [ctypes.c_void_p]
libqcsel.eng_T.restype = ctypes.c_long
libqcsel.eng_nV.argtypes = [ctypes.c_void_p]
libqcsel.eng_nV.restype = ctypes.c_long
libqcsel.eng_sigma_ptr.argtypes = [ctypes.c_void_p]
libqcsel.eng_sigma_ptr.restype = c_dblp
libqcsel.eng_diag_ptr.argtypes = [ctypes.c_void_p]
libqcsel.eng_diag_ptr.restype = c_dblp
libqcsel.eng_vidx_ptr.argtypes = [ctypes.c_void_p]
libqcsel.eng_vidx_ptr.restype = c_longp
libqcsel.eng_tab_ptr.argtypes = [ctypes.c_void_p]
libqcsel.eng_tab_ptr.restype = c_u64p
# The last argument of c_conn_dump is a C ``long``; declaring it as c_int
# corrupts the stack on x86_64.
libqcsel.c_conn_dump.argtypes = [c_u64p, c_dblp, ctypes.c_int, c_dblp, c_dblp,
                                 ctypes.c_int, c_u64p, c_dblp, ctypes.c_long]
libqcsel.c_conn_dump.restype = ctypes.c_long
libqcsel.c_diag_batch.argtypes = [c_u64p, ctypes.c_long, c_dblp, c_dblp,
                                  ctypes.c_int, c_dblp]
libqcsel.c_rdm_spin.argtypes = [c_u64p, c_dblp, ctypes.c_int, ctypes.c_int, c_dblp]

# Threshold below which dense diagonalization (and therefore the exact-gain
# weight) is used.
EIGH_MAX = 2000


def spin_extend(h1e, eri):
    '''Spatial (chemist) integrals to spin-orbital integrals.

    Even indices are alpha spin orbitals, odd indices beta. The two-electron
    integrals follow the physical notation <pq|rs> = (pr|qs).
    '''
    h1e = numpy.asarray(h1e)
    eri = numpy.asarray(eri)
    norb = h1e.shape[0]
    if norb > 32:
        raise NotImplementedError(
            'norb > 32: the C kernel stores determinant strings in uint64')
    m = 2 * norb
    hs = numpy.zeros((m, m))
    hs[:norb, :norb] = hs[norb:, norb:] = h1e
    es = numpy.zeros((m, m, m, m))
    es[:norb, :norb, :norb, :norb] = es[:norb, :norb, norb:, norb:] = eri
    es[norb:, norb:, :norb, :norb] = es[norb:, norb:, norb:, norb:] = eri
    # spin-major to spatial-major order
    hs = hs.reshape(2, norb, 2, norb).transpose(1, 0, 3, 2).reshape(m, m)
    es = es.reshape(2, norb, 2, norb, 2, norb, 2, norb)
    es = es.transpose(1, 0, 3, 2, 5, 4, 7, 6).reshape(m, m, m, m)
    # Mulliken to Dirac order in the two-electron integrals
    es = es.transpose(0, 2, 1, 3)
    return numpy.ascontiguousarray(hs), numpy.ascontiguousarray(es)


def _perm_sign(mask, norb):
    '''Sign that maps the interleaved mask to the string (alpha, beta) order.'''
    inv = 0
    for i in range(norb):
        if (int(mask) >> (2 * i)) & 1:
            inv += sum(1 for j in range(i) if (int(mask) >> (2 * j + 1)) & 1)
    return -1.0 if inv % 2 else 1.0


def _diagonal(hs, es, m, det, cache):
    if det not in cache:
        occ = [p for p in range(m) if (det >> p) & 1]
        e = sum(hs[p, p] for p in occ)
        e += 0.5 * sum(es[p, q, p, q] - es[p, q, q, p]
                       for p in occ for q in occ)
        cache[det] = e
    return cache[det]


def _hf_mask(hs, es, nelec):
    '''Closed-shell determinant of lowest diagonal energy.'''
    n2 = nelec // 2
    m = hs.shape[0]
    norb = m // 2
    cache = {}
    best, best_e = None, None
    import itertools
    for occ in itertools.combinations(range(norb), n2):
        mask = 0
        for i in occ:
            mask |= (1 << (2 * i)) | (1 << (2 * i + 1))
        e = _diagonal(hs, es, m, mask, cache)
        if best_e is None or e < best_e:
            best, best_e = mask, e
    return best



def _davidson_sigma(eng, n, diag, c0=None, tol=1e-7, maxiter=100,
                    maxspace=20, sigma=None):
    """Matrix-free Davidson on the engine's sigma (no dense H).

    The Rayleigh-Ritz step solves the generalized problem A c = lambda S c so
    that a slightly non-orthogonal basis cannot produce spurious eigenvalues.
    """
    if sigma is None:
        sigma = numpy.ctypeslib.as_array(libqcsel.eng_sigma_ptr(eng),
                                         shape=(eng_T_of(eng),))
    # V is NOT the first n flat slots: gather through vidx
    vidx = numpy.ctypeslib.as_array(libqcsel.eng_vidx_ptr(eng), shape=(n,))

    def mv(v):
        libqcsel.eng_sigma(eng, v.ctypes.data_as(c_dblp), n)
        return sigma[vidx].copy()

    if c0 is None or c0.size != n:
        c0 = numpy.random.default_rng(0).standard_normal(n)
    v = numpy.asarray(c0, dtype=float)
    v = v / numpy.linalg.norm(v)
    V = [v]
    HV = [mv(v)]
    ev, x = float(v @ HV[0]), v
    for _ in range(maxiter):
        m = len(V)
        A = numpy.empty((m, m))
        Sm = numpy.empty((m, m))
        for i in range(m):
            for j in range(i, m):
                Sm[i, j] = Sm[j, i] = float(V[i] @ V[j])
                A[i, j] = A[j, i] = float(V[i] @ HV[j])
        from scipy.linalg import eigh as _eigh_g
        w, U = _eigh_g(A, Sm)
        ev = float(w[0])
        coef = U[:, 0]
        x = sum(coef[i] * V[i] for i in range(m))
        nx = numpy.sqrt(float(x @ x))
        x = x / nx
        r = sum(coef[i] * HV[i] for i in range(m)) / nx - ev * x
        if numpy.linalg.norm(r) < tol:
            break
        den = ev - diag
        den[numpy.abs(den) < 1e-6] = -1e-6
        t = r / den
        for _pass in range(2):            # full re-orthogonalization
            for vv in V:
                t -= (vv @ t) * vv
        nt = numpy.linalg.norm(t)
        if nt < 1e-12:
            break
        V.append(t / nt)
        HV.append(mv(V[-1]))
        if len(V) > maxspace:
            V = [x]
            HV = [mv(x)]
    return ev, x


def eng_T_of(eng):
    return int(libqcsel.eng_T(eng))


def _conn_capacity(m):
    '''Upper bound on the connections emitted by one determinant.

    One diagonal, at most ``no * nv`` singles and at most
    ``C(no, 2) * C(nv, 2)`` doubles (``no = nv = m // 2``).
    '''
    no = m // 2
    nv = m - no
    return 1 + no * nv + (no * (no - 1) // 2) * (nv * (nv - 1) // 2)


def _conn_dump(hs, es, mask, cap, out_masks, out_vals):
    '''Connections of a single determinant; raises if the buffer is too small.'''
    m = hs.shape[0]
    cnt = libqcsel.c_conn_dump(
        numpy.array([int(mask)], dtype=numpy.uint64).ctypes.data_as(c_u64p),
        numpy.ones(1).ctypes.data_as(c_dblp), 1,
        hs.ctypes.data_as(c_dblp), es.ctypes.data_as(c_dblp), m,
        out_masks.ctypes.data_as(c_u64p), out_vals.ctypes.data_as(c_dblp), cap)
    if cnt < 0:
        raise RuntimeError('c_conn_dump buffer too small (cap=%d)' % cap)
    return cnt


def _add_gain_(eng, hs, es, n, T, U, ev, E, so, out_idx, tab, vidx, n_add):
    '''Grow by the exact variational gain of the bordered problem (in place).'''
    m = hs.shape[0]
    K = min(3 * n_add, out_idx.size)
    cand = out_idx[numpy.argsort(-numpy.abs(so))[:K]]
    pos = {int(tab[j]): i for i, j in enumerate(vidx)}
    cap = _conn_capacity(m)
    dm = numpy.empty(cap, dtype=numpy.uint64)
    dv = numpy.empty(cap)
    Hc = numpy.zeros((n, K))
    for kk, ti in enumerate(cand):
        cnt = _conn_dump(hs, es, int(tab[ti]), cap, dm, dv)
        for mm, aa in zip(dm[:cnt], dv[:cnt]):
            j = pos.get(int(mm))
            if j is not None:
                Hc[j, kk] += float(aa)
    dd = numpy.array([_diagonal(hs, es, m, int(tab[ti]), {}) for ti in cand])
    B = U.T @ Hc
    gap = max(1e-8, float(ev[1] - ev[0])) if ev.size > 1 else 1.0
    rad = numpy.abs(dd - ev[0]) + numpy.sum(B * B, axis=0) / gap + 1.0
    lo = ev[0] - rad
    hi = numpy.full(K, ev[0] - 1e-10)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        F = dd - mid - numpy.sum(B * B / (ev[:, None] - mid), axis=0)
        up = F > 0
        lo = numpy.where(up, mid, lo)
        hi = numpy.where(up, hi, mid)
    score = 0.5 * (lo + hi) - E
    order = numpy.argsort(score)[:n_add]
    for kk in order:
        libqcsel.eng_add_v(eng, ctypes.c_uint64(int(tab[int(cand[kk])])))


def _add_dress_(eng, hs, es, nelec, E, sigma, diag, so, out_idx, tab, isv, n_add):
    '''Grow by the PT2 weight with an intra-channel self-energy (in place).'''
    m = hs.shape[0]
    hf = _hf_mask(hs, es, nelec)
    K = min(3 * n_add, out_idx.size)
    cand = out_idx[numpy.argsort(-numpy.abs(so))[:K]]
    tid = {int(tab[j]): j for j in range(len(tab))}
    cap = _conn_capacity(m)
    dm = numpy.empty(cap, dtype=numpy.uint64)
    dv = numpy.empty(cap)

    def d_of(mk):
        return bin(int(mk) ^ hf).count('1') // 2  # noqa: FURB161

    score = numpy.empty(K)
    for kk, ti in enumerate(cand):
        mk = int(tab[ti])
        cnt = _conn_dump(hs, es, mk, cap, dm, dv)
        ssum = 0.0
        dk = d_of(mk)
        for mm, aa in zip(dm[:cnt], dv[:cnt]):
            mi = int(mm)
            if d_of(mi) != dk:
                continue
            j = tid.get(mi)
            if j is None or isv[j]:
                continue
            if abs(E - diag[j]) < 1e-9:
                continue
            ssum += float(aa) * float(aa) / (E - diag[j])
        score[kk] = sigma[ti] ** 2 / max(abs(E - diag[ti] - ssum), 1e-9)
    order = numpy.argsort(-score)[:n_add]
    for kk in order:
        libqcsel.eng_add_v(eng, ctypes.c_uint64(int(tab[int(cand[kk])])))


def kernel(h1e, eri, norb, nelec, ecore=0.0, n_add=500, max_iter=80, weight='pt2',
           pt2_tol=1e-6, etol=1e-8, verbose=None):
    '''Selected CI on the given integrals.

    Returns ``(energy, pt2, info)``.  ``pt2`` is the Epstein-Nesbet correction
    of the last iteration (electronic, excluding ``ecore``); ``info`` holds
    ``V``, ``iterations``, ``converged``, ``masks`` and ``coeffs`` (the last
    eigenvector on the selected space, in the interleaved order of ``masks``).

    Convergence: the growth stops when ``pt2 < pt2_tol``, or when the
    variational energy stalls (``|E - E_prev| < etol`` for two consecutive
    iterations), or after ``max_iter`` iterations.
    '''
    nelec = int(nelec)
    if nelec % 2:
        raise NotImplementedError(
            'odd electron numbers are not supported by the closed-shell '
            'reference of this driver')
    hs, es = spin_extend(h1e, eri)
    m = hs.shape[0]

    class _Printer:
        stdout = sys.stdout
        verbose = 0

    log = logger.new_logger(_Printer, verbose)
    hs_p = hs.ctypes.data_as(c_dblp)
    es_p = es.ctypes.data_as(c_dblp)
    eng = libqcsel.eng_new(hs_p, es_p, m)
    hist = []
    converged = False
    prev = None
    prev_E = None
    stall = 0
    pt2 = 0.0
    try:
        libqcsel.eng_add_v(eng, ctypes.c_uint64(_hf_mask(hs, es, nelec)))
        for it in range(max_iter):
            n = int(libqcsel.eng_nV(eng))
            libqcsel.eng_add_sources(eng)
            T = int(libqcsel.eng_T(eng))
            if n <= EIGH_MAX:
                H = numpy.zeros((n, n))
                libqcsel.eng_build_h(eng, n, H.ctypes.data_as(c_dblp))
                H = 0.5 * (H + H.T)
                ev, U = numpy.linalg.eigh(H)
            else:
                diag_v = numpy.array(
                    numpy.ctypeslib.as_array(libqcsel.eng_diag_ptr(eng),
                                             shape=(T,))[:n])
                c0 = None
                if prev is not None and prev.size <= n:
                    c0 = numpy.concatenate([prev,
                                            numpy.zeros(n - prev.size)])
                ev, c_dav = _davidson_sigma(eng, n, diag_v, c0=c0,
                                            tol=1e-5, maxiter=12)
                U = None
            if n <= EIGH_MAX:
                E = float(ev[0])
                c = U[:, 0].copy()
            else:
                E = float(ev)
                c = c_dav
            prev = c
            libqcsel.eng_sigma(eng, c.ctypes.data_as(c_dblp), n)
            sigma = numpy.ctypeslib.as_array(libqcsel.eng_sigma_ptr(eng), shape=(T,))
            diag = numpy.ctypeslib.as_array(libqcsel.eng_diag_ptr(eng), shape=(T,))
            vidx = numpy.ctypeslib.as_array(libqcsel.eng_vidx_ptr(eng), shape=(n,))
            tab = numpy.ctypeslib.as_array(libqcsel.eng_tab_ptr(eng), shape=(T,))
            isv = numpy.zeros(T, dtype=bool)
            isv[vidx] = True
            out = ~isv
            so = sigma[out]
            den = E - diag[out]
            pt2 = float(numpy.sum(so * so / den))
            out_idx = numpy.where(out)[0]
            hist.append({'it': it, 'V': n, 'E': E, 'Ept': E + pt2})
            log.info('iter %2d  |V|=%5d  E=%.10f  PT2=%.3e', it, n,
                     E + ecore, pt2)
            if abs(pt2) < pt2_tol:
                converged = True
                break
            if prev_E is not None and abs(E - prev_E) < etol:
                stall += 1
                if stall >= 2:
                    converged = True
                    break
            else:
                stall = 0
            prev_E = E
            if out_idx.size == 0:
                converged = True
                break
            if weight == 'closure':
                for k in out_idx:
                    libqcsel.eng_add_v(eng, ctypes.c_uint64(int(tab[k])))
            elif weight == 'gain' and U is not None:
                _add_gain_(eng, hs, es, n, T, U, ev, E, so, out_idx, tab, vidx,
                           n_add)
            elif weight == 'gain':
                # no eigenvector matrix for large spaces: use the PT2 weight
                w = so * so / numpy.maximum(numpy.abs(den), 1e-12)
                order = numpy.argsort(-w)[:n_add]
                for k in order:
                    libqcsel.eng_add_v(eng,
                                       ctypes.c_uint64(int(tab[out_idx[k]])))
            elif weight == 'dress':
                _add_dress_(eng, hs, es, nelec, E, sigma, diag, so, out_idx, tab, isv,
                            n_add)
            elif weight == 'res':
                order = numpy.argsort(-numpy.abs(so))[:n_add]
                for k in order:
                    libqcsel.eng_add_v(eng, ctypes.c_uint64(int(tab[out_idx[k]])))
            elif weight == 'pt2':
                w = so * so / numpy.maximum(numpy.abs(den), 1e-12)
                order = numpy.argsort(-w)[:n_add]
                for k in order:
                    libqcsel.eng_add_v(eng, ctypes.c_uint64(int(tab[out_idx[k]])))
            else:
                raise ValueError('unknown weight %r' % (weight,))
        if n > EIGH_MAX and converged:
            T = int(libqcsel.eng_T(eng))
            diag_v = numpy.array(
                numpy.ctypeslib.as_array(libqcsel.eng_diag_ptr(eng),
                                         shape=(T,))[:n])
            c0 = None
            if prev is not None and prev.size <= n:
                c0 = numpy.concatenate([prev, numpy.zeros(n - prev.size)])
            ev, prev = _davidson_sigma(eng, n, diag_v, c0=c0, tol=1e-9,
                                       maxiter=200)
            libqcsel.eng_sigma(eng, prev.ctypes.data_as(c_dblp), n)
            sigma = numpy.ctypeslib.as_array(libqcsel.eng_sigma_ptr(eng),
                                             shape=(T,))
            vidx = numpy.ctypeslib.as_array(libqcsel.eng_vidx_ptr(eng),
                                            shape=(n,))
            isv = numpy.zeros(T, dtype=bool)
            isv[vidx] = True
            so = sigma[~isv]
            den = float(ev) - numpy.ctypeslib.as_array(
                libqcsel.eng_diag_ptr(eng), shape=(T,))[~isv]
            pt2 = float(numpy.sum(so * so / den))
            hist[-1]['E'] = float(ev)
        n = int(libqcsel.eng_nV(eng))
        T = int(libqcsel.eng_T(eng))
        tab = numpy.ctypeslib.as_array(libqcsel.eng_tab_ptr(eng), shape=(T,)).copy()
        vidx = numpy.ctypeslib.as_array(libqcsel.eng_vidx_ptr(eng), shape=(n,)).copy()
        masks = tab[vidx]
    finally:
        libqcsel.eng_free(eng)

    energy = hist[-1]['E'] + ecore
    info = {'V': n, 'E': energy, 'pt2': pt2, 'iterations': len(hist),
            'converged': converged, 'masks': masks, 'coeffs': prev}
    return energy, pt2, info


class SelectedCI:
    '''Selected CI on a fixed set of integrals (thin wrapper around kernel).'''

    def __init__(self, h1e, eri, nelec, ecore=0.0):
        self.stdout = sys.stdout
        self.verbose = 0
        self.h1e = numpy.asarray(h1e)
        self.eri = numpy.asarray(eri)
        self.nelec = int(nelec)
        self.ecore = float(ecore)

    def kernel(self, n_add=50, max_iter=80, weight='pt2', pt2_tol=1e-6,
               etol=1e-8, verbose=None):
        return kernel(self.h1e, self.eri, self.h1e.shape[0], self.nelec,
                      ecore=self.ecore, n_add=n_add, max_iter=max_iter,
                      weight=weight, pt2_tol=pt2_tol, etol=etol, verbose=verbose)


def to_fcivec(masks, coeffs, norb, nelec):
    '''Dense CI vector (alpha, beta string order) from a selected-space vector.

    ``masks`` uses the interleaved spin-orbital order of the C kernel and
    ``coeffs`` is the corresponding eigenvector.  The return value has the
    shape and the sign convention of :func:`pyscf.fci.direct_spin1` so that it
    can be passed to :func:`make_rdm1` or to the pyscf FCI helpers.
    '''
    from pyscf.fci import cistring
    na = nelec // 2
    nb = nelec - na
    ci = numpy.zeros((cistring.num_strings(norb, na),
                      cistring.num_strings(norb, nb)))
    for mask, coef in zip(masks, coeffs):
        mask = int(mask)
        a = b = 0
        for i in range(norb):
            if (mask >> (2 * i)) & 1:
                a |= 1 << i
            if (mask >> (2 * i + 1)) & 1:
                b |= 1 << i
        ci[cistring.str2addr(norb, na, a), cistring.str2addr(norb, nb, b)] = \
            coef * _perm_sign(mask, norb)
    return ci


def make_rdm1(civec, norb, nelec):
    '''Spin-summed one-particle density matrix (trace = nelec).'''
    from pyscf.fci import cistring
    na = nelec // 2
    nb = nelec - na
    ci = numpy.asarray(civec)
    nz = numpy.argwhere(numpy.abs(ci) > 1e-14)
    masks = numpy.empty(len(nz), dtype=numpy.uint64)
    coeffs = numpy.empty(len(nz))
    for k, (ai, bi) in enumerate(nz):
        a = cistring.addr2str(norb, na, int(ai))
        b = cistring.addr2str(norb, nb, int(bi))
        mask = 0
        for i in range(norb):
            if (a >> i) & 1:
                mask |= 1 << (2 * i)
            if (b >> i) & 1:
                mask |= 1 << (2 * i + 1)
        masks[k] = mask
        coeffs[k] = ci[ai, bi] * _perm_sign(mask, norb)
    m = 2 * norb
    gamma = numpy.zeros((m, m))
    libqcsel.c_rdm_spin(masks.ctypes.data_as(c_u64p), coeffs.ctypes.data_as(c_dblp),
                        len(nz), m, gamma.ctypes.data_as(c_dblp))
    return gamma[0::2, 0::2] + gamma[1::2, 1::2]
