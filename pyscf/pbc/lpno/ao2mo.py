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

"""Build periodic DF ERIs in the occupied-virtual block."""

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.df.df import _load3c
from pyscf.pbc.lno.tools import K2SDF


class _OpenOnceK2SDF(K2SDF):
    def get_naoaux(self):
        if self._naux is None:
            with_df = self.with_df
            kpts = self.kpts
            nqpts = len(self.qpts)
            naux = np.zeros(nqpts, dtype=int)
            with _load3c(with_df._cderi, with_df._dataname) as getitem:
                for q in range(nqpts):
                    ki, kj = self.kikj_by_q[q][0]
                    j3c = getitem(kpts[ki], kpts[kj])
                    naux[q] = j3c.shape[0]
            self._naux = naux
        return self._naux


def has_frozen_virtuals(mylpno):
    """Whether the active virtual space is smaller than that of the KSCF object."""
    nvir = sum(np.count_nonzero(np.asarray(occ) <= 1e-10) for occ in mylpno._kscf.mo_occ)
    return np.count_nonzero(mylpno.get_split_mask()[2]) != nvir


def needs_supercell_virtuals(mylpno):
    """Whether the active virtual space or its Fock matrix cannot be taken from the KSCF object."""
    return has_frozen_virtuals(mylpno) or mylpno.has_overridden_orbitals()


def resolve_ao2mo_mode(mylpno):
    """Resolve ``pbc_ao2mo_mode`` into an effective ERI execution mode.

    When ``pbc_osv_mode='pao'`` and k-space PAOs apply
    (``not needs_supercell_virtuals(mylpno)``):
      - ``'auto'`` -> ``'pao_auto'`` (memory-budgeted single-pass B_k cache)
      - ``'incore'`` -> ``'pao_incore'`` (force cached B_k in memory)
      - ``'direct'`` -> ``'pao_direct'`` (force two-pass q-streaming, no cache)
      - ``'outcore'`` -> ``'outcore'`` (HDF5 disk-backed supercell ovL)

    Otherwise (``pbc_osv_mode='canonical'``, its legacy alias ``'refcell'``, or supercell virtuals required):
      - ``'auto'`` / ``'incore'`` -> ``'incore'`` (with automatic outcore fallback)
      - ``'outcore'`` -> ``'outcore'`` (HDF5 disk-backed supercell ovL)
      - ``'direct'`` -> raises NotImplementedError
    """
    mode = getattr(mylpno, 'pbc_ao2mo_mode', 'auto')
    osv_mode = getattr(mylpno, 'pbc_osv_mode', 'canonical')
    kspace_pao = osv_mode == 'pao' and not needs_supercell_virtuals(mylpno)

    if mode == 'auto':
        return 'pao_auto' if kspace_pao else 'incore'
    if mode == 'incore':
        return 'pao_incore' if kspace_pao else 'incore'
    if mode == 'direct':
        if osv_mode != 'pao':
            raise NotImplementedError(
                "pbc_ao2mo_mode='direct' requires pbc_osv_mode='pao'"
            )
        if needs_supercell_virtuals(mylpno):
            raise NotImplementedError(
                "pbc_ao2mo_mode='direct' does not support frozen virtual orbitals "
                "or overridden mo_coeff and mo_energy"
            )
        return 'pao_direct'
    if mode == 'outcore':
        return 'outcore'
    raise ValueError(
        f"unknown pbc_ao2mo_mode {mode!r}; choose 'auto', 'direct', 'incore', or 'outcore'"
    )


def get_eris(mylpno, vir_coeff=None):
    """Build the periodic DF ERI helper used by the k-point local MP2 methods."""
    log = logger.new_logger(mylpno)

    with_df = getattr(mylpno, 'with_df', None)
    assert with_df is not None
    assert hasattr(with_df, 'kpts'), 'get_eris in pyscf.pbc.lpno.ao2mo requires a PBC DF object'

    lo_coeff = mylpno.lo_coeff
    pbc_ao2mo_mode = resolve_ao2mo_mode(mylpno)
    nlo_per_cell = mylpno.nlo_per_cell
    kscf = mylpno._kscf
    kmesh = mylpno.kmesh
    log.debug('Building PBC DF from K2SDF (mode=%s)', pbc_ao2mo_mode)

    if pbc_ao2mo_mode in ('pao_auto', 'pao_incore', 'pao_direct'):
        cache_bk = {
            'pao_auto': 'auto',
            'pao_incore': True,
            'pao_direct': False,
        }[pbc_ao2mo_mode]
        return _DFDIRECTERIS_PAO_PBC(
            with_df,
            lo_coeff,
            mylpno.max_memory,
            nlo_per_cell=nlo_per_cell,
            kscf=kscf,
            kmesh=kmesh,
            cache_bk=cache_bk,
            verbose=log.verbose,
            stdout=log.stdout,
        )

    if vir_coeff is None:
        vir_coeff = mylpno.split_mo_coeff()[2]

    eris = _DFINCOREERIS_PBC(
        with_df,
        lo_coeff,
        vir_coeff,
        mylpno.max_memory,
        mode=pbc_ao2mo_mode,
        nlo_per_cell=nlo_per_cell,
        kscf=kscf,
        kmesh=kmesh,
        verbose=log.verbose,
        stdout=log.stdout,
    )
    eris.build()
    return eris


class _DFDIRECTERIS_PAO_PBC(_OpenOnceK2SDF):
    """PAO-native q-block periodic DF helper with budgeted or forced B_k caching."""

    def __init__(
        self,
        with_df,
        occ_coeff,
        max_memory,
        nlo_per_cell,
        kscf,
        kmesh=None,
        cache_bk='auto',
        verbose=None,
        stdout=None,
    ):
        K2SDF.__init__(self, with_df, kmesh=kmesh)
        if cache_bk not in ('auto', True, False):
            raise ValueError(
                f"unknown cache_bk {cache_bk!r}; choose 'auto', True, or False"
            )
        self.occ_coeff = occ_coeff
        self.max_memory = max_memory
        self.verbose = verbose
        self.stdout = stdout
        self._cache_bk = cache_bk
        self._mode = {True: 'incore', False: 'direct', 'auto': 'auto'}[cache_bk]
        self._nlo_per_cell = int(nlo_per_cell)
        self._kscf = kscf
        self.ovLR = None
        self.ovLI = None
        self._k_occ_ref = self.s2k_mo_coeff(occ_coeff[:, :self._nlo_per_cell])
        self._pao_k_cache = None
        self._pao_k_cache_pk = None

    @property
    def nocc(self):
        return self.occ_coeff.shape[1]

    def close(self):
        self._k_occ_ref = None
        self._pao_k_cache = None
        self._pao_k_cache_pk = None

    def get_occ_blk(self, i0, i1):
        raise RuntimeError(
            f"These integrals were built for PAO-native mode (pbc_ao2mo_mode={self._mode!r}) "
            "and store no occupied-virtual tensor, so they cannot be used with "
            "pbc_osv_mode='canonical'. Build them with pbc_osv_mode='canonical' or "
            "pbc_ao2mo_mode='outcore'."
        )

    def stream_pao_k(self, pao):
        """Yield ``(qi, q, q_phase, B_k)`` for each IBZ momentum transfer ``q``.

        ``B_k`` has shape ``(nkpts, nlo_per_cell, npao_cell, nauxq)`` and is
        cached in memory across passes when its total footprint fits within
        ``max_memory``, falling back to O(N_k)-memory streaming otherwise.
        """
        if not getattr(pao, '_use_toeplitz', False) or pao.p_k_norm is None:
            raise RuntimeError(
                'stream_pao_k requires a k-space block-Toeplitz PeriodicPAO'
            )
        p_k_norm = pao.p_k_norm
        if self._pao_k_cache is not None and self._pao_k_cache_pk is p_k_norm:
            yield from self._pao_k_cache
            return

        if self._k_occ_ref is None:
            self._k_occ_ref = self.s2k_mo_coeff(
                self.occ_coeff[:, :self._nlo_per_cell]
            )
        npc = self._nlo_per_cell
        nkpts = len(self.kpts)
        nao = self.cell.nao_nr()
        npao_cell = pao.npao_cell
        k_occ_ref_h = [
            np.ascontiguousarray(self._k_occ_ref[k].conj().T)
            for k in range(nkpts)
        ]
        naux_by_q = self.naux_by_q
        phase_0_conj = self.phase[:, 0].conj()

        total_naux = int(sum(int(naux_by_q[q]) for q in self.ibz2bz))
        cache_mb = nkpts * npc * npao_cell * total_naux * 16 / 1024**2
        mem_avail = max(self.max_memory - lib.current_memory()[0], 0.0)
        budget_mb = min(0.4 * self.max_memory, 0.5 * mem_avail)
        log = logger.new_logger(self)
        if self._cache_bk is True:
            should_cache = True
            log.info(
                'PAO B_k cache: %.1f MB (forced incore); caching single DF pass',
                cache_mb,
            )
        elif self._cache_bk is False:
            should_cache = False
            log.info(
                'PAO B_k cache: disabled (direct mode); using two-pass O(N_k) streaming',
            )
        else:
            should_cache = cache_mb <= budget_mb
            if should_cache:
                log.info(
                    'PAO B_k cache: %.1f MB <= %.1f MB budget; caching single DF pass',
                    cache_mb, budget_mb,
                )
            else:
                log.info(
                    'PAO B_k cache: %.1f MB > %.1f MB budget; using two-pass O(N_k) streaming',
                    cache_mb, budget_mb,
                )
        cache_entries = [] if should_cache else None

        with_df = self.with_df
        kpts = self.kpts
        with _load3c(with_df._cderi, with_df._dataname) as getitem:
            for qi, q in enumerate(self.ibz2bz):
                nauxq = int(naux_by_q[q])
                w = float(self.qpts_ibz_weights[qi])
                q_phase = nkpts * self.phase[:, q] * phase_0_conj
                if npao_cell == 0 or nauxq == 0:
                    entry = (
                        qi,
                        int(q),
                        q_phase,
                        np.zeros((nkpts, npc, npao_cell, nauxq), dtype=np.complex128),
                    )
                    if cache_entries is not None:
                        cache_entries.append(entry)
                    yield entry
                    continue
                b_k = np.empty((nkpts, npc, npao_cell, nauxq), dtype=np.complex128)
                for ki, kj in self.kikj_by_q[q]:
                    lpq_ao = np.asarray(getitem(kpts[ki], kpts[kj])[:nauxq], order='C')
                    if lpq_ao[0].size != nao**2:
                        lpq_ao = lib.unpack_tril(lpq_ao).astype(np.complex128)
                    tmp = np.matmul(k_occ_ref_h[ki], lpq_ao.reshape(nauxq, nao, nao))
                    lpq = lib.dot(
                        tmp.reshape(nauxq * npc, nao), p_k_norm[kj]
                    ).reshape(nauxq, npc, npao_cell)
                    b_k[ki] = (w * lpq).transpose(1, 2, 0)
                entry = (qi, int(q), q_phase, b_k)
                if cache_entries is not None:
                    cache_entries.append(entry)
                yield entry

        if cache_entries is not None:
            self._pao_k_cache = cache_entries
            self._pao_k_cache_pk = p_k_norm

    def stream_pao_q(self, pao):
        """Yield ``(qi, q, q_phase, B_q)`` one IBZ momentum transfer ``q`` at a time.

        ``B_q`` has shape ``(nkpts, nlo_per_cell, npao_cell, nauxq)`` and
        O(N_k) memory. For occupied orbital ``j_T`` and PAO ``(R_2, lam)``,
        the 3-center element is ``q_phase[R_2] * B_q[cell_sub[R_2, T], j_ref, lam, :]``.
        """
        if not getattr(pao, '_use_toeplitz', False) or pao.p_k_norm is None:
            raise RuntimeError(
                'stream_pao_q requires a k-space block-Toeplitz PeriodicPAO'
            )
        nkpts = len(self.kpts)
        npc = self._nlo_per_cell
        npao_cell = pao.npao_cell
        phase_conj = np.ascontiguousarray(self.phase.conj())
        for qi, q, q_phase, b_k in self.stream_pao_k(pao):
            nauxq = b_k.shape[3]
            if npao_cell == 0 or nauxq == 0:
                yield qi, q, q_phase, np.zeros(
                    (nkpts, npc, npao_cell, nauxq), dtype=np.complex128
                )
                continue
            b_q = lib.dot(
                phase_conj, b_k.reshape(nkpts, -1)
            ).reshape(nkpts, npc, npao_cell, nauxq)
            yield qi, q, q_phase, b_q


class _DFINCOREERIS_PBC(_OpenOnceK2SDF):
    def __init__(
        self,
        with_df,
        occ_coeff,
        vir_coeff,
        max_memory,
        mode='incore',
        nlo_per_cell=None,
        kscf=None,
        kmesh=None,
        verbose=None,
        stdout=None,
    ):
        K2SDF.__init__(self, with_df, kmesh=kmesh)
        self.occ_coeff = occ_coeff
        self.vir_coeff = vir_coeff
        self.max_memory = max_memory
        self.verbose = verbose
        self.stdout = stdout
        self.ovLR = None
        self.ovLI = None
        self._mode = mode
        self._nlo_per_cell = nlo_per_cell
        self._kscf = kscf
        self._ovL_k_R = None
        self._ovL_k_I = None
        self._U_k = None
        self._phase_factor = None

    @property
    def nocc(self):
        return self.occ_coeff.shape[1]

    @property
    def nvir(self):
        return self.vir_coeff.shape[1]

    def build(self):
        """Build the periodic DF ERI tensors using the selected mode.

        Supported modes:
            ``'incore'`` (default): build full supercell ``ovLR``/``ovLI`` in
                memory, with an automatic fall-back to ``'outcore'`` when
                memory is insufficient.
            ``'outcore'``: build supercell ``ovLR``/``ovLI`` on disk via an
                HDF5 scratch file.
        """
        log = logger.new_logger(self)
        cput1 = (logger.process_clock(), logger.perf_counter())
        if self._mode == 'outcore':
            if self._nlo_per_cell is not None and self._kscf is not None:
                return self._build_outcore(log, cput1)
        elif self._mode == 'incore':
            if self._nlo_per_cell is not None and self._kscf is not None:
                mem_df = 2 * self.nocc * self.nvir * self.Naux_ibz * 8 / 1024**2
                mem_avail = self.max_memory - lib.current_memory()[0]
                if mem_df > mem_avail:
                    log.info(
                        'Insufficient memory for incore (%.0f MB > %.0f MB avail), '
                        'switching to outcore',
                        mem_df,
                        mem_avail,
                    )
                    return self._build_outcore(log, cput1)
                return self._build_incore(log, cput1)
        else:
            raise ValueError(
                f"unknown pbc_ao2mo_mode {self._mode!r}; choose 'incore' or 'outcore'"
            )

    def get_occ_blk(self, i0, i1):
        if (
            getattr(self, '_refcell_ovLR', None) is not None
            and i1 <= self._nlo_per_cell
        ):
            return self._refcell_ovLR[i0:i1], self._refcell_ovLI[i0:i1]
        if self.ovLR is not None:
            return np.asarray(self.ovLR[i0:i1], order='C'), np.asarray(
                self.ovLI[i0:i1], order='C'
            )
        raise RuntimeError('The occupied-virtual integrals are not built or were closed.')

    def close(self):
        """Release outcore resources."""
        self.ovLR = None
        self.ovLI = None
        if getattr(self, '_refcell_ovLR', None) is not None:
            self._refcell_ovLR = None
            self._refcell_ovLI = None
        if getattr(self, '_h5file', None) is not None:
            self._h5file.close()
            self._h5file = None

    def get_projected_blk(self, j, proj):
        """Return ``proj.T`` contracted with the occupied block ``j``."""
        ivLR, ivLI = self.get_occ_blk(j, j + 1)
        return lib.dot(proj.T.conj(), ivLR[0]), lib.dot(proj.T.conj(), ivLI[0])

    def get_projected_blk_batch(self, j, projectors):
        """Batch projected occupied-virtual DF blocks for one occupied index."""
        if not projectors:
            return []
        resultR, resultI = self.get_projected_blk(j, np.hstack(projectors))
        offsets = np.cumsum([proj.shape[1] for proj in projectors])[:-1]
        return list(zip(np.split(resultR, offsets), np.split(resultI, offsets)))

    def _build_kspace_data(self, log, cput1):
        """Build the compact k-space data used by periodic ERI paths."""
        npc = self._nlo_per_cell
        nkpts = len(self.kpts)
        nocc = self.nocc
        naux_by_q = self.naux_by_q
        naux = self.naux
        Naux = self.Naux_ibz
        nqpts = len(self.qpts_ibz)
        nao = self.cell.nao_nr()
        nvir = self.nvir
        COMPLEX = np.complex128

        kscf = self._kscf
        nocc_k = kscf.cell.nelectron // 2
        frozen_k = nocc_k - npc
        k_can_vir = [
            np.asarray(np.asarray(c)[:, np.asarray(occ) <= 1e-10], order='C')
            for c, occ in zip(kscf.mo_coeff, kscf.mo_occ)
        ]
        nvir_k = max(c.shape[1] for c in k_can_vir)
        k_vir_sc = self.s2k_mo_coeff(self.vir_coeff)

        s_k = kscf.get_ovlp()
        self._U_k = []
        for kj in range(nkpts):
            U = lib.dot(k_can_vir[kj].conj().T, lib.dot(s_k[kj], k_vir_sc[kj]))
            self._U_k.append(U)

        if log.verbose >= logger.DEBUG:
            for kj in range(nkpts):
                U = self._U_k[kj]
                recon = lib.dot(k_can_vir[kj], U)
                err = np.linalg.norm(recon - k_vir_sc[kj])
                occ_idx = list(range(frozen_k, nocc_k))
                k_occ_active = kscf.mo_coeff[kj][:, occ_idx]
                overlap = lib.dot(k_occ_active.conj().T, lib.dot(s_k[kj], k_vir_sc[kj]))
                log.debug(
                    'proj check kj=%d: ||recon_err||=%.2e  ||occ_overlap||=%.2e  '
                    'nvir=%d nao=%d',
                    kj,
                    err,
                    np.linalg.norm(overlap),
                    k_can_vir[kj].shape[1],
                    nao,
                )

        ref_occ = self.occ_coeff[:, :npc]
        k_occ_ref = self.s2k_mo_coeff(ref_occ)
        self._phase_factor = np.sqrt(nkpts) * self.phase

        self._qi_ranges = []
        self._kj_for_ki_qi = [dict() for _ in range(nkpts)]
        for qi, q in enumerate(self.ibz2bz):
            nauxq = naux_by_q[q]
            b0_q = naux * qi
            self._qi_ranges.append((b0_q, nauxq))
            for ki, kj in self.kikj_by_q[q]:
                assert qi not in self._kj_for_ki_qi[ki], (
                    f'Duplicate ki={ki} for qi={qi}: kj={kj} vs {self._kj_for_ki_qi[ki][qi]}'
                )
                self._kj_for_ki_qi[ki][qi] = kj

        mem_df = 2 * nkpts * npc * nvir_k * Naux * 8 / 1024**2.0
        mem_full = 2 * nocc * nvir * Naux * 8 / 1024**2.0
        mem_avail = self.max_memory - lib.current_memory()[0]
        log.info(
            'ao2mo kspace data: est mem= %.2f MB  avail mem= %.2f MB  '
            '(nkpts=%d, npc=%d, nvir_k=%d, Naux=%d, full= %.2f MB)',
            mem_df,
            mem_avail,
            nkpts,
            npc,
            nvir_k,
            Naux,
            mem_full,
        )

        self._ovL_k_R = np.zeros((nkpts, npc, nvir_k, Naux))
        self._ovL_k_I = np.zeros((nkpts, npc, nvir_k, Naux))

        k_occ_ref_h = [
            np.ascontiguousarray(k_occ_ref[k].conj().T)
            for k in range(nkpts)
        ]
        with_df = self.with_df
        kpts = self.kpts
        with _load3c(with_df._cderi, with_df._dataname) as getitem:
            for qi, q in enumerate(self.ibz2bz):
                nauxq = naux_by_q[q]
                w = self.qpts_ibz_weights[qi]
                b0_q = naux * qi
                for ki, kj in self.kikj_by_q[q]:
                    Lpq_ao = np.asarray(getitem(kpts[ki], kpts[kj])[:nauxq], order='C')
                    if Lpq_ao[0].size != nao**2:
                        Lpq_ao = lib.unpack_tril(Lpq_ao).astype(COMPLEX)
                    nvir_kj = k_can_vir[kj].shape[1]
                    tmp = np.matmul(k_occ_ref_h[ki], Lpq_ao.reshape(nauxq, nao, nao))
                    Lpq = lib.dot(
                        tmp.reshape(nauxq * npc, nao), k_can_vir[kj]
                    ).reshape(nauxq, npc, nvir_kj)
                    LpqR = (w * Lpq.real).transpose(1, 2, 0)
                    LpqI = (w * Lpq.imag).transpose(1, 2, 0)
                    Lpq_ao = tmp = Lpq = None

                    self._ovL_k_R[ki][:, :nvir_kj, b0_q : b0_q + nauxq] += LpqR
                    self._ovL_k_I[ki][:, :nvir_kj, b0_q : b0_q + nauxq] += LpqI
                    LpqR = LpqI = None
                cput1 = log.timer('kspace ao2mo for qidx %d/%d' % (qi + 1, nqpts), *cput1)

        return cput1

    def _build_incore(self, log, cput1):
        """Build full supercell ``ovLR`` and ``ovLI`` in memory."""
        cput1 = self._build_kspace_data(log, cput1)

        npc = self._nlo_per_cell
        nkpts = len(self.kpts)
        nocc = self.nocc
        nvir = self.nvir
        Naux = self.Naux_ibz
        nqpts = len(self._qi_ranges)

        mem_df = 2 * nocc * nvir * Naux * 8 / 1024**2.0
        mem_avail = self.max_memory - lib.current_memory()[0]
        log.info(
            'incore reconstruct: full ovL %.2f MB, avail %.2f MB', mem_df, mem_avail
        )

        self.ovLR = np.zeros((nocc, nvir, Naux))
        self.ovLI = np.zeros((nocc, nvir, Naux))
        pf = self._phase_factor
        pfR_all = pf.real
        pfI_all = pf.imag

        U_k_RT = [np.ascontiguousarray(U.real.T) for U in self._U_k]
        U_k_IT = [np.ascontiguousarray(U.imag.T) for U in self._U_k]
        for qi in range(nqpts):
            b0, nauxq = self._qi_ranges[qi]
            for j_ref in range(npc):
                tR = np.empty((nkpts, nvir, nauxq))
                tI = np.empty((nkpts, nvir, nauxq))
                for ki in range(nkpts):
                    kj = self._kj_for_ki_qi[ki][qi]
                    UR = U_k_RT[kj]
                    UI = U_k_IT[kj]
                    nvir_kj = UR.shape[1]
                    ovkR = self._ovL_k_R[ki][j_ref, :nvir_kj, b0 : b0 + nauxq]
                    ovkI = self._ovL_k_I[ki][j_ref, :nvir_kj, b0 : b0 + nauxq]
                    tR[ki] = lib.dot(UR, ovkR) - lib.dot(UI, ovkI)
                    tI[ki] = lib.dot(UI, ovkR) + lib.dot(UR, ovkI)

                tR_2d = tR.reshape(nkpts, nvir * nauxq)
                tI_2d = tI.reshape(nkpts, nvir * nauxq)
                blkR = (lib.dot(pfR_all, tR_2d) - lib.dot(pfI_all, tI_2d)).reshape(
                    nkpts, nvir, nauxq
                )
                blkI = (lib.dot(pfR_all, tI_2d) + lib.dot(pfI_all, tR_2d)).reshape(
                    nkpts, nvir, nauxq
                )
                self.ovLR[j_ref::npc, :, b0 : b0 + nauxq] = blkR
                self.ovLI[j_ref::npc, :, b0 : b0 + nauxq] = blkI
            cput1 = log.timer('incore reconstruct qidx %d/%d' % (qi + 1, nqpts), *cput1)

        self._ovL_k_R = None
        self._ovL_k_I = None
        self._U_k = None
        self._phase_factor = None
        self._qi_ranges = None
        self._kj_for_ki_qi = None

    def _build_outcore(self, log, cput1):
        """Build full supercell ``ovLR`` and ``ovLI`` on disk."""
        cput1 = self._build_kspace_data(log, cput1)

        npc = self._nlo_per_cell
        nkpts = len(self.kpts)
        nocc = self.nocc
        nvir = self.nvir
        Naux = self.Naux_ibz
        nqpts = len(self._qi_ranges)

        disk_gb = 2 * nocc * nvir * Naux * 8 / 1e9
        log.info('outcore reconstruct: %.2f GB to disk', disk_gb)

        self._h5file = lib.H5TmpFile()
        log.info('outcore file: %s', self._h5file.filename)
        chunks = (1, nvir, min(Naux, 8192))
        self.ovLR = self._h5file.create_dataset(
            'ovLR', (nocc, nvir, Naux), dtype='f8', chunks=chunks
        )
        self.ovLI = self._h5file.create_dataset(
            'ovLI', (nocc, nvir, Naux), dtype='f8', chunks=chunks
        )

        pf = self._phase_factor
        pfR_all = pf.real
        pfI_all = pf.imag

        for qi in range(nqpts):
            b0, nauxq = self._qi_ranges[qi]

            bufR = np.empty((nkpts, npc, nvir, nauxq))
            bufI = np.empty((nkpts, npc, nvir, nauxq))
            for j_ref in range(npc):
                tR = np.empty((nkpts, nvir, nauxq))
                tI = np.empty((nkpts, nvir, nauxq))
                for ki in range(nkpts):
                    kj = self._kj_for_ki_qi[ki][qi]
                    U_kj = self._U_k[kj]
                    nvir_kj = U_kj.shape[0]
                    ovkR = self._ovL_k_R[ki][j_ref, :nvir_kj, b0 : b0 + nauxq]
                    ovkI = self._ovL_k_I[ki][j_ref, :nvir_kj, b0 : b0 + nauxq]
                    UR = U_kj.real.T
                    UI = U_kj.imag.T
                    tR[ki] = lib.dot(UR, ovkR) - lib.dot(UI, ovkI)
                    tI[ki] = lib.dot(UI, ovkR) + lib.dot(UR, ovkI)
                tR_2d = tR.reshape(nkpts, nvir * nauxq)
                tI_2d = tI.reshape(nkpts, nvir * nauxq)
                bufR[:, j_ref] = (
                    lib.dot(pfR_all, tR_2d) - lib.dot(pfI_all, tI_2d)
                ).reshape(nkpts, nvir, nauxq)
                bufI[:, j_ref] = (
                    lib.dot(pfR_all, tI_2d) + lib.dot(pfI_all, tR_2d)
                ).reshape(nkpts, nvir, nauxq)

            for T in range(nkpts):
                self.ovLR[T * npc : (T + 1) * npc, :, b0 : b0 + nauxq] = bufR[T]
                self.ovLI[T * npc : (T + 1) * npc, :, b0 : b0 + nauxq] = bufI[T]
            cput1 = log.timer(
                'outcore reconstruct qidx %d/%d' % (qi + 1, nqpts), *cput1
            )

        self._refcell_ovLR = np.asarray(self.ovLR[:npc], order='C')
        self._refcell_ovLI = np.asarray(self.ovLI[:npc], order='C')

        self._ovL_k_R = None
        self._ovL_k_I = None
        self._U_k = None
        self._phase_factor = None
        self._qi_ranges = None
        self._kj_for_ki_qi = None
