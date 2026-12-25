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
from pyscf.ao2mo import _ao2mo
from pyscf.pbc.lno.tools import K2SDF


def has_frozen_virtuals(mylpno):
    """Whether the active virtual space is smaller than that of the KSCF object."""
    nvir = sum(np.count_nonzero(np.asarray(occ) <= 1e-10) for occ in mylpno._kscf.mo_occ)
    return np.count_nonzero(mylpno.get_split_mask()[2]) != nvir


def needs_supercell_virtuals(mylpno):
    """Whether the active virtual space or its Fock matrix cannot be taken from the KSCF object."""
    return has_frozen_virtuals(mylpno) or mylpno.has_overridden_orbitals()


def resolve_ao2mo_mode(mylpno):
    """Resolve ``pbc_ao2mo_mode`` into one of ``'direct'``, ``'incore'``, or ``'outcore'``."""
    mode = getattr(mylpno, 'pbc_ao2mo_mode', 'auto')
    osv_mode = getattr(mylpno, 'pbc_osv_mode', 'refcell')
    if mode == 'auto':
        if osv_mode == 'pao' and not needs_supercell_virtuals(mylpno):
            return 'direct'
        return 'incore'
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
        return 'direct'
    if mode in ('incore', 'outcore'):
        return mode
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

    if pbc_ao2mo_mode == 'direct':
        return _DFDIRECTERIS_PAO_PBC(
            with_df,
            lo_coeff,
            mylpno.max_memory,
            nlo_per_cell=nlo_per_cell,
            kscf=kscf,
            kmesh=kmesh,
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


class _DFDIRECTERIS_PAO_PBC(K2SDF):
    """O(N_k)-memory streaming q-block periodic DF helper for PAO-basis local MP2."""

    def __init__(
        self,
        with_df,
        occ_coeff,
        max_memory,
        nlo_per_cell,
        kscf,
        kmesh=None,
        verbose=None,
        stdout=None,
    ):
        K2SDF.__init__(self, with_df, kmesh=kmesh)
        self.occ_coeff = occ_coeff
        self.max_memory = max_memory
        self.verbose = verbose
        self.stdout = stdout
        self._mode = 'direct'
        self._nlo_per_cell = int(nlo_per_cell)
        self._kscf = kscf
        self.ovLR = None
        self.ovLI = None
        self._k_occ_ref = self.s2k_mo_coeff(occ_coeff[:, :self._nlo_per_cell])

    @property
    def nocc(self):
        return self.occ_coeff.shape[1]

    def close(self):
        self._k_occ_ref = None

    def get_occ_blk(self, i0, i1):
        raise RuntimeError(
            "These integrals were built with pbc_ao2mo_mode='direct', which streams PAO "
            "blocks and stores no occupied-virtual tensor, so they cannot be used with "
            "pbc_osv_mode='refcell'. Build them with pbc_ao2mo_mode='incore' or 'outcore'."
        )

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
        if self._k_occ_ref is None:
            self._k_occ_ref = self.s2k_mo_coeff(
                self.occ_coeff[:, :self._nlo_per_cell]
            )
        npc = self._nlo_per_cell
        nkpts = len(self.kpts)
        nao = self.cell.nao_nr()
        npao_cell = pao.npao_cell
        p_k_norm = pao.p_k_norm
        k_occ_ref = self._k_occ_ref
        naux_by_q = self.naux_by_q
        phase_conj = np.ascontiguousarray(self.phase.conj())
        phase_0_conj = self.phase[:, 0].conj()
        tao = []

        for qi, q in enumerate(self.ibz2bz):
            nauxq = int(naux_by_q[q])
            w = float(self.qpts_ibz_weights[qi])
            q_phase = nkpts * self.phase[:, q] * phase_0_conj
            if npao_cell == 0 or nauxq == 0:
                yield qi, int(q), q_phase, np.zeros(
                    (nkpts, npc, npao_cell, nauxq), dtype=np.complex128
                )
                continue
            b_k = np.zeros((nkpts, npc, npao_cell, nauxq), dtype=np.complex128)
            for (ki, kj), lpq_ao in self.loop(q):
                if lpq_ao[0].size != nao**2:
                    lpq_ao = lib.unpack_tril(lpq_ao).astype(np.complex128)
                mo = np.asarray(
                    np.hstack((k_occ_ref[ki], p_k_norm[kj])), order='F'
                )
                lpq = _ao2mo.r_e2(
                    lpq_ao, mo, (0, npc, npc, npc + npao_cell), tao, None
                )
                b_k[ki] = (
                    w * lpq.reshape(nauxq, npc, npao_cell)
                ).transpose(1, 2, 0)
            b_q = lib.dot(
                phase_conj, b_k.reshape(nkpts, -1)
            ).reshape(nkpts, npc, npao_cell, nauxq)
            del b_k
            yield qi, int(q), q_phase, b_q


class _DFINCOREERIS_PBC(K2SDF):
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

        tao = []
        ao_loc = None

        for qi, q in enumerate(self.ibz2bz):
            nauxq = naux_by_q[q]
            w = self.qpts_ibz_weights[qi]
            b0_q = naux * qi
            for (ki, kj), Lpq_ao in self.loop(q):
                if Lpq_ao[0].size != nao**2:
                    Lpq_ao = lib.unpack_tril(Lpq_ao).astype(COMPLEX)
                mo = np.asarray(np.hstack((k_occ_ref[ki], k_can_vir[kj])), order='F')
                nvir_kj = k_can_vir[kj].shape[1]
                ijslice = (0, npc, npc, npc + nvir_kj)
                Lpq = _ao2mo.r_e2(Lpq_ao, mo, ijslice, tao, ao_loc)
                Lpq = Lpq.reshape(nauxq, npc, nvir_kj)
                LpqR = (w * Lpq.real).transpose(1, 2, 0)
                LpqI = (w * Lpq.imag).transpose(1, 2, 0)
                Lpq_ao = Lpq = None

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

        for qi in range(nqpts):
            b0, nauxq = self._qi_ranges[qi]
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
