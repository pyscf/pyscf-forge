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

"""End-to-end checks of periodic kappa-MP2 on converged references."""
import warnings

import numpy as np
import pytest

from pyscf.pbc import gto, mp, scf
from pyscf.pbc.dh import KappaKMP2
from pyscf.pbc.dh.kappa_mp2 import SERIES_X, configure_kmp2, kappa_amp_factor, kappa_g

LARGE_KAPPA = 1e4


def he2_reference(df_backend, kpts_mesh=(2, 1, 1), scaled_center=None, **kpts_kwargs):
    mesh = [9, 9, 9] if df_backend == 'fft' else None
    cell = gto.M(atom='He 0 0 0; He 0 0 2', a=np.eye(3) * 4, basis='gth-dzvp',
                 pseudo='gth-pade', mesh=mesh, verbose=0)
    kpts = cell.make_kpts(kpts_mesh, scaled_center=scaled_center, **kpts_kwargs)
    mf = scf.KRHF(cell, kpts)
    if df_backend == 'gdf':
        mf = mf.density_fit()
    elif df_backend == 'rsdf':
        mf = mf.rs_density_fit()
    mf.conv_tol = 1e-10
    mf.kernel()
    return mf


def test_kappa_g_handles_mixed_small_and_large_denominators():
    delta = np.array([0.0, -1e-9, 1e-7, SERIES_X / 1.45, 0.5, 5.0])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        g = kappa_g(delta, 1.45)
        af = kappa_amp_factor(delta, 1.45)
        g_empty = kappa_g(np.empty((0, 3)), 1.45)
        af_empty = kappa_amp_factor(np.empty((0, 3)), 1.45)
    assert g_empty.shape == (0, 3) and af_empty.shape == (0, 3)
    assert np.allclose(g, [float(kappa_g(d, 1.45)) for d in delta], rtol=1e-14, atol=1e-15)
    assert np.allclose(af, [float(kappa_amp_factor(d, 1.45)) for d in delta], rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize('df_backend', ['gdf', 'rsdf', 'fft'])
@pytest.mark.parametrize('frozen', [None, 1])
def test_large_kappa_recovers_kmp2(df_backend, frozen):
    mf = he2_reference(df_backend)
    ref = mp.KMP2(mf, frozen=frozen)
    ref.kernel(with_t2=True)
    pt = KappaKMP2(mf, LARGE_KAPPA, frozen=frozen)
    e_corr, t2 = pt.kernel(with_t2=True)
    assert e_corr == pytest.approx(ref.e_corr, abs=1e-11)
    assert pt.e_corr_os == pytest.approx(ref.e_corr_os, abs=1e-11)
    assert np.allclose(t2, ref.t2, atol=1e-11)


def test_kappa_energy_matches_regularized_sum_over_kmp2_amplitudes():
    kappa = 1.1
    mf = he2_reference('gdf')
    ref = mp.KMP2(mf)
    ref.kernel(with_t2=True)
    nocc, nkpts = ref.nocc, ref.nkpts
    kconserv = ref.khelper.kconserv
    e_occ = [e[:nocc] for e in mf.mo_energy]
    e_vir = [e[nocc:] for e in mf.mo_energy]
    e_os = 0.0
    for ki, kj, ka in np.ndindex(nkpts, nkpts, nkpts):
        kb = kconserv[ki, ka, kj]
        delta = (e_vir[ka][:, None] + e_vir[kb]
                 - e_occ[ki][:, None, None, None] - e_occ[kj][:, None, None])
        damping = (1 - np.exp(-kappa * delta))**2
        e_os -= np.sum(abs(ref.t2[ki, kj, ka])**2 * delta * damping) / nkpts
    pt = KappaKMP2(mf, kappa)
    pt.kernel()
    assert pt.e_corr_os == pytest.approx(e_os, abs=1e-11)
    assert ref.e_corr_os < pt.e_corr_os < 0


@pytest.mark.parametrize('df_backend', ['gdf', 'fft'])
@pytest.mark.parametrize('kmesh,scaled_center', [
    ([3, 1, 1], None),
    ([2, 2, 1], [0.17, 0.23, 0.0]),
])
def test_symmetry_and_blocking_on_odd_and_shifted_meshes(df_backend, kmesh, scaled_center):
    mf = he2_reference(df_backend, kpts_mesh=kmesh, scaled_center=scaled_center)
    ref = configure_kmp2(mp.KMP2(mf))
    ref.kernel(with_t2=True)
    large = KappaKMP2(mf, LARGE_KAPPA)
    e_large, t2_large = large.kernel(with_t2=True)
    assert e_large == pytest.approx(ref.e_corr, abs=1e-12)
    assert large.e_corr_os == pytest.approx(ref.e_corr_os, abs=1e-12)
    assert large.e_corr_ss == pytest.approx(ref.e_corr_ss, abs=1e-12)
    assert np.allclose(t2_large, ref.t2, atol=1e-12)

    full = KappaKMP2(mf, 1.45)
    e_full, t2_full = full.kernel(with_t2=True)
    blocked = KappaKMP2(mf, 1.45)
    blocked.max_memory = 1e-3
    e_blk, t2_blk = blocked.kernel(with_t2=True)
    e_blk_no_t2, t2_none = blocked.kernel(with_t2=False)

    assert t2_none is None
    assert e_blk == pytest.approx(e_full, abs=1e-12)
    assert e_blk_no_t2 == pytest.approx(e_full, abs=1e-12)
    assert blocked.e_corr_os == pytest.approx(full.e_corr_os, abs=1e-12)
    assert blocked.e_corr_ss == pytest.approx(full.e_corr_ss, abs=1e-12)
    assert np.allclose(t2_blk, t2_full, atol=1e-12)


def test_per_k_frozen_padded_and_trs_match_pyscf():
    mf = he2_reference('gdf', (3, 1, 1))
    frozen = [[0], [0, 1], [0, 5]]

    ref = configure_kmp2(mp.KMP2(mf, frozen=frozen))
    ref.kernel(with_t2=True)
    e_large, t2_large = KappaKMP2(mf, LARGE_KAPPA, frozen=frozen).kernel(with_t2=True)
    assert e_large == pytest.approx(ref.e_corr, abs=1e-12)
    assert np.allclose(t2_large, ref.t2, atol=1e-12)

    full = KappaKMP2(mf, 1.45, frozen=frozen)
    e_full, t2_full = full.kernel(with_t2=True)
    blocked = KappaKMP2(mf, 1.45, frozen=frozen)
    blocked.max_memory = 1e-3
    e_blk, t2_blk = blocked.kernel(with_t2=True)
    assert e_blk == pytest.approx(e_full, abs=1e-12)
    assert np.allclose(t2_blk, t2_full, atol=1e-12)

    mf_trs = he2_reference('gdf', (1, 1, 3), time_reversal_symmetry=True)
    ref_trs = configure_kmp2(mp.KMP2(mf_trs.to_khf()))
    ref_trs.kernel(with_t2=True)
    e_trs, t2_trs = KappaKMP2(mf_trs, LARGE_KAPPA).kernel(with_t2=True)
    assert e_trs == pytest.approx(ref_trs.e_corr, abs=1e-12)
    assert np.allclose(t2_trs, ref_trs.t2, atol=1e-12)


def test_2d_cell_blocked_and_unblocked_match_pyscf():
    cell = gto.M(atom='He 0 0 0; He 0 1.8 0', a=np.diag([3.8, 3.8, 8.0]), dimension=2,
                 basis='gth-dzvp', pseudo='gth-pade', verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts([2, 2, 1], scaled_center=[0.13, 0.29, 0.0])).density_fit()
    mf.conv_tol = 1e-10
    mf.kernel()

    ref = configure_kmp2(mp.KMP2(mf))
    ref.kernel(with_t2=True)
    e_large, t2_large = KappaKMP2(mf, LARGE_KAPPA).kernel(with_t2=True)
    assert e_large == pytest.approx(ref.e_corr, abs=1e-12)
    assert np.allclose(t2_large, ref.t2, atol=1e-12)

    full = KappaKMP2(mf, 1.45)
    e_full, t2_full = full.kernel(with_t2=True)
    blocked = KappaKMP2(mf, 1.45)
    blocked.max_memory = 1e-3
    e_blk, t2_blk = blocked.kernel(with_t2=True)
    assert e_blk == pytest.approx(e_full, abs=1e-12)
    assert np.allclose(t2_blk, t2_full, atol=1e-12)


def test_time_reversal_kpoints_match_full_mesh():
    full = KappaKMP2(he2_reference('gdf', (3, 1, 1)), 1.1)
    reduced = KappaKMP2(he2_reference('gdf', (3, 1, 1), time_reversal_symmetry=True), 1.1)
    assert reduced.kernel()[0] == pytest.approx(full.kernel()[0], abs=1e-8)


def test_degenerate_and_inverted_references():
    mf = he2_reference('gdf')
    nocc = mf.cell.nelectron // 2
    occupied = np.arange(len(mf.mo_energy[0])) < nocc
    mf.mo_energy = [np.zeros_like(e) for e in mf.mo_energy]
    e_corr, t2 = KappaKMP2(mf, 1.45).kernel(with_t2=True)
    assert e_corr == 0.0
    assert np.all(np.isfinite(t2))

    mf.mo_energy = [np.where(occupied, 0.1, 0.0) for _ in mf.mo_energy]
    with pytest.raises(RuntimeError, match='negative orbital-energy denominator'):
        KappaKMP2(mf, 1.45).kernel()


@pytest.mark.parametrize('kappa', [None, 0, -1.0, float('nan'), float('inf'), True, '1.45'])
def test_invalid_kappa_is_refused(kappa):
    with pytest.raises(ValueError, match='kappa'):
        KappaKMP2(he2_reference('gdf', (1, 1, 1)), kappa)


def test_mutated_invalid_kappa_is_refused_in_kernel():
    pt = KappaKMP2(he2_reference('gdf', (1, 1, 1)), 1.45)
    pt.kappa = -1.0
    with pytest.raises(ValueError, match='kappa'):
        pt.kernel()
    with pytest.raises(ValueError, match='kappa'):
        kappa_g(1.0, -1.0)
    with pytest.raises(ValueError, match='kappa'):
        kappa_amp_factor(1.0, 0.0)
