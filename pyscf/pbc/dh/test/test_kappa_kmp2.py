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
import numpy as np
import pytest

from pyscf.pbc import gto, mp, scf
from pyscf.pbc.dh import KappaKMP2


def he2_reference(df_backend, kpts_mesh=(2, 1, 1), **kpts_kwargs):
    mesh = [15, 15, 15] if df_backend == 'fft' else None
    cell = gto.M(atom='He 0 0 0; He 0 0 2', a=np.eye(3) * 4, basis='gth-dzvp',
                 pseudo='gth-pade', mesh=mesh, verbose=0)
    mf = scf.KRHF(cell, cell.make_kpts(kpts_mesh, **kpts_kwargs))
    if df_backend == 'gdf':
        mf = mf.density_fit()
    elif df_backend == 'rsdf':
        mf = mf.rs_density_fit()
    mf.conv_tol = 1e-10
    mf.kernel()
    return mf


@pytest.mark.parametrize('df_backend', ['gdf', 'rsdf', 'fft'])
@pytest.mark.parametrize('frozen', [None, 1])
def test_large_kappa_recovers_kmp2(df_backend, frozen):
    mf = he2_reference(df_backend)
    ref = mp.KMP2(mf, frozen=frozen)
    ref.kernel(with_t2=True)
    pt = KappaKMP2(mf, 1e4, frozen=frozen)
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


def test_time_reversal_kpoints_match_full_mesh():
    full = KappaKMP2(he2_reference('gdf', (3, 1, 1)), 1.1)
    reduced = KappaKMP2(he2_reference('gdf', (3, 1, 1), time_reversal_symmetry=True), 1.1)
    assert reduced.kernel()[0] == pytest.approx(full.kernel()[0], abs=1e-8)


def test_max_memory_is_enforced():
    mf = he2_reference('gdf')
    mf.max_memory = 0
    with pytest.raises(MemoryError, match='memory usage'):
        KappaKMP2(mf, 1.45).kernel(with_t2=True)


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
