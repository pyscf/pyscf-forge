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

"""End-to-end checks of KRDH against PySCF KRKS + KMP2 and between equivalent inputs."""
import io

import numpy as np
import pytest

from pyscf.lib import logger
from pyscf.pbc import dft, gto, mp, scf
from pyscf.pbc.dh import KRDH, DoubleHybridFunctional, KappaKMP2, parse_dh_xc
from pyscf.pbc.lib import kpts as libkpts

CONV_TOL = 1e-11


def h2_cell(a=2.6, **kwargs):
    return gto.M(atom='H 0 0 0; H 0.8 0 0', a=np.diag([a, 4.0, 4.0]), basis='gth-dzvp',
                 pseudo='gth-pade', verbose=0, **kwargs)


def he2_cell():
    return gto.M(atom='He 0 0 0; He 0 0 2', a=np.eye(3) * 4, basis='gth-dzvp',
                 pseudo='gth-pade', verbose=0)


@pytest.fixture(scope='module')
def cell():
    return h2_cell()


@pytest.fixture(scope='module')
def kpts(cell):
    return cell.make_kpts([2, 1, 1])


def run(cell, xc, kpts, **kwargs):
    dh = KRDH(cell, xc=xc, kpts=kpts, conv_tol=CONV_TOL, **kwargs)
    dh.kernel()
    return dh


def pyscf_reference(cell, kpts, xc_scf, c_os, c_ss, xc_eng=None, frozen=None):
    if xc_scf == 'HF':
        mf = scf.KRHF(cell, kpts)
    else:
        mf = dft.KRKS(cell, kpts, xc=xc_scf)
    mf = mf.density_fit()
    mf.with_df.build(j_only=False)
    mf.conv_tol = CONV_TOL
    e_dfa = mf.kernel()
    if xc_eng is not None:
        mf_eng = dft.KRKS(cell, kpts, xc=xc_eng)
        mf_eng.with_df = mf.with_df
        mf_eng.grids = mf.grids
        e_dfa = mf_eng.energy_tot(dm=mf.make_rdm1())
    pt = mp.KMP2(mf, frozen=frozen)
    pt.kernel(with_t2=False)
    return e_dfa + c_os * pt.e_corr_os + c_ss * pt.e_corr_ss


@pytest.mark.parametrize('xc,xc_scf,c_os,c_ss', [
    ('HF-MP2', 'HF', 1.0, 1.0),
    ('B2PLYP', '0.53*HF + 0.47*B88, 0.73*LYP', 0.27, 0.27),
    ('B2GP-PLYP', '0.65*HF + 0.35*B88, 0.64*LYP', 0.36, 0.36),
    ('PBE0-DH', '0.5*HF + 0.5*PBE, 0.875*PBE', 0.125, 0.125),
    ('DSD-PBEP86', '0.72*HF + 0.28*PBE, 0.44*P86', 0.51, 0.36),
    ('PBE, PBE + 0.2*MP2', 'PBE', 0.2, 0.2),
])
def test_functional_matches_pyscf_krks_and_kmp2(cell, kpts, xc, xc_scf, c_os, c_ss):
    ref = pyscf_reference(cell, kpts, xc_scf, c_os, c_ss)
    assert run(cell, xc, kpts).e_tot == pytest.approx(ref, abs=1e-8)


def test_xyg3_name_and_code_pair_match_pyscf(cell, kpts):
    xc_eng = '0.8033*HF - 0.0140*LDA + 0.2107*B88, 0.6789*LYP'
    ref = pyscf_reference(cell, kpts, 'B3LYPg', 0.3211, 0.3211, xc_eng=xc_eng)
    for xc in ('XYG3', ('B3LYPg', xc_eng + ' + 0.3211*MP2')):
        assert run(cell, xc, kpts).e_tot == pytest.approx(ref, abs=1e-8)


def test_hybrid_energy_on_non_hybrid_orbitals(cell, kpts):
    ref = pyscf_reference(cell, kpts, 'PBE', 0.25, 0.25, xc_eng='0.5*HF + 0.5*PBE, 0.75*PBE')
    xc = ('PBE', '0.5*HF + 0.5*PBE, 0.75*PBE + 0.25*MP2')
    assert run(cell, xc, kpts).e_tot == pytest.approx(ref, abs=1e-8)


def test_functional_object_matches_name_and_carries_kappa(cell, kpts):
    spec = {'xc_scf': '0.53*HF + 0.47*B88, 0.73*LYP', 'c_pt2': 0.27}
    named = run(cell, 'B2PLYP', kpts)
    custom = run(cell, DoubleHybridFunctional(**spec), kpts)
    assert custom.e_tot == pytest.approx(named.e_tot, abs=1e-9)

    kappa_named = run(cell, 'B2PLYP', kpts, kappa=1.1)
    kappa_custom = run(cell, DoubleHybridFunctional(kappa=1.1, **spec), kpts)
    assert kappa_custom.e_tot == pytest.approx(kappa_named.e_tot, abs=1e-9)
    assert named.e_pt2 < kappa_named.e_pt2 < 0


def test_hyphenated_wb97x_2_keeps_its_pt2_part(cell, kpts):
    named = run(cell, 'wB97X_2', kpts)
    hyphenated = run(cell, 'wB97X-2', kpts)
    assert hyphenated.e_pt2 == pytest.approx(named.e_pt2, abs=1e-9)
    assert hyphenated.e_tot == pytest.approx(named.e_tot, abs=1e-9)
    assert hyphenated.e_pt2 < 0


@pytest.mark.parametrize('time_reversal', [False, True])
def test_linearly_dependent_basis_matches_kmp2_without_placeholders(time_reversal):
    shells = [[0, [exponent, 1]] for exponent in (1.2, 0.4, 0.12, 0.05)]
    cell = gto.M(atom='He 0 0 0; He 0 0 2', a=np.eye(3) * 3, basis={'He': shells},
                 precision=1e-10, verbose=0)
    kpts = cell.make_kpts([3, 1, 1], time_reversal_symmetry=time_reversal)
    dh = run(cell, 'HF-MP2', kpts)

    full = dh.mf_s.to_khf() if time_reversal else dh.mf_s.copy()
    real = [e < 1e20 for e in full.mo_energy]
    assert [int(r.sum()) for r in real] == [7, 8, 8]
    full.mo_coeff = [c[:, r] for c, r in zip(full.mo_coeff, real)]
    full.mo_energy = [e[r] for e, r in zip(full.mo_energy, real)]
    full.mo_occ = [occ[r] for occ, r in zip(full.mo_occ, real)]
    ref = mp.KMP2(full)
    ref.kernel(with_t2=False)

    assert dh.e_corr_os == pytest.approx(ref.e_corr_os, abs=1e-9)
    assert dh.e_corr_ss == pytest.approx(ref.e_corr_ss, abs=1e-9)
    assert KappaKMP2(dh.mf_s, 1e5).kernel()[0] == pytest.approx(ref.e_corr, abs=1e-9)
    assert [c.shape[1] for c in dh.mf_s.mo_coeff] == [8] * len(dh.mf_s.mo_coeff)


def test_frozen_orbital_matches_pyscf():
    cell = he2_cell()
    kpts = cell.make_kpts([2, 1, 1])
    ref = pyscf_reference(cell, kpts, '0.53*HF + 0.47*B88, 0.73*LYP', 0.27, 0.27, frozen=1)
    assert run(cell, 'B2PLYP', kpts, frozen=1).e_tot == pytest.approx(ref, abs=1e-8)


@pytest.mark.parametrize('df_backend', ['gdf', 'fft'])
@pytest.mark.parametrize('xc,kappa', [('B2PLYP', None), ('B2PLYP', 1.1),
                                      ('PBE, PBE + 0.2*MP2', None)])
def test_time_reversal_kpoints_match_full_mesh(cell, df_backend, xc, kappa):
    if df_backend == 'fft':
        cell = h2_cell(mesh=[15, 21, 21])
    mesh = [3, 1, 1]
    full = run(cell, xc, cell.make_kpts(mesh), df_backend=df_backend, kappa=kappa)
    reduced = run(cell, xc, cell.make_kpts(mesh, time_reversal_symmetry=True),
                  df_backend=df_backend, kappa=kappa)
    assert len(reduced.mf_s.mo_energy) == 2
    assert reduced.e_tot == pytest.approx(full.e_tot, abs=1e-7)
    assert reduced.e_corr_ss == pytest.approx(full.e_corr_ss, abs=1e-7)


@pytest.mark.parametrize('kappa', [None, 1.1])
def test_kpoint_order_does_not_change_energy(cell, kappa):
    kpts = cell.make_kpts([4, 1, 1])
    ordered = run(cell, 'B2PLYP', kpts, kappa=kappa)
    shuffled = run(cell, 'B2PLYP', kpts[[0, 2, 1, 3]], kappa=kappa)
    assert shuffled.e_corr_os == pytest.approx(ordered.e_corr_os, abs=1e-8)
    assert shuffled.e_corr_ss == pytest.approx(ordered.e_corr_ss, abs=1e-8)


def test_two_dimensional_gdf_matches_fft():
    cell = gto.M(atom='H 0 0 0; H 0.8 0 0', a=np.diag([3.0, 3.0, 9.0]), dimension=2,
                 basis='gth-szv', pseudo='gth-pade', precision=1e-7, verbose=0)
    kpts = cell.make_kpts([2, 1, 1])
    gdf = run(cell, 'HF-MP2', kpts, auxbasis='def2-tzvp-ri')
    fft = run(cell, 'HF-MP2', kpts, df_backend='fft')
    assert gdf.e_corr_os == pytest.approx(fft.e_corr_os, abs=1e-5)
    assert gdf.e_corr_ss == pytest.approx(fft.e_corr_ss, abs=1e-5)


@pytest.mark.parametrize('xc_scf', ['HF', 'PBE'])
def test_mixed_density_fitting_keeps_plane_wave_part(xc_scf):
    cell = he2_cell()
    kpts = cell.make_kpts([2, 1, 1])
    mf = scf.KRHF(cell, kpts) if xc_scf == 'HF' else dft.KRKS(cell, kpts, xc=xc_scf)
    mf = mf.mix_density_fit()
    mf.conv_tol = CONV_TOL
    mf.kernel()
    xc = DoubleHybridFunctional(xc_scf=xc_scf, c_pt2=1.0)
    gdf = run(cell, xc, kpts)
    for kappa in (None, 1e4):
        dh = KRDH(cell, xc=xc, kpts=kpts, kappa=kappa)
        dh.mf_s = mf
        dh.kernel()
        assert dh.mf_s is mf
        assert dh.e_corr_os == pytest.approx(gdf.e_corr_os, abs=1e-4)
        assert dh.e_corr_ss == pytest.approx(gdf.e_corr_ss, abs=1e-4)


def test_scanner_follows_lattice_and_matches_fresh_driver(cell, kpts):
    stretched = h2_cell(a=2.8)
    scanner = KRDH(cell, xc='B2PLYP', kpts=kpts, conv_tol=CONV_TOL).as_scanner()
    first = scanner(cell)
    fresh = run(stretched, 'B2PLYP', stretched.make_kpts([2, 1, 1]))
    assert scanner(stretched) == pytest.approx(fresh.e_tot, abs=1e-8)
    assert scanner(cell) == pytest.approx(first, abs=1e-8)
    assert scanner('H 0 0 0; H 0.8 0 0') == pytest.approx(first, abs=1e-8)
    assert scanner([['H', (0, 0, 0)], ['H', (0.8, 0, 0)]]) == pytest.approx(first, abs=1e-8)


def test_changed_settings_rerun_the_scf():
    cell = h2_cell()
    dh = KRDH(cell, xc='B2PLYP', kpts=cell.make_kpts([2, 1, 1]), conv_tol=CONV_TOL)
    dh.run_scf()
    dh.xc_dh = parse_dh_xc('PBE0-DH')
    assert dh.kernel() == pytest.approx(run(cell, 'PBE0-DH', dh.kpts).e_tot, abs=1e-9)

    dh.reset()
    dh.run_scf()
    cell.set_geom_('H 0 0 0; H 0.9 0 0')
    assert dh.kernel() == pytest.approx(run(cell, 'PBE0-DH', dh.kpts).e_tot, abs=1e-9)


def test_unsafe_references_are_refused(cell, kpts):
    dh = KRDH(cell, xc='B2PLYP', kpts=kpts, min_gap_ha=10.0)
    with pytest.raises(RuntimeError, match='indirect gap'):
        dh.kernel()
    dh.allow_small_gap = True
    assert dh.kernel() < 0

    mf = scf.addons.smearing_(dft.KRKS(cell, kpts, xc='PBE').density_fit(), sigma=0.3)
    mf.kernel()
    dh = KRDH(cell, xc='PBE, PBE + 0.2*MP2', kpts=kpts)
    dh.mf_s = mf
    with pytest.raises(RuntimeError, match='fractional occupations'):
        dh.kernel()


def scf_reference(cell, kpts, xc, **attributes):
    mf = dft.KRKS(cell, kpts, xc=xc).density_fit()
    mf.conv_tol = CONV_TOL
    for name, value in attributes.items():
        setattr(mf, name, value)
    mf.kernel()
    return mf


def assign(dh, mf):
    dh.stdout, dh.verbose = io.StringIO(), logger.WARN
    dh.mf_s = mf
    dh.kernel()
    return dh.stdout.getvalue()


def test_assigned_reference_is_checked(cell, kpts):
    own = run(cell, 'B2PLYP', kpts)
    xc_scf = own.xc_dh.xc_scf

    dh = KRDH(cell, xc='B2PLYP', kpts=kpts)
    assert 'mf_s has the functional' not in assign(dh, scf_reference(h2_cell(), kpts, xc_scf))
    assert dh.e_tot == pytest.approx(own.e_tot, abs=1e-8)
    mf_pbe = scf_reference(cell, kpts, 'PBE')
    assert 'mf_s has the functional PBE' in assign(dh, mf_pbe)
    assert dh.mf_s is mf_pbe
    assert dh.e_scf == mf_pbe.e_tot
    assert dh.e_tot != pytest.approx(own.e_tot, abs=1e-5)

    refused = [
        (ValueError, 'different cell', scf_reference(h2_cell(a=2.8), kpts, xc_scf)),
        (ValueError, 'other k-points', scf_reference(cell, cell.make_kpts([4, 1, 1]), xc_scf)),
        (RuntimeError, 'did not converge', scf_reference(cell, kpts, xc_scf, max_cycle=1)),
        (TypeError, 'KRHF or KRKS', scf.KUHF(cell, kpts)),
        (TypeError, 'KRHF or KRKS', scf.KROHF(cell, kpts)),
    ]
    for error, match, mf in refused:
        with pytest.raises(error, match=match):
            dh.mf_s = mf


def test_assigned_reference_needs_the_same_time_reversal_symmetry():
    cell = h2_cell()
    reduced = cell.make_kpts([2, 1, 1], time_reversal_symmetry=True)
    other = h2_cell()
    unreduced = libkpts.make_kpts(other, other.make_kpts([2, 1, 1]), time_reversal_symmetry=False)
    mf = scf_reference(other, unreduced, 'PBE')
    dh = KRDH(cell, xc='PBE, PBE + 0.2*MP2', kpts=reduced, conv_tol=CONV_TOL)
    with pytest.raises(ValueError, match='other k-points'):
        dh.mf_s = mf

    dh.run_scf()
    dh.kpts = libkpts.make_kpts(cell, cell.make_kpts([2, 1, 1]), time_reversal_symmetry=False)
    dh.kernel()
    assert dh.mf_s.kpts.time_reversal is False


def test_functional_without_pt2_part_is_reported(cell, kpts):
    xc = DoubleHybridFunctional(xc_scf='PBE', c_os=0.5, c_ss=0.2)
    dh = KRDH(cell, xc=xc, kpts=kpts)
    dh.stdout, dh.verbose = io.StringIO(), logger.WARN
    dh.kernel()
    assert dh.e_pt2 == 0.0
    assert 'has no PT2 part' in dh.stdout.getvalue()


def test_bad_local_backend_options_fail_before_the_scf(cell, kpts):
    pytest.importorskip('pyscf.pbc.lpno')
    refused = [
        (NotImplementedError, 'integer', {'frozen': [0]}),
        (NotImplementedError, 'Gamma-inclusive', {'kpts': cell.make_kpts([3, 1, 1])[[0, 2, 1]]}),
        (ValueError, 'Unknown', {'lpno_kwargs': {'thresh_pn': 1e-8}}),
        (ValueError, 'lo_method', {'lpno_kwargs': {'lo_method': 'boys'}}),
    ]
    for error, match, options in refused:
        dh = KRDH(cell, **{'kpts': kpts, 'pt2_backend': 'kpnomp2', **options})
        with pytest.raises(error, match=match):
            dh.kernel()
        assert dh.mf_s is None


def test_unsupported_inputs_are_refused(cell, kpts):
    with pytest.raises(ValueError, match='momentum conservation'):
        KRDH(cell, kpts=cell.make_kpts([4, 1, 1])[:3]).kernel()
    with pytest.raises(ValueError, match='each k-point once'):
        KRDH(cell, kpts=np.vstack([kpts, kpts[:1]])).kernel()
    with pytest.raises(ValueError, match='negative'):
        KRDH(cell, kpts=kpts, frozen=[-1]).kernel()
    for frozen in (True, [True, False]):
        with pytest.raises(ValueError, match='booleans'):
            KRDH(cell, kpts=kpts, frozen=frozen).kernel()
    with pytest.raises(ValueError, match='kappa'):
        KRDH(cell, kpts=kpts).kappa = -1.0
    with pytest.raises(NotImplementedError, match='closed-shell'):
        KRDH(gto.M(atom='H 0 0 0', a=np.eye(3) * 4, basis='gth-szv', pseudo='gth-pade',
                   spin=1, verbose=0))
    symmetric = h2_cell(space_group_symmetry=True)
    with pytest.raises(NotImplementedError, match='time-reversal'):
        KRDH(symmetric, kpts=symmetric.make_kpts([2, 2, 2], space_group_symmetry=True))
    with pytest.raises(ValueError, match='Unknown double-hybrid'):
        KRDH(cell, xc='SOS-MP2')
    for xc in ('MP2cr1', 'PBE, PBE + 0.2*SR_MP2(0.5)'):
        with pytest.raises(NotImplementedError, match='only MP2 terms'):
            KRDH(cell, xc=xc)


@pytest.mark.parametrize('backend,kappa,thresholds', [
    ('kpnomp2', None, {'thresh_pno': 1e-12, 'thresh_distpair': 1e-12}),
    ('kpnomp2', 1.1, {'thresh_pno': 1e-12, 'thresh_distpair': 1e-12}),
    ('kdosvmp2', None, {'thresh_osv': 1e-12, 'thresh_distpair': 1e-12}),
])
def test_local_backend_recovers_canonical_pt2(cell, backend, kappa, thresholds):
    pytest.importorskip('pyscf.pbc.lpno')
    kpts = cell.make_kpts([3, 1, 1], time_reversal_symmetry=True)
    canonical = run(cell, 'B2PLYP', kpts, kappa=kappa)
    local = run(cell, 'B2PLYP', kpts, kappa=kappa, pt2_backend=backend, lpno_kwargs=thresholds)
    assert local.e_corr_os == pytest.approx(canonical.e_corr_os, abs=1e-6)
    assert local.e_corr_ss == pytest.approx(canonical.e_corr_ss, abs=1e-6)


def test_unsupported_local_backend_options_are_refused(cell, kpts):
    with pytest.raises(NotImplementedError, match='kappa'):
        KRDH(cell, kpts=kpts, pt2_backend='kdosvmp2', kappa=1.1).kernel()
    with pytest.raises(NotImplementedError, match='gdf'):
        KRDH(cell, kpts=kpts, pt2_backend='kpnomp2', df_backend='fft').kernel()
    with pytest.raises(ValueError, match='mo_coeff'):
        KRDH(cell, kpts=kpts, pt2_backend='kpnomp2', lpno_kwargs={'mo_coeff': None})
    with pytest.raises(ValueError, match='pt2_backend'):
        KRDH(cell, kpts=kpts, lpno_kwargs={'thresh_pno': 1e-8})
