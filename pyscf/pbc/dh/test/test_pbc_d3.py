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

"""D3 dispersion of periodic cells through KRDH."""
import importlib.util

import numpy as np
import pytest

from pyscf.pbc import gto
from pyscf.pbc.dh import KRDH, DoubleHybridFunctional

needs_dftd3 = pytest.mark.skipif(
    importlib.util.find_spec('dftd3') is None, reason='needs the optional dftd3 package')


def make_cell(atom='He 0 0 0; He 0 0 2', a=4.0, basis='gth-szv', **kwargs):
    return gto.M(atom=atom, a=np.eye(3) * a, basis=basis, pseudo='gth-pade', verbose=0,
                 **kwargs)


def dispersion_energy(cell, xc='B2PLYP-D3BJ'):
    return KRDH(cell, xc=xc).energy_dispersion()


@needs_dftd3
def test_dispersion_is_added_to_total_energy():
    cell = make_cell(basis='gth-dzvp')
    plain = KRDH(cell, xc='B2PLYP', conv_tol=1e-10)
    plain.kernel()
    for xc in ('B2PLYP-D3BJ', 'B2PLYP-D3(BJ)'):
        d3 = KRDH(cell, xc=xc, conv_tol=1e-10)
        d3.kernel()
        assert d3.e_disp < 0
        assert d3.e_tot == pytest.approx(plain.e_tot + d3.e_disp, abs=1e-9)


@needs_dftd3
def test_energy_per_cell_is_extensive():
    chain = 'He 0 0 0; He 0 0 4; He 0 4 0; He 0 4 4; He 4 0 0; He 4 0 4; He 4 4 0; He 4 4 4'
    assert dispersion_energy(make_cell(chain, a=8.0)) == pytest.approx(
        8 * dispersion_energy(make_cell('He 0 0 0')), rel=1e-6)


@needs_dftd3
def test_pseudopotential_uses_true_atomic_number():
    diamond = {'atom': 'C 0 0 0; C 0.8925 0.8925 0.8925', 'a': 3.57}
    all_electron = gto.M(atom=diamond['atom'], a=np.eye(3) * 3.57, basis='sto-3g', verbose=0)
    assert dispersion_energy(make_cell(**diamond)) == pytest.approx(
        dispersion_energy(all_electron), abs=1e-14)


@needs_dftd3
def test_ghost_atom_does_not_contribute():
    cell = gto.M(atom='He 0 0 0; ghost-He 0 0 2', a=np.eye(3) * 4,
                 basis={'He': 'gth-szv', 'ghost-He': 'gth-szv'}, pseudo={'He': 'gth-pade'},
                 verbose=0)
    assert dispersion_energy(cell) == pytest.approx(
        dispersion_energy(make_cell('He 0 0 0')), abs=1e-14)


@needs_dftd3
def test_zero_and_two_dimensional_cells():
    pair = 'He 0 0 0; He 0 0 3'
    isolated = dispersion_energy(make_cell(pair, a=60.0))
    assert dispersion_energy(make_cell(pair, a=10.0, dimension=0)) == pytest.approx(
        isolated, rel=1e-3)
    assert dispersion_energy(make_cell('He 0 0 0', a=10.0, dimension=0)) == 0.0

    layer = make_cell('He 0 0 0', dimension=2)
    thick = gto.M(atom='He 0 0 0', a=np.diag([4.0, 4.0, 60.0]), basis='gth-szv',
                  pseudo='gth-pade', verbose=0)
    assert dispersion_energy(layer) == pytest.approx(dispersion_energy(thick), rel=1e-3)


@needs_dftd3
def test_explicit_parameters_match_database_entry():
    params = {'s6': 0.64, 'a1': 0.3065, 's8': 0.9147, 'a2': 5.0570}
    custom = DoubleHybridFunctional(
        xc_scf='HF', dispersion={'method': 'd3bj', 'params': params})
    assert dispersion_energy(make_cell(), custom) == pytest.approx(
        dispersion_energy(make_cell()), rel=1e-10)


@pytest.mark.skipif(importlib.util.find_spec('dftd3') is not None, reason='dftd3 is installed')
def test_missing_dftd3_is_reported_before_the_scf():
    dh = KRDH(make_cell(), xc='B2PLYP-D3BJ')
    with pytest.raises(ImportError, match='dftd3'):
        dh.kernel()
    assert dh.mf_s is None


def test_custom_correction_and_unsupported_d4():
    cell = make_cell()
    dh = KRDH(cell, xc='B2PLYP-D4', dispersion_correction=lambda cell, xc: -0.5 * cell.natm)
    assert dh.energy_dispersion() == -1.0
    with pytest.raises(NotImplementedError, match='d4'):
        KRDH(cell, xc='B2PLYP-D4').kernel()


def test_ambiguous_dispersion_in_code_strings_is_refused():
    code = '0.5*HF + 0.5*PBE, 0.8*PBE + 0.2*MP2 + DFTD3(BJ'
    with pytest.raises(NotImplementedError, match='D3 and D4'):
        KRDH(make_cell(), xc=code + ', XC=PBE) + DFTD4(XC=PBE)')
    with pytest.raises(ValueError, match='XC=PBE'):
        KRDH(make_cell(), xc=('PBE', code + ')'))
