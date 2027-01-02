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
#          Junjie Yang <yangjunjie0320@gmail.com>

"""Analytical nuclear gradients of closed-shell and high-spin GVB-PP."""

import numpy as np
import pytest

from pyscf import gto, qmmm, scf
from pyscf.gvb import GVB, GVBPP

WATER = 'O 0 0 0; H 0 0.8 0.6; H 0 -0.8 0.6'


def _check_gradient(mc, step=1e-4):
    """Compare the gradient with central differences of reoptimized GVB energies."""
    mc.conv_tol = 1e-12
    mc.conv_tol_grad = 1e-8
    mc.kernel()
    assert mc.converged
    analytical = mc.nuc_grad_method().kernel()

    scan = mc.as_scanner()
    coords = mc.mol.atom_coords(unit='Bohr')
    numerical = np.empty_like(coords)
    for index in np.ndindex(coords.shape):
        energies = []
        for displacement in (step, -step):
            displaced = coords.copy()
            displaced[index] += displacement
            mol = mc.mol.set_geom_(displaced, unit='Bohr', inplace=False)
            # Use the same reference orbitals for both displacements.
            energies.append(scan(mol, mo_coeff=mc.mo_coeff))
            assert scan.converged
        numerical[index] = (energies[0] - energies[1]) / (2 * step)

    np.testing.assert_allclose(analytical, numerical, atol=1e-6, rtol=0)
    return numerical


@pytest.mark.parametrize('atom, spin, use_df', [
    ('O 0 0 0; H 0 0.85 0.65; H 0 -0.85 0.65', 0, False),
    ('O 0 0 0; H 0 0.85 0.65; H 0 -0.85 0.65', 0, True),
    ('O 0 0 0; H 0 0 1.25', 1, False),
    ('O 0 0 0; H 0 0 1.25', 1, True),
    ('O 0 0 0; O 0 0 1.45', 2, False),
])
def test_exact_and_df_gradients(atom, spin, use_df):
    mol = gto.M(atom=atom, basis='6-31g', spin=spin, verbose=0)
    mf = scf.ROHF(mol) if spin else scf.RHF(mol)
    if use_df:
        mf = mf.density_fit()
    _check_gradient(GVB(mf.run(conv_tol=1e-12), npair=2))


def test_ecp_gradient():
    mol = gto.M(atom='I 0 0 0; H 0 0 1.65', basis='def2-svp', ecp={'I': 'def2-svp'}, verbose=0)
    assert mol.has_ecp()
    _check_gradient(GVB(scf.RHF(mol).run(conv_tol=1e-12), npair=1, init_guess='canonical'))


@pytest.mark.parametrize('order', ['exact', 'df_then_qmmm', 'qmmm_then_df', 'gvb_density_fit'])
def test_qmmm_gradient(order):
    if order == 'exact':
        atom, npair = WATER, 2
        coords = np.array([[2.5, 0.0, 0.0], [-2.0, 1.5, 0.5]])
        charges = np.array([0.5, -0.5])
    else:
        atom, npair = 'H 0 0 0; H 0 0 0.85', 1
        coords = np.array([[0.0, 0.0, 2.5], [1.5, 0.5, -1.2]])
        charges = np.array([0.8, -0.4])
    mol = gto.M(atom=atom, basis='6-31g', verbose=0)
    mf = scf.RHF(mol)
    if order == 'df_then_qmmm':
        mf = mf.density_fit()
    mf = qmmm.mm_charge(mf, coords, charges, unit='Ang')
    if order == 'qmmm_then_df':
        mf = mf.density_fit()
    mc = GVB(mf.run(conv_tol=1e-12), npair=npair, init_guess='canonical' if npair == 1 else 'auto')
    if order == 'gvb_density_fit':
        mc = mc.density_fit()
    numerical = _check_gradient(mc)
    # The off-axis charge breaks the cylindrical symmetry of H2.
    if npair == 1:
        assert np.linalg.norm(numerical[:, :2]) > 1e-3


@pytest.mark.parametrize('order', ['exact', 'df_then_x2c', 'x2c_then_df', 'gvb_density_fit'])
def test_x2c_gradient(order):
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol)
    if order == 'df_then_x2c':
        mf = mf.density_fit()
    mf = mf.x2c1e()
    if order == 'x2c_then_df':
        mf = mf.density_fit()
    mc = GVB(mf.run(conv_tol=1e-12), npair=2)
    if order == 'gvb_density_fit':
        mc = mc.density_fit()
    _check_gradient(mc)


def test_frozen_orbitals_rejected():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mc = GVB(scf.RHF(mol).run(), npair=2, frozen=1).run()
    with pytest.raises(NotImplementedError, match='frozen'):
        mc.nuc_grad_method().kernel()


def test_pair_coefficients_required():
    mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
    mc = GVB(scf.RHF(mol).run(), npair=1)
    with pytest.raises(RuntimeError, match='Run the GVB solver'):
        mc.nuc_grad_method().kernel()


@pytest.mark.parametrize('use_df', [False, True])
def test_zero_pairs_matches_rhf(use_df):
    mol = gto.M(atom='H 0 0 0; H 0 0 1.25', basis='6-31g', verbose=0)
    mf = scf.RHF(mol)
    if use_df:
        mf = mf.density_fit()
    mf.run(conv_tol=1e-12)
    mc = GVB(mf, npair=0).run()
    np.testing.assert_allclose(mc.nuc_grad_method().kernel(), mf.nuc_grad_method().kernel(),
                               atol=1e-8, rtol=0)


@pytest.mark.parametrize('use_df', [False, True])
def test_gradient_scanner_and_atom_subset(use_df):
    def build(distance):
        mol = gto.M(atom=f'H 0 0 0; H 0 0 {distance}', basis='6-31g', verbose=0)
        mf = scf.RHF(mol)
        if use_df:
            mf = mf.density_fit()
        mc = GVBPP(mf.run(conv_tol=1e-12), npair=1, init_guess='canonical')
        mc.run(conv_tol=1e-12, conv_tol_grad=1e-8)
        assert mc.converged
        return mc

    scanner = build(0.74).nuc_grad_method().as_scanner()
    ref = build(1.10)
    energy, grad = scanner(ref.mol)
    assert scanner.converged
    np.testing.assert_allclose(energy, ref.e_tot, atol=1e-9, rtol=0)
    np.testing.assert_allclose(grad, ref.nuc_grad_method().kernel(), atol=1e-7, rtol=0)
    subset = ref.Gradients().grad(atmlst=(1,))
    np.testing.assert_allclose(subset, grad[[1]], atol=1e-7, rtol=0)
