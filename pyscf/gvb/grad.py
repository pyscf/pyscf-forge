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

"""Analytical nuclear gradients for molecular GVB-PP and high-spin ROGVB-PP.

At a stationary point with all orbitals optimized, the orbital and pair-CI
response terms vanish. The overlap derivative couples to the symmetric
part of the orbital Lagrangian. The underlying SCF object supplies the
one-electron and nuclear terms, including ECP, spin-free X2C and QM/MM.
The GVB integral engine supplies the two-electron derivatives and, for
density fitting, the auxiliary basis response.
"""

import numpy as np

from pyscf import lib
from pyscf.grad import rhf as grhf
from pyscf.lib import logger


def grad_elec(gvb_grad, mo_coeff=None, ci=None, atmlst=None):
    """Electronic contribution to analytical GVB / GVB-PP nuclear gradients."""
    gvb = gvb_grad.base
    mol = gvb_grad.mol
    log = logger.new_logger(gvb_grad)

    if int(gvb.frozen) > 0:
        raise NotImplementedError(
            "Analytical GVB nuclear gradients require fully optimized "
            f"orbitals (frozen=0), got frozen={gvb.frozen}."
        )

    if mo_coeff is None:
        mo_coeff = gvb.mo_coeff
    if ci is None:
        ci = gvb.ci
    if mo_coeff is None or (gvb.npair and ci is None):
        raise RuntimeError("Run the GVB solver before evaluating nuclear gradients.")

    mf_grad = gvb_grad._get_1e_grad_obj()
    hcore_deriv = mf_grad.hcore_generator(mol)
    s1 = mf_grad.get_ovlp(mol)

    # Rebuild the orbital Lagrangian in the final MO order, keeping the
    # pair coefficients fixed even when the solver has sorted the pairs.
    h1e = gvb.get_hcore()
    eris_obj = gvb.ao2mo(mo_coeff, h1e)
    _, ci, _, _ = gvb.evaluate(mo_coeff, h1e, ci=ci, eris=eris_obj, optimize_ci=False)
    w_mat = eris_obj.w_mat
    del eris_obj

    f_occ, a_mat, b_mat = gvb.get_couplings(ci)
    w_sym = 0.5 * (w_mat + w_mat.T)
    dm_shells = gvb.make_shell_rdm1(mo_coeff)
    dm_tot = np.einsum("s,suv->uv", 2.0 * f_occ, dm_shells)
    dme0 = 2.0 * (mo_coeff @ w_sym @ mo_coeff.T)

    if mol._pseudo:
        from pyscf.gto.pp_int import vpploc_nuc_grad, vppnl_nuc_grad

        de = vpploc_nuc_grad(mol, dm_tot) + vppnl_nuc_grad(mol, dm_tot)
    else:
        de = np.zeros((mol.natm, 3), dtype=float)

    t0 = (logger.process_clock(), logger.perf_counter())
    vj1, vk1, de_aux = gvb._eri_engine().get_jk_deriv(
        gvb_grad, dm_shells, mo_coeff, a_mat, b_mat
    )
    log.timer("GVB gradients of 2e part", *t0)

    if atmlst is None:
        atmlst = range(mol.natm)
    else:
        atmlst = list(atmlst)
        de = de[atmlst]

    # Contract the shell couplings into the densities once for all atoms.
    dm_j = np.tensordot(a_mat, dm_shells, axes=([0], [0]))
    dm_k = np.tensordot(b_mat, dm_shells, axes=([0], [0]))

    aoslices = mol.aoslice_by_atom()
    for k, ia in enumerate(atmlst):
        p0, p1 = aoslices[ia, 2:]
        h1ao = hcore_deriv(ia)
        de[k] += np.einsum("xij,ij->x", h1ao, dm_tot)
        de[k] += 4.0 * np.einsum("sxij,sij->x", vj1[:, :, p0:p1], dm_j[:, p0:p1])
        de[k] += 4.0 * np.einsum("sxij,sij->x", vk1[:, :, p0:p1], dm_k[:, p0:p1])
        de[k] -= 2.0 * np.einsum("xij,ij->x", s1[:, p0:p1], dme0[p0:p1])
        if de_aux is not None:
            de[k] += de_aux[ia]

    return de


class Gradients(grhf.GradientsBase):
    """Analytical nuclear gradients for exact and density-fitted GVB / GVB-PP."""

    _keys = {'auxbasis_response'}
    auxbasis_response = True

    def __init__(self, gvb):
        super().__init__(gvb)
        self.max_memory = gvb.max_memory

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        if self.base.with_df is not None:
            logger.new_logger(self, verbose).info("auxbasis_response = %s", self.auxbasis_response)
        return self

    def _get_1e_grad_obj(self):
        """Return reference SCF gradient object with QM/MM decoration preserved."""
        mf = self.base._scf
        mf_grad = mf.nuc_grad_method()
        from pyscf import qmmm

        if isinstance(mf, qmmm.QMMM) and not isinstance(mf_grad, qmmm.QMMMGrad):
            mf_grad = qmmm.itrf.qmmm_grad_for_scf(mf_grad)
        return mf_grad

    def grad_nuc(self, mol=None, atmlst=None):
        if mol is None:
            mol = self.mol
        mf_grad = self._get_1e_grad_obj()
        return mf_grad.grad_nuc(mol, atmlst=atmlst)

    grad_elec = grad_elec

    def kernel(self, mo_coeff=None, ci=None, atmlst=None):
        """Return the total gradient in Eh/Bohr for the selected atoms."""
        cput0 = (logger.process_clock(), logger.perf_counter())
        if self.verbose >= logger.INFO:
            self.dump_flags()
        if atmlst is not None:
            self.atmlst = list(atmlst)

        de_elec = self.grad_elec(mo_coeff, ci, self.atmlst)
        self.de = de_elec + self.grad_nuc(atmlst=self.atmlst)
        logger.timer(self, "GVB nuclear gradients", *cput0)
        self._finalize()
        return self.de

    grad = lib.alias(kernel, alias_name='grad')


__all__ = ["Gradients", "grad_elec"]
