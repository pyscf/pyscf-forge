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

'''Selected CI on H2O/STO-3G, compared with the FCI solver of pyscf.fci.'''

from pyscf.fci import direct_spin1

from pyscf import ao2mo, gto, scf
from pyscf.qcsel import kernel, make_rdm1, to_fcivec

# The SCF threshold is 1e-12 because the energy below is compared with FCI in
# the 1e-10 digits; a looser threshold makes that comparison meaningless.
mol = gto.M(atom='O 0 0 0; H 0.757 0.587 0; H -0.757 0.587 0',
            basis='sto-3g', verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
C = mf.mo_coeff
h1e = C.T.dot(mf.get_hcore()).dot(C)
eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])

e_ref, ci_ref = direct_spin1.kernel(h1e, eri, C.shape[1], mol.nelectron)
e, pt2, info = kernel(h1e, eri, C.shape[1], mol.nelectron)
print(f'FCI   energy = {e_ref:.10f}')
print(f'qcsel energy = {e:.10f}  (difference {e - e_ref:.1e}, '
      f'PT2 {pt2:.1e}, |V| = {info["V"]})')

# The kernel does not return the dense CI vector; build it only when needed.
ci = to_fcivec(info['masks'], info['coeffs'], C.shape[1], mol.nelectron)
rdm1 = make_rdm1(ci, C.shape[1], mol.nelectron)
print(f'1-RDM trace = {rdm1.trace():.6f}')
