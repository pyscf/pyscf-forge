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

'''
Localized active space (LAS) methods: LASCI and LASSCF

The active space is divided into fragments, and each state is a product of one CI vector per
fragment. LASSCF optimizes these CI vectors and the orbitals. LASCI optimizes the CI vectors for
fixed orbitals, which is LASSCF with every orbital frozen.

Ref.
    LASSCF: J. Chem. Theory Comput. 2020, 16, 4923 (doi:10.1021/acs.jctc.0c00222), where it is
    called vLASSCF
    See also:
    J. Chem. Theory Comput. 2019, 15, 972 (doi:10.1021/acs.jctc.8b01009)
    J. Phys. Chem. Lett. 2019, 10, 5507 (doi:10.1021/acs.jpclett.9b02077)
    J. Chem. Phys. 2024, 161, 014106 (doi:10.1063/5.0215697)

Modules:
    lasci : LASCI, and the base class of all of the LAS classes
    lasscf : LASSCF
    lasscf_rdm : LASSCF with fragment solvers that return RDMs instead of CI vectors
    localize : localize_init_guess, the initial guess of localized fragment orbitals
    addons, productstate, las_ao2mo, chkfile : helpers

LAS-PDFT is in pyscf.mcpdft.laspdft, and LASSCF nuclear gradients are in pyscf.grad.lasscf.
'''

class _DFLASCI: # Tag
    _keys = {'with_df'}

# The constructors import their modules when called, because those modules import _DFLASCI from
# this package.

_ARGS_DOC = '''

    Args:
        mf_or_mol : SCF object or Mole
            Mean-field reference. A Mole is wrapped in an RHF object that is not run.
        ncas_sub : sequence of int
            Number of active orbitals in each fragment
        nelecas_sub : sequence of int or of (int, int)
            Number of active electrons in each fragment, total or (alpha, beta)

    Kwargs:
        Passed to the class, e.g. spin_sub (spin multiplicity of each fragment), wfnsym_sub,
        ncore, and for LASSCF only, frozen (orbitals) and frozen_ci (fragments)

    Returns:
        The class with point-group symmetry if mf_or_mol.mol.symmetry is set, and with density
        fitting if the SCF object has with_df.
    '''

def LASCI (mf_or_mol, ncas_sub, nelecas_sub, **kwargs):
    from pyscf.mcscf.las import lasci
    return lasci.LASCI (mf_or_mol, ncas_sub, nelecas_sub, **kwargs)
LASCI.__doc__ = ('''Localized active space CI: optimize the CI vectors of each fragment for
    fixed orbitals.''' + _ARGS_DOC)

def LASSCF (mf_or_mol, ncas_sub, nelecas_sub, **kwargs):
    from pyscf.mcscf.las import lasscf
    return lasscf.LASSCF (mf_or_mol, ncas_sub, nelecas_sub, **kwargs)
LASSCF.__doc__ = ('''Localized active space self-consistent field: optimize the CI vectors of
    each fragment and the orbitals.''' + _ARGS_DOC)
