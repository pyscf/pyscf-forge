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
Multiconfiguration pair-density functional theory (MC-PDFT) on localized active space (LAS)
wave functions: LAS-PDFT.

Ref.
    J. Chem. Theory Comput. 2021, 17, 2843 (doi:10.1021/acs.jctc.1c00067)

The constructors are LASSCFPDFT and LASCIPDFT, also available as LASSCF and LASCI. This module is
part of PySCF-Forge, but pyscf.mcpdft is part of PySCF, so pyscf.mcpdft does not import it. Import
it explicitly:

    from pyscf.mcpdft.laspdft import LASSCFPDFT
    mc = LASSCFPDFT (mf, 'tPBE', (2, 2), (2, 2))

As a side effect, importing this module also adds LASSCF, LASCI, LASSCFPDFT and LASCIPDFT to the
pyscf.mcpdft namespace, next to mcpdft.CASSCF and mcpdft.CASCI. Names that pyscf.mcpdft already
has are left alone. After "from pyscf.mcpdft import laspdft", one can write
mcpdft.LASSCF (mf, 'tPBE', (2, 2), (2, 2)). Without that import, mcpdft.LASSCF does not exist.
(Importing mrh.my_pyscf.mcpdft also imports this module.)
'''

from pyscf.mcscf.addons import StateAverageMCSCFSolver
import numpy as np
from pyscf.mcpdft.otfnal import transfnal, get_transfnal
from pyscf.mcpdft.mcpdft import _get_e_decomp
from pyscf.mcpdft.mcpdft import _PDFT

class _LASPDFT(_PDFT):
    'MC-PDFT energy for a LASSCF wavefunction'

    def get_h2eff(self, mo_coeff=None):
        '''The active-space ERIs (aa|aa). The LAS class's get_h2eff, used during the MC-SCF
        step, returns (pa|aa) instead.'''
        if mo_coeff is None: mo_coeff = self.mo_coeff
        return self.get_h2cas(mo_coeff)

    def multi_state(self, method='Lin'):
        raise NotImplementedError("MS-PDFT not available for the LAS wave functions.")

def _has_lroots (ci):
    '''Whether any fragment has more than one root in any rootspace'''
    if ci is None: return False
    for ci_f in ci:
        for c in (ci_f or []):
            if c is not None and np.asarray (c).ndim > 2 and len (c) > 1:
                return True
    return False

def _get_mcpdft_child_class(mc, _pdft_class=_LASPDFT):
    # The DF classes made by lib.set_class have no docstring of their own
    mc_doc = next ((k.__doc__ for k in mc.__class__.__mro__ if k.__doc__),
                   'No docstring for MC-SCF parent method')

    class PDFT(_pdft_class, mc.__class__):
        __doc__ = mc_doc + '\n\n' + _pdft_class.__doc__
        _mc_class = mc.__class__

        def get_h2eff(self, mo_coeff=None):
            if self._in_mcscf_env:
                return mc.__class__.get_h2eff(self, mo_coeff=mo_coeff)
            else:
                return _pdft_class.get_h2eff(self, mo_coeff=mo_coeff)

        # Have to pass this due to dump_chk, which won't work for LAS.
        def compute_pdft_energy_(self, mo_coeff=None, ci=None, ot=None, otxc=None,
                                 grids_level=None, grids_attr=None, dump_chk=False, **kwargs):
            if _has_lroots (self.ci if ci is None else ci):
                raise NotImplementedError ('LAS-PDFT with more than one root in a fragment '
                                           '(lroots > 1; see e_lexc)')
            e_tot, e_ot, e_states = _pdft_class.compute_pdft_energy_(self, mo_coeff=mo_coeff,
                    ci=ci, ot=ot, otxc=otxc, grids_level=grids_level, grids_attr=grids_attr,
                    dump_chk=False, **kwargs)
            # LAS isn't a StateAverageMCSCFSolver, so the parent treats nroots>1 like multi-root
            # CASCI: per-state energies in e_tot, e_states untouched (still the values from before
            # the MC-SCF step). Like SA-MC-PDFT, store the per-state energies in e_states and
            # their weighted average in e_tot.
            if self.nroots > 1:
                self.e_states = list (e_states)
                self.e_tot = e_tot = np.dot (self.e_states, self.weights)
            return e_tot, e_ot, e_states

        def analyze(self):
            raise NotImplementedError('Analyze function is not yet implemented for LAS-PDFT')

        def get_energy_decomposition(self, **kwargs):
            raise NotImplementedError('EDA is not yet implemented for LAS-PDFT')

        make_one_casdm1s = mc.__class__.state_make_casdm1s
        make_one_casdm2 = mc.__class__.state_make_casdm2

        # TODO: compatibility with MC-PDFT checkpoint dumping
        dump_chk = mc.__class__.dump_chk

        def optimize_mcscf_(self, mo_coeff=None, ci0=None, **kwargs):
            '''Optimize the MC-SCF wave function underlying an MC-PDFT calculation.
            Has the same calling signature as the parent kernel method. '''
            results = _pdft_class.optimize_mcscf_(self, mo_coeff=mo_coeff, ci0=ci0, **kwargs)
            self.fcisolver.nroots = self.nroots
            return results

    return PDFT

def _instantiate(PDFT, mc, ot, **kwargs):
    pdft = PDFT(mc._scf, mc.ncas_sub, mc.nelecas_sub, my_ot=ot, **kwargs)
    _keys = pdft._keys.copy()
    pdft.__dict__.update(mc.__dict__)
    pdft._keys = pdft._keys.union(_keys)
    return pdft

def get_mcpdft_child_class(mc, ot, _pdft_class=_LASPDFT, **kwargs):
    PDFT = _get_mcpdft_child_class(mc, _pdft_class=_pdft_class)
    # Before the MC-SCF step there is only the one guess state. RDM-based LASSCF stores RDMs
    # instead of CI vectors.
    if mc.ci is not None or getattr (mc, 'casdm1frs', None) is not None:
        mc.fcisolver.nroots = mc.nroots
    else:
        mc.fcisolver.nroots = 1
    return _instantiate(PDFT, mc, ot, **kwargs)

def _laspdft (las_class, mc_or_mf_or_mol, ot, ncas_sub=None, nelecas_sub=None, ncore=None,
              spin_sub=None, frozen=None, _get_mcpdft_child_class=None, **kwargs):
    '''Shared body of LASSCFPDFT and LASCIPDFT. _get_mcpdft_child_class defaults to
    get_mcpdft_child_class; a caller can pass its own to build a different child class.'''
    import copy
    from pyscf import gto
    from pyscf.lib import logger
    from pyscf.mcscf.las.lasci import LASCINoSymm
    if _get_mcpdft_child_class is None: _get_mcpdft_child_class = get_mcpdft_child_class
    if isinstance (mc_or_mf_or_mol, LASCINoSymm):
        mc0 = mc1 = mc_or_mf_or_mol
        if frozen is not None:
            if not hasattr (mc1, 'frozen'):
                raise TypeError ('frozen applies only to LASSCF')
            mc1.frozen = frozen
    else:
        mc0 = None
        if isinstance (mc_or_mf_or_mol, gto.Mole) and mc_or_mf_or_mol.symmetry:
            logger.warn (mc_or_mf_or_mol,
                         'Initializing MC-SCF with a symmetry-adapted Mole object may not work!')
        las_kwargs = {'ncore': ncore, 'spin_sub': spin_sub}
        if frozen is not None: las_kwargs['frozen'] = frozen
        mc1 = las_class (mc_or_mf_or_mol, ncas_sub, nelecas_sub, **las_kwargs)
    mc2 = _get_mcpdft_child_class (mc1, ot, **kwargs)
    if mc0 is not None:
        mc2.mo_coeff = mc0.mo_coeff.copy ()
        mc2.ci = copy.deepcopy (mc0.ci)
        mc2.converged = mc0.converged
    return mc2

_CONSTRUCTOR_DOC = '''

    Args:
        mc_or_mf_or_mol : LAS object, SCF object or Mole
            An existing LAS object (whose orbitals and CI vectors are copied), or the mean-field
            reference for a new one
        ot : str or instance of :class:`OTFnal`
            On-top functional, e.g. 'tPBE'

    Kwargs:
        ncas_sub, nelecas_sub : sequences
            Fragment active spaces, as for pyscf.mcscf.las.LASSCF; taken from mc_or_mf_or_mol if
            it is a LAS object
        ncore, spin_sub, frozen :
            Passed to the LAS constructor (frozen is set on an existing LAS object). frozen
            applies only to LASSCF.
        Others are passed to the LAS-PDFT class.
    '''

def LASSCFPDFT (mc_or_mf_or_mol, ot, ncas_sub=None, nelecas_sub=None, **kwargs):
    from pyscf.mcscf import las
    if ncas_sub is None: ncas_sub = getattr (mc_or_mf_or_mol, 'ncas_sub', None)
    if nelecas_sub is None: nelecas_sub = getattr (mc_or_mf_or_mol, 'nelecas_sub', None)
    return _laspdft (las.LASSCF, mc_or_mf_or_mol, ot, ncas_sub, nelecas_sub, **kwargs)
LASSCFPDFT.__doc__ = 'LAS-PDFT on a LASSCF wave function.' + _CONSTRUCTOR_DOC

def LASCIPDFT (mc_or_mf_or_mol, ot, ncas_sub=None, nelecas_sub=None, **kwargs):
    from pyscf.mcscf import las
    if ncas_sub is None: ncas_sub = getattr (mc_or_mf_or_mol, 'ncas_sub', None)
    if nelecas_sub is None: nelecas_sub = getattr (mc_or_mf_or_mol, 'nelecas_sub', None)
    return _laspdft (las.LASCI, mc_or_mf_or_mol, ot, ncas_sub, nelecas_sub, **kwargs)
LASCIPDFT.__doc__ = 'LAS-PDFT on a LASCI wave function.' + _CONSTRUCTOR_DOC

LASSCF = LASSCFPDFT
LASCI = LASCIPDFT

# Importing this module also adds the constructors to the pyscf.mcpdft namespace, next to
# mcpdft.CASSCF and mcpdft.CASCI, so that after "from pyscf.mcpdft import laspdft" one can write
# mcpdft.LASSCF (...). Names that pyscf.mcpdft already has are left alone.
def _add_to_mcpdft_namespace ():
    from pyscf import mcpdft
    for name in ('LASSCFPDFT', 'LASCIPDFT', 'LASSCF', 'LASCI'):
        if not hasattr (mcpdft, name):
            setattr (mcpdft, name, globals ()[name])
_add_to_mcpdft_namespace ()
