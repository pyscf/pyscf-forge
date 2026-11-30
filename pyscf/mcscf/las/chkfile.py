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

import h5py
from pyscf.lib.chkfile import load
from pyscf.lib.chkfile import load_mol, save_mol

KEYS_CONFIG_LASSCF = ['ncas', 'nelecas', 'ncore', 'ncas_sub', 'nelecas_sub']
KEYS_SACONSTR_LASSCF = ['weights', 'charges', 'spins', 'smults', 'wfnsyms']
KEYS_RESULTS_LASSCF = ['e_states', 'states_converged', 'e_tot', 'mo_coeff']
# Ragged data, saved as nested groups with keys '0', '1', ...: {key: nesting depth}. The CI vectors
# are indexed by fragment, then by root.
KEYS_RAGGED_LASSCF = {'ci': 2}

def load_las_(mc, chkfile=None, method_key='las',
              keys_config=KEYS_CONFIG_LASSCF,
              keys_saconstr=KEYS_SACONSTR_LASSCF,
              keys_results=KEYS_RESULTS_LASSCF,
              keys_ragged=KEYS_RAGGED_LASSCF):
    if chkfile is None: chkfile = mc.chkfile
    if chkfile is None: raise RuntimeError ('chkfile not specified')
    data = load (chkfile, method_key)
    if data is None: raise KeyError ('{} record not in chkfile'.format (method_key.upper()))

    mc = _load_las_1_(mc, data,
                      keys_config=keys_config,
                      keys_saconstr=keys_saconstr,
                      keys_results=keys_results)
    for key, depth in keys_ragged.items ():
        if key in data:
            setattr (mc, key, _load_ragged (data[key], depth))
    return mc

def _load_las_1_(mc, data,
                 keys_config=KEYS_CONFIG_LASSCF,
                 keys_saconstr=KEYS_SACONSTR_LASSCF,
                 keys_results=KEYS_RESULTS_LASSCF):
    # conditionals for backwards compatibility with older chkfiles that
    # only stored mo_coeff and ci
    for key in keys_config:
        if key in data:
            setattr (mc, key, data[key])
    # this needs to happen before some of the results attributes
    # keys_saconstr=[] skips state_average_ entirely
    if len (keys_saconstr) and all ([key in data for key in keys_saconstr]):
        sakwargs = {key: data[key] for key in keys_saconstr}
        try:
            mc.state_average_(**sakwargs)
        except AttributeError:
            las = mc._las.state_average (**sakwargs)
            mc.fciboxes = las.fciboxes
            for fcibox, norb, ne in zip (mc.fciboxes, mc.ncas_sub, mc.nelecas_sub):
                for solver in fcibox.fcisolvers:
                    solver.norb = norb
                    solver.nelec = fcibox._get_nelec (solver, ne)
                    solver.check_transformer_cache ()
            mc.nroots=las.nroots
            mc.weights=las.weights
    for key in keys_results:
        if key in data:
            setattr (mc, key, data[key])
    if 'frags_orbs' in data: mc.frags_orbs = data['frags_orbs']
    # special handling for ragged frags_orbs
    if 'frags_orbs' in data:
        mc.frags_orbs = []
        frags_orbs = data['frags_orbs']
        for i in range (mc.nfrags):
            mc.frags_orbs.append (list (frags_orbs[str(i)]))
    # if mo_coeff has tagged orbsym, save it, in case someone decides
    # to change PySCF symmetry convention again
    if 'mo_coeff_orbsym' in data:
        from pyscf.lib import tag_array
        mc.mo_coeff = tag_array (mc.mo_coeff, orbsym=data['mo_coeff_orbsym'])
    return mc

def _load_ragged (data, depth):
    '''Nested lists, `depth` deep, from the nested dicts that _dump_ragged_ writes'''
    if depth == 0: return data
    return [_load_ragged (data[str(i)], depth-1) for i in range (len (data))]

def dump_las (mc, chkfile=None, method_key='las', mo_coeff=None, ci=None,
              overwrite_mol=True, keys_config=KEYS_CONFIG_LASSCF,
              keys_saconstr=KEYS_SACONSTR_LASSCF,
              keys_results=KEYS_RESULTS_LASSCF,
              keys_ragged=KEYS_RAGGED_LASSCF,
              **kwargs):
    if chkfile is None: chkfile = mc.chkfile
    if not chkfile: return mc
    if mo_coeff is None: mo_coeff = mc.mo_coeff
    kwargs['mo_coeff'] = mo_coeff
    if ci is None: ci = mc.ci
    kwargs['ci'] = ci

    data = _dump_las_get_data (mc, keys_config, keys_saconstr, keys_results, **kwargs)
    with h5py.File (chkfile, 'a') as fh5:
        chkdata = _dump_las_get_chkdata (mc, fh5, overwrite_mol, method_key)
        _dump_las_1_(mc, chkdata, data, mo_coeff)
        for key, depth in keys_ragged.items ():
            val = kwargs.get (key, getattr (mc, key, None))
            # e.g., no CI vectors before the first kernel
            if val is not None: _dump_ragged_(chkdata, key, val, depth)
    return mc

def _dump_las_get_data (mc, keys_config, keys_saconstr, keys_results, **kwargs):
    keys = keys_config + keys_results
    data = {key: kwargs.get (key, getattr (mc, key)) for key in keys}
    from pyscf.mcscf.las.lasci import get_space_info
    data_saconstr = get_space_info (mc)
    data_saconstr = [mc.weights,] + list (data_saconstr)
    for key, val in zip (keys_saconstr, data_saconstr):
        data[key] = kwargs.get (key, val)
    return data

def _dump_las_get_chkdata (mc, fh5, overwrite_mol, method_key):
    if 'mol' not in fh5:
        fh5['mol'] = mc.mol.dumps()
    elif overwrite_mol:
        del (fh5['mol'])
        fh5['mol'] = mc.mol.dumps()
    if method_key in fh5:
        del (fh5[method_key])
    chkdata = fh5.create_group (method_key)
    return chkdata

def _dump_las_1_(mc, chkdata, data, mo_coeff):
    for key, val in data.items (): chkdata[key] = val
    # special handling for ragged frags_orbs
    if getattr (mc, 'frags_orbs', None) is not None:
        chkdata_frags_orbs = chkdata.create_group ('frags_orbs')
        for i, frag_orbs in enumerate (mc.frags_orbs):
            chkdata_frags_orbs[str(i)] = frag_orbs
    # if mo_coeff has tagged orbsym, save it, in case someone decides
    # to change PySCF symmetry convention again
    if getattr (mo_coeff, 'orbsym', None) is not None:
        chkdata['mo_coeff_orbsym'] = mo_coeff.orbsym

def _dump_ragged_(group, key, val, depth):
    '''Save val, nested lists `depth` deep whose elements may differ in shape, as nested groups
    with keys '0', '1', ...'''
    if depth == 0:
        group[key] = val
        return
    subgroup = group.create_group (key)
    for i, v in enumerate (val):
        _dump_ragged_(subgroup, str(i), v, depth-1)

if __name__=='__main__':
    from pyscf import gto, scf, mcscf
    from pyscf.mcscf.las.lasscf import LASSCF
    xyz='''Li 0 0 0,
           H 2 0 0,
           Li 10 0 0,
           H 12 0 0'''
    mol = gto.M (atom=xyz, basis='6-31g', symmetry=False, output='chkfile.log')
    mf = scf.RHF (mol).run ()
    las = LASSCF (mf, (2,2), (2,2))
    mc = mcscf.CASSCF (mf, 4, 4).run ()
    mo = las.localize_init_guess (([0,1],[2,3]), mc.mo_coeff, freeze_cas_spaces=True)
    las.kernel (mo)
    dump_las (las, chkfile='chkfile.chk')
    load_las_(las, 'chkfile.chk')
