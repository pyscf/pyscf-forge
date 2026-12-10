#!/usr/bin/env python

'''
Save a LASSCF calculation to a chkfile, and load it again, e.g. to restart it.

LASSCF writes to mc.chkfile (by default, the chkfile of the SCF object) at the end of the kernel
and also after every macrocycle. The molecule is stored under /mol, and everything else under the
group /las:

    Configuration:
        ncas, nelecas, ncore     : as in CASSCF
        ncas_sub, nelecas_sub    : the active orbitals and electrons of each fragment
    State list (one row per state, one column per fragment, as set by state_average_):
        weights                  : shape (nroots,)
        charges, spins, smults, wfnsyms : shape (nroots, nfrags)
    Results:
        e_tot                    : weighted average of e_states
        e_states                 : shape (nroots,)
        states_converged         : shape (nroots,); mc.converged is all (states_converged)
        mo_coeff                 : shape (nao, nmo)
        mo_coeff_orbsym          : only if mo_coeff carries orbsym (point-group symmetry)
        ci/<ifrag>/<iroot>       : the CI vector of fragment ifrag in state iroot
        frags_orbs/<ifrag>       : only if mc.frags_orbs has been set by the user

load_chk_ reads all of these back into a LAS object, calling state_average_ with the stored state
list. The following attributes are NOT stored, and keep the values of a newly-created object
after load_chk_ until the next kernel call:
    e_cas, mo_energy         : None
    e_lexc                   : zeros (local excitation energies; only meaningful for LASCI with
                               lroots > 1)
    frozen, conv_tol_grad, max_cycle_macro, ... : any input settings other than those listed
                               above, which must be set again by hand

After a macrocycle (i.e., if the calculation is interrupted), mo_coeff and ci are those of that
macrocycle, but e_tot, e_states and states_converged are left over from before the kernel call.
Calling kernel after load_chk_ updates all of them.
'''

from pyscf import gto, scf, lib
from pyscf.mcscf import las

# C2H6N4: two H-N=N- groups joined by a CH2-CH2 bridge, with both N=N bonds stretched by 0.3
# Angstrom so that the N=N pi and pi* orbitals are the frontier orbitals of the RHF calculation
mol = gto.M (atom='''H -0.145525  2.756831  1.397652
                     N  0.586282  2.907265  0.655805
                     N  0.586282  1.768962 -0.376701
                     C -0.376894  0.666619 -0.222182
                     H -0.986448  0.788749  0.689250
                     H -1.039496  0.688384 -1.095107
                     C  0.376894 -0.666619 -0.222182
                     H  0.986448 -0.788749  0.689250
                     H  1.039496 -0.688384 -1.095107
                     N -0.586282 -1.768962 -0.376701
                     N -0.586282 -2.907265  0.655805
                     H  0.145525 -2.756831  1.397652''',
             basis='6-31g', verbose=4, output='13-load_chkfile.log')
mf = scf.RHF (mol).run ()

mc = las.LASSCF (mf, (2, 2), (2, 2))
mc.chkfile = '13-load_chkfile.chk'
mo0 = mc.localize_init_guess (([0, 1, 2], [9, 10, 11]), mf.mo_coeff)
mc.kernel (mo0)
print ('E(LASSCF) =', mc.e_tot)

# Later, e.g. in another script: rebuild the molecule from the chkfile, and load the LASSCF
# results into a new LAS object. The SCF calculation does not need to be repeated: passing a Mole
# instead of an SCF object wraps it in an RHF object that is not run.
mol = lib.chkfile.load_mol ('13-load_chkfile.chk')
mol.verbose = 4
mol.output = '13-load_chkfile_loaded.log'
mol.build ()
mc = las.LASSCF (mol, (2, 2), (2, 2))
mc.load_chk_ (chkfile='13-load_chkfile.chk')
print ('E(LASSCF) from the chkfile =', mc.e_tot)

# The loaded orbitals and CI vectors are used as the initial guess for a new kernel call, which
# converges immediately. The same works for restarting a calculation that did not converge.
mc.kernel ()
print ('E(LASSCF) restarted from the chkfile =', mc.e_tot)
