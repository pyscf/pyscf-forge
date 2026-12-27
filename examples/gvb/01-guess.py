#!/usr/bin/env python
from pyscf import gto, scf
from pyscf.gvb import GVB

mol = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
            basis='sto-3g', verbose=4)

# RHF reference: init_guess='auto' (alias 'loc') uses the RHF-based guess.
rhf = scf.RHF(mol).run()
mc_rhf = GVB(rhf, npair=2)
mc_rhf.verbose = 4
mc_rhf.run()
print('RHF guess scheme =', mc_rhf.guess_info['scheme'])
print('RHF-guess GVB energy = %.12f' % mc_rhf.e_tot)

# UHF reference: init_guess='auto' (alias 'loc') uses the UNO guess.
uhf = scf.UHF(mol).run()
mc_uno = GVB(uhf, npair=2)
mc_uno.verbose = 4
mc_uno.run()
print('UHF/UNO guess scheme =', mc_uno.guess_info['scheme'])
print('UNO-guess GVB energy = %.12f' % mc_uno.e_tot)
