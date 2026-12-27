#!/usr/bin/env python
from pyscf import gto, scf
from pyscf.gvb import GVB

mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='cc-pvdz', verbose=4)
mf = scf.RHF(mol).run()

mc = GVB(mf, ncore=0, npair=1)
mc.verbose = 4
e_tot = mc.kernel()

print('GVB energy = %.12f' % e_tot)
print('natural occupations =', mc.mo_occ[:2])
print('pair coefficients =', mc.ci[0])
