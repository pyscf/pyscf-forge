#!/usr/bin/env python
from pyscf import gto, scf
from pyscf.gvb import GVB

mol = gto.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3',
            basis='6-31g', verbose=4)
mf = scf.RHF(mol).run()

mc = GVB(mf, ncore=0, npair=2).density_fit()
mc.verbose = 4
e_tot = mc.kernel()

print('DF-GVB energy = %.12f' % e_tot)
print('natural occupations =', mc.mo_occ[:4])
print('pair coefficients =\n', mc.ci)
