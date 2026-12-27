#!/usr/bin/env python
from pyscf import gto, scf
from pyscf.gvb import GVB

mol = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='6-31g', spin=1, verbose=4)
mf = scf.ROHF(mol).run()

mc = GVB(mf, ncore=2, npair=2, nopen=1).density_fit()
mc.verbose = 4
e_tot = mc.kernel()

print('OH open-shell GVB energy = %.12f' % e_tot)
print('natural occupations =', mc.mo_occ[:7])
print('pair coefficients =\n', mc.ci)
