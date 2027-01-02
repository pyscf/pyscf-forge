#!/usr/bin/env python
from pyscf import gto, scf
from pyscf.gvb import GVB, estimate_npair

mol = gto.M(atom='''
C  0.000000  1.396000  0.000000
C  1.209056  0.698000  0.000000
C  1.209056 -0.698000  0.000000
C  0.000000 -1.396000  0.000000
C -1.209056 -0.698000  0.000000
C -1.209056  0.698000  0.000000
H  0.000000  2.479000  0.000000
H  2.146000  1.239500  0.000000
H  2.146000 -1.239500  0.000000
H  0.000000 -2.479000  0.000000
H -2.146000 -1.239500  0.000000
H -2.146000  1.239500  0.000000
''', basis='cc-pvdz', verbose=4)

mf = scf.RHF(mol).run()

npair = estimate_npair(mol)
print('estimated npair =', npair)

mc = GVB(mf, npair=npair)
mc.verbose = 4
mc.run()

print('GVB energy = %.12f' % mc.e_tot)
print('first pair occupations =', mc.mo_occ[6:12])
