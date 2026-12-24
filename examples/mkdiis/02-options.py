#!/usr/bin/env python
#
# Author: Fang Sun <fts@ucla.edu>
#

'''
MK-DIIS options.

model    'spd' (default) one s, p and d Gaussian per heavy atom and one s per H
         'jfit' def2-universal-jfit, a larger and more expensive kernel
         None   plain CDIIS
solver   'woodbury' dense solve in the auxiliary space
         'cg' preconditioned conjugate gradient on AO-direct kernel blocks
         'auto' (default) uses 'cg' above 1000 basis functions
max_rot  largest orbital rotation (rad) taken from the correction step

MK-DIIS combines with density fitting, solvent models, point-group symmetry
and scanners in the same way as any other SCF object.
'''

from pyscf import gto, scf, dft
from pyscf import mkdiis

mol = gto.M(atom='''
C  0.000  0.000  0.000
C  1.340  0.000  0.000
C  2.090  1.260  0.000
C  3.430  1.260  0.000
C  4.180  2.520  0.000
C  5.520  2.520  0.000
H -0.550 -0.940  0.000
H -0.580  0.920  0.000
H  1.890 -0.940  0.000
H  1.540  2.200  0.000
H  3.980  0.320  0.000
H  3.630  3.460  0.000
H  6.070  3.460  0.000
H  6.100  1.600  0.000''', basis='def2-svp', verbose=3)

# a larger kernel
mf = mkdiis.mkdiis(dft.RKS(mol, xc='pbe0'), model='jfit').run()

# density fitting, implicit solvent and the conjugate gradient solver
mf = mkdiis.mkdiis(dft.RKS(mol, xc='pbe').density_fit().PCM(), solver='cg').run()

# MK-DIIS for a Hartree-Fock scanner along a C=C stretch
scan = mkdiis.mkdiis(scf.RHF(mol)).as_scanner()
coords = mol.atom_coords(unit='Angstrom')
for dx in (0.00, 0.02, 0.04):
    xyz = coords.copy()
    xyz[0, 0] -= dx
    print('dx = %.2f  E = %.10f' % (dx, scan(mol.set_geom_(xyz, unit='Angstrom', inplace=False))))

# back to the plain SCF object
mf = mf.undo_mkdiis()
print(mf.__class__)
