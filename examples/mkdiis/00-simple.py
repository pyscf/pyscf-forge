#!/usr/bin/env python
#
# Author: Fang Sun <fts@ucla.edu>
#

'''
Model-kernel corrected DIIS (MK-DIIS).

mkdiis.mkdiis wraps an RHF/UHF/RKS/UKS object. DIIS runs as usual, and the
Roothaan step that follows each extrapolation is corrected with a Hartree
kernel fitted in a minimal auxiliary basis. The converged solution is the same
as with plain DIIS. Only the iteration path changes.
'''

from pyscf import gto, dft
from pyscf import mkdiis

mol = gto.M(atom='''
O     0.4700    2.5688    0.0006
O    -3.1271   -0.4436   -0.0003
N    -0.9686   -1.3125    0.0000
N     2.2182    0.1412   -0.0003
N    -1.3477    1.0797   -0.0001
N     1.4119   -1.9372    0.0002
C     0.8579    0.2592   -0.0008
C     0.3897   -1.0264   -0.0004
C     0.0307    1.4220   -0.0006
C    -1.9061   -0.2495   -0.0004
C     2.5032   -1.1998    0.0003
C    -1.4276   -2.6960    0.0008
C     3.1926    1.2061    0.0003
C    -2.2969    2.1881    0.0007
H     3.5163   -1.5787    0.0008
H    -1.0451   -3.1973   -0.8937
H    -2.5186   -2.7596    0.0011
H    -1.0447   -3.1963    0.8957
H     4.1992    0.7801    0.0002
H     3.0468    1.8092   -0.8992
H     3.0466    1.8083    0.9004
H    -1.8087    3.1651   -0.0003
H    -2.9322    2.1027    0.8881
H    -2.9346    2.1021   -0.8849''', basis='def2-svp', verbose=4)

mf = dft.RKS(mol, xc='b3lyp')
mf.kernel()

mf_mk = mkdiis.mkdiis(dft.RKS(mol, xc='b3lyp'))
mf_mk.kernel()

print('DIIS     cycles = %d  E = %.10f' % (mf.cycles, mf.e_tot))
print('MK-DIIS  cycles = %d  E = %.10f' % (mf_mk.cycles, mf_mk.e_tot))
