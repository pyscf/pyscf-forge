#!/usr/bin/env python
#
# Author: Fang Sun <fts@ucla.edu>
#

'''
MK-DIIS for open-shell systems.

For UHF/UKS the correction is switched on by default once the orbital gradient
norm drops below 0.05 (on_grad='auto'). The early iterations then follow plain
DIIS, and the model kernel is used where the remaining error is dominated by
the response of the density. on_grad=None corrects every step, and a number
sets another threshold. A stability analysis is recommended for open-shell
solutions regardless of the SCF accelerator.
'''

from pyscf import gto, dft
from pyscf import mkdiis

mol = gto.M(atom='''
N  0.0000  0.0000  0.0000
O  0.0000  1.0989  0.4653
O  0.0000 -1.0989  0.4653''', basis='def2-svp', spin=1, verbose=4)

mf = mkdiis.mkdiis(dft.UKS(mol, xc='b3lyp'))
mf.kernel()

mo_int, mo_ext, stable_int, stable_ext = mf.stability(return_status=True)
print('internally stable: %s' % stable_int)
