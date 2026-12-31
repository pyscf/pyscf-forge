#!/usr/bin/env python
"""HSE06 and zero-momentum singlet response in a periodic hydrogen cell.

This small grid illustrates the API. Check the FFT mesh, k sampling and
number of interpolation points for convergence in production calculations.
"""

import numpy as np

from pyscf.data.nist import HARTREE2EV
from pyscf.pbc import dft, gto, tdscf
from pyscf.pbc.isdf import KISDF

cell = gto.M(a=np.diag([4., 3., 3.]), atom='H .1 .3 .3; H .84 .3 .3',
             basis='gth-szv', pseudo='gth-pade', mesh=[15]*3)
kpts = cell.make_kpts([2, 1, 1])
mf = dft.KRKS(cell, kpts, xc='hse06')
mf.with_df = KISDF(cell, kpts)
mf.kernel()
assert mf.converged

for driver in (tdscf.KTDA, tdscf.KTDDFT):
    td = driver(mf)
    td.nstates = 1
    td.kernel()
    assert td.converged[0][0]
    print('%s excitation energy = %.6f eV' % (driver.__name__, td.e[0][0] * HARTREE2EV))
