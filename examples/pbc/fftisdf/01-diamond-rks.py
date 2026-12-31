"""Compare KRKS PBE0 energies for diamond with FFTDF and FFTISDF."""

import numpy
from pyscf.pbc import dft, fftisdf, gto

a = 1.7834
lv    = numpy.ones((3, 3)) * a
lv   -= numpy.diag([a, a, a])
atom  = [("C", [0.00000,  0.00000,  0.00000])]
atom += [("C", [0.5 * a,  0.5 * a,  0.5 * a])]

cell = gto.Cell()
cell.unit = 'A'
cell.atom = atom
cell.a = lv
cell.basis = "gth-dzvp"
cell.pseudo = "gth-pbe"
# A small grid keeps this example quick. Converge the cutoff for production.
cell.ke_cutoff = 40.0
cell.verbose = 0
cell.build()

kpts = cell.make_kpts([2, 2, 2])
mf = dft.KRKS(cell, kpts)
mf.xc = "PBE0"
mf.conv_tol = 1e-6
mf.max_cycle = 50
mf.exxdiv = None
e_fft = mf.kernel()

# Use FFTISDF for exchange and the standard FFTDF for Coulomb terms.
mf.with_df = fftisdf.FFTISDF(cell, kpts)
mf.with_df.build(cisdf=10.0)
e_isdf = mf.kernel()

print("FFTDF    e_tot = %12.8f" % e_fft)
print("FFT-ISDF e_tot = %12.8f" % e_isdf)
