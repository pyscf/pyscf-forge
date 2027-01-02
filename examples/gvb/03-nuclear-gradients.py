#!/usr/bin/env python
"""Analytical GVB-PP nuclear gradients and a bond-length scan."""

from pyscf import gto, scf
from pyscf.gvb import GVB

mol = gto.M(atom='H 0 0 0; H 0 0 1.2', basis='6-31g', unit='Angstrom', verbose=0)
mf = scf.RHF(mol).run()
gvb = GVB(mf, npair=1).run(conv_tol=1e-11, conv_tol_grad=1e-7)
print('Nuclear gradient (Eh/Bohr)')
print(gvb.nuc_grad_method().kernel())

# The DF gradient includes the response of the auxiliary basis.
# Reuse the optimized orbitals at the next geometry.
scanner = gvb.density_fit().nuc_grad_method().as_scanner()
for distance in (1.2, 1.4, 1.6):
    energy, gradient = scanner(f'H 0 0 0; H 0 0 {distance}')
    print(f'R = {distance:.2f} Angstrom, E = {energy:.10f} Eh, dE/dz(H2) = {gradient[1, 2]:.8f} Eh/Bohr')
