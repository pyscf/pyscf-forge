#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Yu Hsuan Liang
#

"""D3(BJ) and D3(0) dispersion energies of periodic cells.

This module needs the optional dftd3 package (simple-dftd3).
``pyscf.dispersion.dftd3`` (``pyscf-dispersion`` 1.7.0) is not used because it
does not accept custom damping parameters (no ``dftd3_new_*_damping`` /
``set_param``) and does not filter out ghost atoms (``Z=0``). This module can
switch to ``pyscf.dispersion.dftd3`` once those are supported upstream.
"""
import numpy as np

from pyscf.data import elements


def _damping_param(dispersion):
    method = dispersion.get('method')
    if method not in ('d3bj', 'd3zero'):
        raise NotImplementedError(
            f"Dispersion method {method!r} is not available for periodic cells. Use 'd3bj' or "
            "'d3zero', or pass dispersion_correction=callable(cell, functional) to KRDH.")
    if ('xc' in dispersion) == ('params' in dispersion):
        raise ValueError("dispersion needs either an 'xc' name or a 'params' dict.")
    try:
        from dftd3.interface import RationalDampingParam, ZeroDampingParam
    except ImportError as err:
        raise ImportError(
            'D3 dispersion for periodic cells needs the dftd3 package: pip install dftd3') from err
    param_cls = RationalDampingParam if method == 'd3bj' else ZeroDampingParam
    if 'params' in dispersion:
        return param_cls(**{'s9': 0.0, **dispersion['params']})
    name = ''.join(c for c in dispersion['xc'].lower() if c.isalnum())
    try:
        return param_cls(method=name)
    except (RuntimeError, ValueError, KeyError) as err:
        raise ValueError(f"dftd3 has no {method} parameters for xc={dispersion['xc']!r}. "
                         "Give them explicitly in 'params'.") from err


def correction(cell, functional):
    """D3 dispersion energy (Hartree per cell) for ``functional.dispersion``.

    ``params`` are two-body only unless they contain ``s9``, like the parameter
    sets of dftd3. Atomic numbers are those of the elements, since
    ``atom_charges()`` gives the valence charge with pseudopotentials. Ghost
    atoms do not contribute.
    """
    param = _damping_param(functional.dispersion)
    from dftd3.interface import DispersionModel

    numbers = np.array([elements.charge(cell.atom_pure_symbol(i)) for i in range(cell.natm)])
    real = numbers > 0
    numbers, coords = numbers[real], cell.atom_coords()[real]
    if len(numbers) < (1 if cell.dimension > 0 else 2):
        return 0.0
    if cell.dimension > 0:
        model = DispersionModel(numbers, coords, lattice=cell.lattice_vectors(),
                                periodic=np.arange(3) < cell.dimension)
    else:
        model = DispersionModel(numbers, coords)
    return float(model.get_dispersion(param, grad=False)['energy'])
