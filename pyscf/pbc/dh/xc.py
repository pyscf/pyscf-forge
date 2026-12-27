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

"""Double-hybrid functional specification on top of :mod:`pyscf.dh.xccode`."""
from __future__ import annotations

import math
import numbers
import re
from dataclasses import dataclass, field

from pyscf.dh.xccode import XCDH, XCList, XCType, parse_xc_dh

_XCCODE_NAMES = {'HFMP2': 'MP2', 'PBEQIDH': 'PBE-QIDH', 'PBE0QIDH': 'PBE-QIDH',
                 'WB97X2': 'wB97X_2'}
_D3_IN_PARENTHESES = re.compile(r'(?<!DFT)D3\((BJ|ZERO)\)$', re.IGNORECASE)
_DISPERSION_SUFFIX = re.compile(r'(?<!DFT)(D3BJ|D3ZERO|D3|D4)$', re.IGNORECASE)


def check_kappa(kappa: float | None) -> float | None:
    """Validate a kappa-MP2 regularization strength (1/Hartree); None means off."""
    if kappa is None:
        return None
    if isinstance(kappa, bool) or not isinstance(kappa, numbers.Real):
        raise ValueError(f'kappa must be a positive finite number, got {kappa!r}')
    if not (math.isfinite(kappa) and kappa > 0):
        raise ValueError(f'kappa must be a positive finite number, got {kappa!r}')
    return float(kappa)


@dataclass(frozen=True)
class DoubleHybridFunctional:
    """Double-hybrid functional specification.

    E = E_xc_nscf[D(xc_scf)] + c_pt2 * (c_os * E_os + c_ss * E_ss), where the
    orbitals come from an SCF with ``xc_scf``. ``xc_nscf=None`` means that the
    energy uses ``xc_scf`` as well.

    Attributes:
        dispersion : dict
            Empty for no correction. Otherwise ``method`` ('d3bj' or 'd3zero')
            with either ``xc``, a parameter set of the dftd3 package, or
            ``params``, a dict of damping parameters.
        kappa : float or None
            kappa-MP2 regularization strength in 1/Hartree (Lee and
            Head-Gordon, JCTC 2018, 14, 5203). None means plain MP2.
    """
    xc_scf: str
    xc_nscf: str | None = None
    c_pt2: float = 0.0
    c_os: float = 1.0
    c_ss: float = 1.0
    dispersion: dict = field(default_factory=dict, hash=False)
    kappa: float | None = None
    name: str = 'custom'

    def __post_init__(self):
        object.__setattr__(self, 'dispersion', dict(self.dispersion or {}))
        object.__setattr__(self, 'kappa', check_kappa(self.kappa))

    @property
    def eval_pt2(self) -> bool:
        return self.c_pt2 != 0 and (self.c_os != 0 or self.c_ss != 0)


def is_pure_hf(xc: str) -> bool:
    return xc.replace(' ', '').rstrip(',').upper() == 'HF'


def _xccode_name(name):
    """Spell the common names HF-MP2, PBE0-QIDH, wB97X-2 and X-D3(BJ) the way xccode does.

    xccode reads 'HF-MP2' as HF minus MP2 and 'wB97X-2' as wB97X minus 2. It
    has no dispersion-corrected entries for the functionals in
    ``_XCCODE_NAMES``, so their dispersion suffix is returned separately.
    Other names keep theirs, because xccode can have other coefficients for them.
    """
    name = _D3_IN_PARENTHESES.sub(r'D3\1', name.strip())
    base, suffix = name, ''
    match = _DISPERSION_SUFFIX.search(name)
    if match:
        base, suffix = name[:match.start()], match.group().upper()
    alias = _XCCODE_NAMES.get(re.sub(r'[-_\s]', '', base).upper())
    return (name, '') if alias is None else (alias, suffix)


def _check_pt2_terms(code, xc):
    """Refuse perturbative terms other than MP2, which xccode leaves in the libxc code strings.

    This runs before ``parse_xc_dh``, which can register a functional in libxc.
    """
    energy = XCList(code[1], code_scf=False) if isinstance(code, tuple) else XCDH(code).xc_eng
    terms = energy.extract_by_xctype(XCType.RUNG_HIGH).xc_list
    unsupported = sorted({term.name for term in terms if not term.type & XCType.MP2})
    if unsupported:
        raise NotImplementedError(
            f'{xc!r} has the perturbative term(s) {", ".join(unsupported)}, but only MP2 '
            'terms are supported.')


def _dispersion_from_xccode(xc_add):
    if not xc_add:
        return {}
    if len(xc_add) > 1:
        raise NotImplementedError(
            f"Only one dispersion correction is supported, got {' and '.join(sorted(xc_add))}.")
    info, = xc_add.values()
    name = info['xc'].rstrip('-_')
    if not name:
        raise ValueError('Dispersion in a pair of code strings needs the name of its parameters, '
                         "for example 'DFTD3(BJ, XC=PBE)'.")
    return {'method': info['version'], 'xc': name}


def parse_dh_xc(xc) -> DoubleHybridFunctional:
    """Resolve ``xc`` to a :class:`DoubleHybridFunctional`.

    ``xc`` is a DoubleHybridFunctional, or anything that
    :func:`pyscf.dh.xccode.parse_xc_dh` reads: a functional name, a code string
    such as 'PBE, PBE + 0.2*MP2', or a pair of code strings (SCF, energy).
    """
    if isinstance(xc, DoubleHybridFunctional):
        return xc
    suffix = ''
    if isinstance(xc, str):
        code, suffix = _xccode_name(xc)
        name = f'{code}-{suffix}' if suffix else code
    elif isinstance(xc, (tuple, list)) and len(xc) == 2 and all(isinstance(x, str) for x in xc):
        code, name = tuple(xc), ' // '.join(xc)
    else:
        raise TypeError('xc must be a functional name, a code string, a pair of code strings '
                        f'(SCF, energy), or a DoubleHybridFunctional, got {xc!r}')
    if not all(part.strip() for part in ([code] if isinstance(code, str) else code)):
        raise ValueError(f'xc must not be empty, got {xc!r}')
    try:
        _check_pt2_terms(code, xc)
        (xc_scf, xc_nscf, c_os, c_ss), xc_add = parse_xc_dh(code)
    except KeyError as err:
        raise ValueError(f'Unknown double-hybrid functional {xc!r}: {err.args[0]}') from err
    if not xc_scf:
        raise ValueError(f'{xc!r} has no exchange-correlation or HF term for the SCF.')
    dispersion = _dispersion_from_xccode(xc_add)
    if suffix:
        dispersion = {'method': 'd3bj' if suffix == 'D3' else suffix.lower(), 'xc': code}
    return DoubleHybridFunctional(
        xc_scf=xc_scf, xc_nscf=xc_nscf, c_pt2=1.0, c_os=c_os, c_ss=c_ss,
        dispersion=dispersion, name=name)
