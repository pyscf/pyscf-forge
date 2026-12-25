#!/usr/bin/env python
# Copyright 2024-2026 The PySCF Developers. All Rights Reserved.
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
#         Gengzhi Yang
#         Hong-Zhou Ye
#         Timothy C. Berkelbach
#

"""Kappa-regularization kernels for local MP2 (Lee & Head-Gordon, JCTC 2018, 14, 5203).

Replaces the bare MP2 energy weight ``1 / Delta`` with
``kappa_g(Delta, kappa) = (1 - exp(-kappa * Delta))**2 / Delta`` and the
amplitude factor ``1 / Delta`` with
``kappa_amp_factor(Delta, kappa) = (1 - exp(-kappa * Delta)) / Delta``,
where ``Delta = e_a + e_b - e_i - e_j >= 0``. Both functions are analytic at
``Delta = 0`` and evaluated via Taylor series for ``kappa * Delta <= 1e-4``.
"""

import numbers

import numpy as np

SERIES_X = 1e-4
NEG_DENOM_TOL = 1e-8


def check_kappa(kappa):
    """Validate that kappa is a positive finite real number and return float."""
    if isinstance(kappa, (bool, np.bool_)) or not isinstance(kappa, numbers.Real):
        raise ValueError(f'kappa must be a positive finite float, got {kappa!r}')
    val = float(kappa)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f'kappa must be a positive finite float, got {kappa!r}')
    return val


def validate_kappa(kappa):
    """Return None if kappa is None, else validate as a positive finite float."""
    if kappa is None:
        return None
    return check_kappa(kappa)


def check_delta(delta):
    """Reject negative denominators below -NEG_DENOM_TOL and clamp roundoff to 0."""
    arr = np.asarray(delta, dtype=float)
    if arr.size and float(arr.min()) < -NEG_DENOM_TOL:
        raise RuntimeError(
            f'kappa-MP2 found a negative orbital-energy denominator ({arr.min():.3g} Ha); '
            'the kappa regularizer diverges exponentially for an inverted reference.'
        )
    return np.maximum(arr, 0.0)


def kappa_damp(delta, kappa):
    """Return ``1 - exp(-kappa * Delta)``, finite and non-negative for ``Delta >= 0``."""
    kappa = check_kappa(kappa)
    delta = check_delta(delta)
    return -np.expm1(-kappa * delta)


def kappa_amp_factor(delta, kappa):
    """Return ``(1 - exp(-kappa * Delta)) / Delta``, Taylor-safe near ``Delta = 0``."""
    kappa = check_kappa(kappa)
    delta = check_delta(delta)
    x = kappa * delta
    small = x <= SERIES_X
    xs = np.where(small, x, 0.0)
    series = kappa * (1.0 - 0.5 * xs + xs**2 / 6.0 - xs**3 / 24.0)
    big = np.where(small, 1.0, delta)
    return np.where(small, series, -np.expm1(-np.where(small, 1.0, x)) / big)


def kappa_g(delta, kappa):
    """Return ``(1 - exp(-kappa * Delta))**2 / Delta``, Taylor-safe near ``Delta = 0``."""
    kappa = check_kappa(kappa)
    delta = check_delta(delta)
    x = kappa * delta
    small = x <= SERIES_X
    xs = np.where(small, x, 0.0)
    series = kappa**2 * delta * (1.0 - xs + (7.0 / 12.0) * xs**2 - 0.25 * xs**3)
    big = np.where(small, 1.0, delta)
    return np.where(small, series, (-np.expm1(-np.where(small, 1.0, x))) ** 2 / big)
