#!/usr/bin/env python
# Copyright 2014-2026 The PySCF Developers. All Rights Reserved.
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

from pyscf import dft
from pyscf.dh.xccode import xc_equal


def get_target_mf(mf_s, xc):
    """Return an SCF object for the non-SCF (target) functional.

    The returned object shares the converged orbitals and density-fitting
    object with ``mf_s``.  ``mf_s.xc`` is never modified.
    """
    if xc is None:
        return mf_s
    same = str(mf_s.xc).upper() == str(xc).upper()
    if not same:
        try:
            same = xc_equal(mf_s.xc, xc)
        except (TypeError, ValueError):
            same = False
    if same:
        return mf_s
    mf_t = mf_s.copy()
    mf_t.xc = xc
    mf_t.mo_coeff = mf_s.mo_coeff
    mf_t.mo_energy = mf_s.mo_energy
    mf_t.mo_occ = mf_s.mo_occ
    mf_t.e_tot = mf_s.e_tot
    mf_t.converged = mf_s.converged
    mf_t.grids = mf_s.grids
    mf_t.with_df = mf_s.with_df
    mf_t._numint = dft.numint.NumInt()
    return mf_t


def ensure_dh_ready(mydh):
    if getattr(mydh, 'mo_coeff', None) is None:
        if hasattr(mydh, 'build'):
            mydh.build()
        if hasattr(mydh, 'run_scf'):
            mydh.run_scf()
    return mydh
