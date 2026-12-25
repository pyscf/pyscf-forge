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

"""PAO-basis helpers for the periodic kdOSVMP2 and KPNOMP2 drivers."""

from functools import partial

import numpy as np
from pyscf import lib
from pyscf.lib import logger

from pyscf.pbc.lpno import kpao as kpao_mod
from pyscf.pbc.lpno import kpair_domain as pd_mod
from pyscf.pbc.lpno import kpao_pair_domain as pao_pd_mod
from pyscf.pbc.lpno.ao2mo import needs_supercell_virtuals
from pyscf.pbc.lpno.kpts2supcell import get_k2s_phase
from pyscf.pbc.lpno.kref import SupercellGeometry, kspace_to_ref_blocks
from pyscf.pbc.lpno.tools import summarize_domain


PAO_KEYS = (
    "pbc_pao_domain_mode",
    "pbc_pao_bp_thresh",
    "pbc_pao_principal_thresh",
    "pbc_pao_q_thresh",
    "pbc_pao_pair_screening",
)


def uses_pao(mp):
    """Return whether mp.pbc_osv_mode selects PAO domains, raising on an unknown mode."""
    if mp.pbc_osv_mode not in ('refcell', 'pao'):
        raise ValueError(f"unknown pbc_osv_mode {mp.pbc_osv_mode!r}; choose 'refcell' or 'pao'")
    return mp.pbc_osv_mode == 'pao'


def set_default_options(mp):
    mp.pbc_pao_domain_mode = "full"
    mp.pbc_pao_bp_thresh = 0.999
    mp.pbc_pao_principal_thresh = 0.99
    mp.pbc_pao_q_thresh = None
    mp.pbc_pao_pair_screening = False


def dump_flags(mp, log):
    log.info("pbc_pao_domain_mode = %s", mp.pbc_pao_domain_mode)
    if mp.pbc_pao_domain_mode == "bp":
        log.info("pbc_pao_bp_thresh = %.6f", mp.pbc_pao_bp_thresh)
    if mp.pbc_pao_domain_mode == "principal":
        log.info("pbc_pao_principal_thresh = %.6f",
                 mp.pbc_pao_principal_thresh)
    log.info("pbc_pao_pair_screening = %s", mp.pbc_pao_pair_screening)
    if mp.pbc_pao_pair_screening:
        log.info("dipole_mode = %s", getattr(mp, "dipole_mode", "ewald"))


def _supercell_virtuals(mp):
    return mp.split_mo_coeff()[2], mp.s1e


def _reference_atom_domains(mp, mol, s1e, kmesh=None):
    if mp.pbc_pao_domain_mode == "full":
        return None
    return kpao_mod.reference_atom_domains(
        mol,
        mp.lo_coeff,
        mp.nlo_per_cell,
        mode=mp.pbc_pao_domain_mode,
        s1e=s1e,
        bp_thr=getattr(mp, "pbc_pao_bp_thresh", 0.999),
        q_thr=getattr(mp, "pbc_pao_q_thresh", None),
        principal_thr=getattr(mp, "pbc_pao_principal_thresh", 0.99),
        kmesh=kmesh,
    )


def _make_pao_kspace(mp):
    cell, kmesh = mp._kscf.cell, mp.kmesh
    s1e_ref = kspace_to_ref_blocks(
        mp._ovlp_k, get_k2s_phase(cell, mp._kscf.kpts, kmesh))
    return kpao_mod.PeriodicPAO(
        mol=SupercellGeometry(cell, kmesh),
        occ_coeff=mp.lo_coeff,
        nlo_per_cell=mp.nlo_per_cell,
        nlo=mp.nlo,
        cell_sub=mp._cell_sub,
        ref_atom_domains=_reference_atom_domains(mp, cell, s1e_ref, kmesh),
        kmf=mp._kscf,
        kmesh=kmesh,
        supercell_ref=partial(_supercell_virtuals, mp),
    )


def make_pao_full(mp):
    if not needs_supercell_virtuals(mp):
        return _make_pao_kspace(mp)
    split_mo = mp.split_mo_coeff()
    core_coeff = split_mo[0]
    vir_coeff = split_mo[2]
    vir_energy = mp.split_mo_energy()[2]
    occ_coeff = mp.lo_coeff
    if core_coeff is not None and np.asarray(core_coeff).size:
        occ_coeff = np.hstack((core_coeff, mp.lo_coeff))
    return kpao_mod.PeriodicPAO(
        mol=mp.cell,
        occ_coeff=occ_coeff,
        nlo_per_cell=mp.nlo_per_cell,
        nlo=mp.nlo,
        cell_sub=mp._cell_sub,
        vir_coeff=vir_coeff,
        vir_energy=vir_energy,
        ref_atom_domains=_reference_atom_domains(mp, mp.cell, mp.s1e),
        s1e=mp.s1e,
    )


def make_osv(mp, eris, moe_lo, thresh_osv=None):
    log = logger.new_logger(mp)
    pao = mp.make_pao_full()
    mp._pao = pao
    if hasattr(pao, "domain_summary"):
        summarize_domain(
            pao.domain_summary()["ref_domain_sizes"],
            log,
            "PAO orbital domain size",
        )
    osv_param = (mp._get_osv_param() if thresh_osv is None
                 else {"thresh": thresh_osv})
    osv_param.update({
        "nlo_per_cell": mp.nlo_per_cell,
        "nlo": mp.nlo,
        "kappa": getattr(mp, "kappa", None),
    })
    osv = kpao_mod.PeriodicPAOBasisOSV(
        eris, moe_lo, pao, osv_param, verbose=mp.verbose)
    summarize_domain(osv.nosv, log, "PAO-basis OSV domain size")
    if mp.chkfile:
        lib.chkfile.dump(mp.chkfile, "osv/nosv", osv.nosv)
    return osv


def full_pair_mask(mp):
    pair_mask = np.ones((mp.nlo_per_cell, mp.nlo), dtype=bool)
    return mp._get_pair_index().validate_ref_pair_mask(
        pair_mask, label="PAO pair", require_diagonal=True)


def zero_pair_energy(mp):
    zero = np.zeros((mp.nlo_per_cell, mp.nlo), dtype=float)
    return lib.tag_array(
        zero, e_corr_ss=zero.copy(), e_corr_os=zero.copy())


def make_pair_screen(mp, osv):
    """Return the PAO near-pair mask and the distant-pair energy estimate."""
    if mp.pbc_pao_pair_screening:
        return mp.screen_pairs(osv)
    mp._dist_density = None
    return full_pair_mask(mp), zero_pair_energy(mp)


def make_pair_work_plan(mp, pair_mask, epair_dist, log,
                        include_residual_coupling=False):
    """Build the PAO pair masks for the prescreen, pair domains, and residual."""
    pair_mask = pair_mask.copy()
    use_closure = (include_residual_coupling
                   and mp._should_promote_screened(pair_mask))
    if include_residual_coupling:
        mp._promote_screened = use_closure
    pair_mask_residual = (
        mp._screened_promotion_mask(pair_mask, epair_dist)
        if use_closure else pair_mask
    )
    if use_closure:
        log.info(
            "PAO screened-pair promotion: %d Energy-near | %d Promoted | %d Total pairs",
            np.count_nonzero(pair_mask),
            np.count_nonzero(pair_mask_residual & ~pair_mask),
            np.count_nonzero(pair_mask_residual),
        )

    if hasattr(mp, "_expand_pair_mask"):
        pair_mask_full = mp._expand_pair_mask(pair_mask_residual)
    else:
        pair_mask_full = mp._get_pair_index().expand_ref_pair_mask(
            pair_mask_residual)

    return {
        "pair_mask": pair_mask,
        "pair_mask_residual": pair_mask_residual,
        "pair_mask_full": pair_mask_full,
        "near_list": list(zip(*np.where(pair_mask))),
        "domain_list": list(zip(*np.where(pair_mask_residual))),
        "epair_dist": epair_dist,
        "use_closure": use_closure,
    }


def record_pair_work_summary(
    mp, pair_mask, pair_mask_residual, pair_mask_strong, pair_mask_full,
    fock_pair_blocks=0,
):
    summary = {
        "pao_pair_screening_enabled": bool(
            getattr(mp, "pbc_pao_pair_screening", False)),
        "near_pairs": int(np.count_nonzero(pair_mask)),
        "dist_pairs": int(pair_mask.size - np.count_nonzero(pair_mask)),
        "residual_pairs": int(np.count_nonzero(pair_mask_residual)),
        "strong_pairs": int(np.count_nonzero(pair_mask_strong)),
        "overlap_pair_blocks": int(np.count_nonzero(pair_mask_full)),
        "fock_pair_blocks": int(fock_pair_blocks),
    }
    mp._pair_work_summary = summary


def make_kdosv_pair_domain(mp, eris, osv, timer, cput2, log, owns_eris=True):
    pair_mask, epair_dist = make_pair_screen(mp, osv)
    pair_work = make_pair_work_plan(mp, pair_mask, epair_dist, log)
    pair_mask = pair_work["pair_mask"]
    ovlp_mask = pd_mod.residual_ovlp_mask(
        mp._get_pair_index(),
        mp.foo,
        getattr(mp, "thresh_foo", 1e-5),
        pair_mask,
        pair_mask,
        pair_work["pair_mask_full"],
    )
    summarize_domain(
        mp._pao.pair_domain_sizes(pair_mask),
        log,
        "PAO pair domain size",
    )
    mp._update_pair_mask("Near pair", pair_mask)
    mp._update_pair_mask("Residual pair", pair_work["pair_mask_residual"])
    mp._update_pair_mask("Dist pair", ~pair_mask)
    mp._update_pair_energy("Dist pair", pair_work["epair_dist"], ~pair_mask)
    cput3 = log.timer("Pair prescreen", *cput2)
    timer["Pair prescreen"] = np.asarray(cput3) - np.asarray(cput2)

    osv.get_ovlp(pair_mask=ovlp_mask)

    pair_domain = pao_pd_mod.PairDomain_kdOSV_PAOBasis(
        eris, osv, mp._pao, pair_mask, mp.nlo_per_cell, mp.nlo,
        pair_work["near_list"],
        cell_sub=mp._cell_sub)
    mp._update_pair_mask("Strong pair", pair_domain.pair_mask)
    mp._set_pair_tiers(pair_mask, pair_domain.pair_mask)
    record_pair_work_summary(
        mp, pair_mask, pair_work["pair_mask_residual"],
        pair_domain.pair_mask, ovlp_mask)

    if owns_eris:
        mp._clear_eris(eris)

    cput4 = log.timer("Pair domain (PAO-basis JK build)", *cput3)
    timer["Pair domain"] = np.asarray(cput4) - np.asarray(cput3)
    return pair_domain


def make_kpno_pair_domain(mp, eris, osv, timer, cput2, log, owns_eris=True):
    pair_mask, epair_dist = make_pair_screen(mp, osv)
    pair_work = make_pair_work_plan(
        mp, pair_mask, epair_dist, log, include_residual_coupling=True)
    pair_mask = pair_work["pair_mask"]
    pair_mask_residual = pair_work["pair_mask_residual"]
    pair_mask_full = pair_work["pair_mask_full"]
    summarize_domain(
        mp._pao.pair_domain_sizes(pair_mask),
        log,
        "PAO pair domain size",
    )
    mp._update_pair_mask("Near pair", pair_mask)
    mp._update_pair_mask("Residual pair", pair_mask_residual)
    mp._update_pair_mask("Dist pair", ~pair_mask)
    mp._update_pair_energy("Dist pair", pair_work["epair_dist"], ~pair_mask)

    cput3 = log.timer("Pair prescreen", *cput2)
    timer["Pair prescreen"] = np.asarray(cput3) - np.asarray(cput2)

    ovlp_mask = pd_mod.residual_ovlp_mask(
        mp._get_pair_index(),
        mp.foo,
        getattr(mp, "thresh_foo", 1e-5),
        pair_mask,
        pair_mask_residual,
        pair_mask_full,
    )
    osv.get_ovlp(pair_mask=ovlp_mask)
    osv.get_fock(pair_mask=pair_mask_full)

    moe_lo = np.diag(mp.foo)
    pair_domain = pao_pd_mod.PairDomain_kPNO_PAOBasis(
        eris,
        osv,
        mp._pao,
        mp.pno_param,
        moe_lo,
        None,
        pair_mask=pair_mask_residual,
        nlo_per_cell=mp.nlo_per_cell,
        nlo=mp.nlo,
        thresh_psv_lindep=mp.thresh_psv_lindep,
        thresh_weakpair=mp.thresh_weakpair,
        with_ex_ene=mp.with_ex_ene,
        compress_diagpair=mp.compress_diagpair,
        cell_sub=mp._cell_sub,
        keep_weak_domains=pair_work["use_closure"] or mp.keep_pair_data,
        kappa=getattr(mp, "kappa", None),
    )

    if owns_eris:
        mp._clear_eris(eris)
    pair_domain.eris = None
    osv.F = None

    pair_domain.pair_mask_residual = pair_mask_residual
    pair_domain.pair_mask_promoted = pair_mask_residual & ~pair_mask
    pair_mask_strong = pair_mask & pair_domain.pair_mask_strong
    pair_domain.pair_mask_strong = pair_mask_strong

    mp._update_pair_mask("Strong pair", pair_mask_strong)
    record_pair_work_summary(
        mp,
        pair_mask,
        pair_mask_residual,
        pair_mask_strong,
        ovlp_mask,
        fock_pair_blocks=np.count_nonzero(pair_mask_full),
    )

    pair_mask_weak = pair_mask & (~pair_mask_strong)
    mp._update_pair_mask("Weak pair", pair_mask_weak)
    if mp.keep_pair_data:
        mp._make_pair_data(pair_domain, pair_mask, pair_mask_weak)

    if hasattr(pair_domain, "epair_psv"):
        mp._update_pair_energy(
            "Weak pair",
            mp._mask_pair_energy(pair_domain.epair_psv, pair_mask_weak))

    if mp.pno_param is not None and hasattr(pair_domain, "epair_pno"):
        mp._update_pair_energy(
            "PNO truncation",
            mp._mask_pair_energy(pair_domain.epair_pno, pair_mask_strong))

    summarize_domain(pair_domain.npsv, log, "PNO domain size")

    cput4 = log.timer("Pair domain (PAO-basis PNO build)", *cput3)
    timer["Pair domain"] = np.asarray(cput4) - np.asarray(cput3)
    return pair_domain
