"""Power analysis engine for Two-Way (TOST) and Three-Way (Bayesian LMM ROPE) method transfers.

ARCHITECTURAL ROLE (Step 1 Planning Engine — pure NumPy/SciPy, no Streamlit/PyMC):
- Owns all prospective sample-size, power, assurance, precision-power, operating-characteristic,
  DoE grid-search, and contrast variance-budget calculations.
- MUST NOT import `pymc` or `streamlit`. Interactive sliders and grid searches evaluate hundreds
  to thousands of candidate designs per click and require sub-second latency.

CRITICAL PERFORMANCE & STATISTICAL INVARIANTS:
1. Exact TOST quadrature (`exact_tost_power_batch`): Uses 64-point vectorized Gauss-Legendre
   quadrature over the active chi-square support (< 1 ms for 500 Assurance Power draws).
   DO NOT revert to scalar `scipy.integrate.quad` loops, which caused > 25 s Streamlit stalls.
2. Exact unbalanced/partially-paired GLS variance (`_pairwise_gls_contrast_variance_batch`):
   Uses the exact algebraic Woodbury identity `Cov(mu_hat) = (X^T V_items^-1 X)^-1 + D_run`.
   Because this function is homogeneous of degree 1 in variance components, Euler's theorem
   gives exact 100%-summing variance budgets in `compute_contrast_variance_budget`.
3. Precision F-test df ordering (`precision_ratio_power`):
   We reject H0: sigma_rec/sigma_ref >= R_max when observed ratio is SMALL, so the critical
   threshold uses `stats.f.ppf(alpha, df_rec, df_ref)` (whereas Tab 4's UCB uses the reciprocal
   `stats.f.ppf(1 - alpha, df_ref, df_rec)`). Do not swap df arguments!
4. Three-way planning vs. evaluation split:
   Tab 2 uses vectorized hierarchical Monte Carlo + conjugate/Student-t ROPE (`_simulate_three_way_bayesian_lmm_trials`)
   for millisecond interactivity; Tab 4 uses full PyMC NUTS + ArviZ (`src/evaluation/bayesian_lmm.py`).
"""

from __future__ import annotations

import math
from typing import Iterable, Literal

import numpy as np
import pandas as pd
from scipy import stats

from src.models import (
    DesignSpec,
    EquivalenceCriteria,
    PowerResult,
    SharedUncertainty,
    SiteDesignSpec,
    SiteUncertainty,
)


def _effective_run_divisor(site_design: SiteDesignSpec, run_structure: str) -> int:
    return (
        site_design.n_runs
        if run_structure == "crossed"
        else site_design.n_items * site_design.n_runs
    )


def _site_mean_variance_and_df(
    site: SiteUncertainty,
    design: DesignSpec,
    sigma_run_override: float | None = None,
    sigma_rep_override: float | None = None,
) -> tuple[float, float, float, float]:
    """Compute within-site variance of a site mean (excluding item effect) and its Satterthwaite df,
    plus the site intermediate-precision variance and df for precision testing.

    Returns:
        (var_site_mean, df_site_mean, var_ip, df_ip)
    """
    sd_spec = design.for_site(site.site_name)
    s_run = site.run_sd.sd if sigma_run_override is None else sigma_run_override
    s_rep = site.rep_sd.sd if sigma_rep_override is None else sigma_rep_override
    v_run = s_run ** 2
    v_rep = s_rep ** 2

    n_items = sd_spec.n_items
    n_runs = sd_spec.n_runs
    n_reps = sd_spec.n_reps
    n_obs = sd_spec.observations
    r_eff = _effective_run_divisor(sd_spec, design.run_structure)

    var_mean = (v_run / r_eff) + (v_rep / n_obs)

    # Within-run replicate df
    df_rep_exp = float(n_items * n_runs * (n_reps - 1)) if n_reps > 1 else 0.0

    # Between-run df
    if design.run_structure == "crossed":
        df_run_exp = float(n_runs - 1) if n_runs > 1 else 0.0
        m_per_run = float(n_items * n_reps)
    else:
        df_run_exp = float(n_items * (n_runs - 1)) if n_runs > 1 else 0.0
        m_per_run = float(n_reps)

    # Effective df for var_mean
    if v_run > 0 and df_run_exp > 0:
        df_mean = df_run_exp
    elif v_run > 0 and df_run_exp == 0:
        df_mean = max(df_rep_exp, float(n_obs - 1), 1.0)
    else:
        if design.pairing == "paired":
            df_mean = float(max(n_obs - n_items, 1))
        else:
            df_mean = float(max(n_obs - 1, 1))

    # Intermediate precision (within-site total variance = v_run + v_rep) and its Satterthwaite df
    var_ip = v_run + v_rep
    if v_run > 0 and df_run_exp > 0 and df_rep_exp > 0:
        c1 = 1.0 / m_per_run
        c2 = 1.0 - c1
        ms1 = m_per_run * v_run + v_rep
        ms2 = v_rep
        denom = ((c1 * ms1) ** 2) / df_run_exp + ((c2 * ms2) ** 2) / df_rep_exp
        df_ip = (var_ip ** 2) / denom if denom > 0 else df_run_exp
    elif df_run_exp > 0 and df_rep_exp == 0:
        df_ip = df_run_exp
    elif df_rep_exp > 0:
        df_ip = df_rep_exp
    else:
        df_ip = float(max(n_obs - n_items if design.pairing == "paired" else n_obs - 1, 1))

    return float(var_mean), float(max(df_mean, 1.0)), float(var_ip), float(max(df_ip, 1.0))


def _pairwise_gls_contrast_variance_batch(
    sd_spec_a: SiteDesignSpec,
    sd_spec_b: SiteDesignSpec,
    pairing: str,
    run_structure: str,
    s_run_a: np.ndarray,
    s_rep_a: np.ndarray,
    s_run_b: np.ndarray,
    s_rep_b: np.ndarray,
    s_item: np.ndarray,
    s_si: np.ndarray,
) -> np.ndarray:
    """Exact vectorized GLS variance of (mu_hat_B - mu_hat_A) for balanced or unbalanced designs.

    Uses the exact Woodbury/GLS identity:
        Cov(mu_hat) = (X^T V_items^-1 X)^-1 + D_run
    Handles equal paired items, partially overlapping paired items, and unbalanced unpaired items.
    """
    n_a = sd_spec_a.n_items
    n_b = sd_spec_b.n_items
    n_shared = min(n_a, n_b) if pairing == "paired" else 0
    n_a0 = n_a - n_shared
    n_b0 = n_b - n_shared

    v_run_a = s_run_a ** 2
    v_rep_a = s_rep_a ** 2
    v_run_b = s_run_b ** 2
    v_rep_b = s_rep_b ** 2
    v_item = s_item ** 2
    v_si = s_si ** 2

    if run_structure == "crossed":
        d_a = v_si + v_rep_a / float(sd_spec_a.n_runs * sd_spec_a.n_reps)
        d_b = v_si + v_rep_b / float(sd_spec_b.n_runs * sd_spec_b.n_reps)
        d_run_sum = v_run_a / float(sd_spec_a.n_runs) + v_run_b / float(sd_spec_b.n_runs)
    else:
        d_a = v_si + v_run_a / float(sd_spec_a.n_runs) + v_rep_a / float(sd_spec_a.n_runs * sd_spec_a.n_reps)
        d_b = v_si + v_run_b / float(sd_spec_b.n_runs) + v_rep_b / float(sd_spec_b.n_runs * sd_spec_b.n_reps)
        d_run_sum = np.zeros_like(d_a)

    # Fast exact path when fully paired (n_a == n_b == n_shared)
    if pairing == "paired" and n_a0 == 0 and n_b0 == 0:
        return (d_a + d_b) / float(n_shared) + d_run_sum

    # Fast exact path when unpaired (n_shared == 0)
    if n_shared == 0:
        return (v_item + d_a) / float(n_a) + (v_item + d_b) / float(n_b) + d_run_sum

    # General partially-paired exact 2x2 GLS Fisher information (Woodbury / Laird & Ware, 1982):
    # For each shared item i, the 2-vector of item means (z_iA, z_iB) has covariance:
    #   V_AB = sigma_item^2 * 1 1^T + diag(d_A, d_B)
    # with determinant det_ab = d_A * d_B + v_item * (d_A + d_B) and exact inverse:
    #   V_AB^-1 = (1 / det_ab) * [[v_item + d_B, -v_item], [-v_item, v_item + d_A]]
    # Each A-only item contributes 1/(v_item + d_A) to I_11; each B-only item contributes
    # 1/(v_item + d_B) to I_22. Summing over items gives total Fisher info I_0 = [[i11, i12], [i12, i22]].
    eps = 1e-18
    da_safe = np.maximum(d_a, eps)
    db_safe = np.maximum(d_b, eps)
    det_ab = da_safe * db_safe + v_item * (da_safe + db_safe)

    i11 = (n_shared * (v_item + db_safe) / det_ab) + (n_a0 / np.maximum(v_item + da_safe, eps))
    i22 = (n_shared * (v_item + da_safe) / det_ab) + (n_b0 / np.maximum(v_item + db_safe, eps))
    i12 = -(n_shared * v_item / det_ab)

    det_i = np.maximum(i11 * i22 - i12 ** 2, 1e-30)
    # Since C_0 = I_0^-1 = (1/det_i) * [[i22, -i12], [-i12, i11]], the contrast variance is:
    #   Var(mu_hat_B - mu_hat_A) = c11 + c22 - 2*c12 = (i22 + i11 + 2*i12) / det_i
    var_items_part = (i11 + i22 + 2.0 * i12) / det_i
    # Zero out tiny numerical floor when both d_a and d_b are truly zero
    truly_zero = (d_a <= 0.0) & (d_b <= 0.0)
    var_items_part = np.where(truly_zero, 0.0, var_items_part)
    return var_items_part + d_run_sum


def compute_pairwise_se_and_df(
    site_ref: SiteUncertainty,
    site_rec: SiteUncertainty,
    shared: SharedUncertainty,
    design: DesignSpec,
    overrides: dict[str, float] | None = None,
) -> tuple[float, float, list[str]]:
    """Compute exact GLS standard error and Satterthwaite df for (mean_rec - mean_ref)."""
    ov = overrides or {}
    notes: list[str] = []

    sd_a = design.for_site(site_ref.site_name)
    sd_b = design.for_site(site_rec.site_name)

    s_run_1 = ov.get("run_ref", site_ref.run_sd.sd)
    s_rep_1 = ov.get("rep_ref", site_ref.rep_sd.sd)
    s_run_2 = ov.get("run_rec", site_rec.run_sd.sd)
    s_rep_2 = ov.get("rep_rec", site_rec.rep_sd.sd)
    s_item = ov.get("item", shared.item_sd.sd)
    s_si = ov.get("site_by_item", shared.site_by_item_sd.sd)

    v1, df1, _, _ = _site_mean_variance_and_df(site_ref, design, s_run_1, s_rep_1)
    v2, df2, _, _ = _site_mean_variance_and_df(site_rec, design, s_run_2, s_rep_2)

    if sd_a.n_runs == 1 and s_run_1 > 0:
        notes.append(
            f"Warning ({site_ref.site_name}): n_runs = 1 while between-run SD > 0. "
            "Between-run variability cannot be estimated from a single run; increase n_runs >= 2."
        )
    if sd_b.n_runs == 1 and s_run_2 > 0:
        notes.append(
            f"Warning ({site_rec.site_name}): n_runs = 1 while between-run SD > 0. "
            "Between-run variability cannot be estimated from a single run; increase n_runs >= 2."
        )

    # Exact GLS total contrast variance
    total_var = float(
        _pairwise_gls_contrast_variance_batch(
            sd_spec_a=sd_a,
            sd_spec_b=sd_b,
            pairing=design.pairing,
            run_structure=design.run_structure,
            s_run_a=np.array([s_run_1]),
            s_rep_a=np.array([s_rep_1]),
            s_run_b=np.array([s_run_2]),
            s_rep_b=np.array([s_rep_2]),
            s_item=np.array([s_item]),
            s_si=np.array([s_si]),
        )[0]
    )

    # Build Satterthwaite df components from the contributing variance terms
    terms: list[tuple[float, float]] = []
    if v1 > 0:
        terms.append((v1, df1))
    if v2 > 0:
        terms.append((v2, df2))

    if design.pairing == "unpaired":
        v_item_a = (s_item ** 2 + s_si ** 2) / sd_a.n_items
        v_item_b = (s_item ** 2 + s_si ** 2) / sd_b.n_items
        if v_item_a > 0:
            terms.append((v_item_a, float(max(sd_a.n_items - 1, 1))))
        if v_item_b > 0:
            terms.append((v_item_b, float(max(sd_b.n_items - 1, 1))))
        if sd_a.n_items == 1 or sd_b.n_items == 1:
            notes.append(
                "Warning: Unpaired design with n_items = 1 at a site cannot separate item variability."
            )
    else:
        n_shared = min(sd_a.n_items, sd_b.n_items)
        if s_si > 0:
            v_si_term = (s_si ** 2) * (1.0 / sd_a.n_items + 1.0 / sd_b.n_items)
            df_si_exp = float(max(n_shared - 1, 1))
            terms.append((v_si_term, df_si_exp))
            if n_shared == 1:
                notes.append(
                    "Warning: Site×Item SD > 0 requires >= 2 shared items to estimate interaction."
                )
        # If partially overlapping items, extra variance beyond within-site terms has item-level df
        extra_var = max(total_var - sum(v for v, _ in terms), 0.0)
        if extra_var > 1e-12:
            df_extra = float(max(max(sd_a.n_items, sd_b.n_items) - 1, 1))
            terms.append((extra_var, df_extra))

    if total_var <= 0:
        fallback_df = float(max(sd_a.observations + sd_b.observations - 2, 1))
        return 1e-9, fallback_df, notes

    sum_terms = sum(v for v, _ in terms)
    denom = sum((v ** 2) / max(d, 1.0) for v, d in terms)
    df_eff = (sum_terms ** 2) / denom if denom > 0 else 1.0

    # Special case: paired pure repeatability with 1 obs per item per site -> paired t-test df
    if (
        design.pairing == "paired"
        and sd_a.n_runs == 1
        and sd_a.n_reps == 1
        and sd_b.n_runs == 1
        and sd_b.n_reps == 1
        and min(sd_a.n_items, sd_b.n_items) >= 2
    ):
        df_eff = float(min(sd_a.n_items, sd_b.n_items) - 1)

    return float(math.sqrt(total_var)), float(max(df_eff, 1.0)), notes


def compute_contrast_variance_budget(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
) -> pd.DataFrame:
    """Decompose planned contrast variance Var(delta_hat) into exact component shares (%).

    Uses Euler's theorem for degree-1 homogeneous GLS variance functions:
        Var(delta_hat) = sum_c v_c * dVar/dv_c
    which matches exact closed-form additive shares in balanced/unpaired designs and stays
    exact (summing to 100%) in partially overlapping unbalanced paired designs.
    """
    site_names = list(sites.keys())
    if criteria.transfer_type == "two_way":
        pairs = [(site_names[0], site_names[1])]
    else:
        pairs = [(site_names[0], site_names[1]), (site_names[0], site_names[2])]
        if criteria.three_way_mode == "all_pairwise":
            pairs.append((site_names[1], site_names[2]))

    rows = []
    for ref_name, rec_name in pairs:
        s_ref, s_rec = sites[ref_name], sites[rec_name]
        sd_a = design.for_site(ref_name)
        sd_b = design.for_site(rec_name)

        def _var_at(scale_run: float, scale_rep: float, scale_si: float, scale_item: float) -> float:
            return float(
                _pairwise_gls_contrast_variance_batch(
                    sd_spec_a=sd_a,
                    sd_spec_b=sd_b,
                    pairing=design.pairing,
                    run_structure=design.run_structure,
                    s_run_a=np.array([s_ref.run_sd.sd * math.sqrt(scale_run)]),
                    s_rep_a=np.array([s_ref.rep_sd.sd * math.sqrt(scale_rep)]),
                    s_run_b=np.array([s_rec.run_sd.sd * math.sqrt(scale_run)]),
                    s_rep_b=np.array([s_rec.rep_sd.sd * math.sqrt(scale_rep)]),
                    s_item=np.array([shared.item_sd.sd * math.sqrt(scale_item)]),
                    s_si=np.array([shared.site_by_item_sd.sd * math.sqrt(scale_si)]),
                )[0]
            )

        v_tot = _var_at(1.0, 1.0, 1.0, 1.0)
        eps = 1e-5
        # Central difference directional derivatives v_c * dV/dv_c at (1, 1, 1, 1)
        c_run = max((_var_at(1.0 + eps, 1.0, 1.0, 1.0) - _var_at(1.0 - eps, 1.0, 1.0, 1.0)) / (2.0 * eps), 0.0)
        c_rep = max((_var_at(1.0, 1.0 + eps, 1.0, 1.0) - _var_at(1.0, 1.0 - eps, 1.0, 1.0)) / (2.0 * eps), 0.0)
        c_si = max((_var_at(1.0, 1.0, 1.0 + eps, 1.0) - _var_at(1.0, 1.0, 1.0 - eps, 1.0)) / (2.0 * eps), 0.0)
        c_item = max((_var_at(1.0, 1.0, 1.0, 1.0 + eps) - _var_at(1.0, 1.0, 1.0, 1.0 - eps)) / (2.0 * eps), 0.0)

        denom = c_run + c_rep + c_si + c_item
        if denom <= 1e-18:
            pct_run = pct_rep = pct_si = pct_item = 0.0
        else:
            pct_run = 100.0 * c_run / denom
            pct_rep = 100.0 * c_rep / denom
            pct_si = 100.0 * c_si / denom
            pct_item = 100.0 * c_item / denom

        rows.append(
            {
                "Comparison": f"{rec_name} vs {ref_name}",
                "Total Var": v_tot,
                "Planned SE": math.sqrt(max(v_tot, 0.0)),
                "Between-Run (%)": pct_run,
                "Repeatability (%)": pct_rep,
                "Site × Item (%)": pct_si,
                "Across-Item (%)": pct_item,
            }
        )
    return pd.DataFrame(rows)


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def exact_tost_power_batch(
    delta: float,
    lower_margin: float,
    upper_margin: float,
    se_arr: np.ndarray,
    df: float,
    alpha: float = 0.05,
) -> np.ndarray:
    """Vectorized exact TOST power via 64-point Gauss-Legendre quadrature (Owen's Q).

    Statistical derivation (Owen, 1965; Schuirmann, 1987; Phillips, 1990):
      Let Z = (delta_hat - delta)/SE ~ N(0, 1) and W = SE_hat/SE = sqrt(X / df) with X ~ chi2(df),
      independent of Z. TOST rejects both one-sided nulls iff:
          (delta_hat - L) / SE_hat > t_{1-alpha, df}   AND   (U - delta_hat) / SE_hat > t_{1-alpha, df}
      Rearranging in terms of (Z, W):
          z_L + t_crit * W  <  Z  <  z_U - t_crit * W
      where z_L = (L - delta)/SE and z_U = (U - delta)/SE. This interval is non-empty iff
      W < W_max = (U - L) / (2 * t_crit * SE), i.e., X < x_max = df * W_max^2.
      Integrating the conditional Gaussian probability over X ~ chi2(df) on [x_lo, min(x_max, x_chi_hi)]
      via 64-point Gauss-Legendre quadrature gives exact TOST power in < 1 ms for entire arrays.
    """
    se = np.asarray(se_arr, dtype=float)
    out = np.zeros_like(se, dtype=float)
    if upper_margin <= lower_margin:
        return out

    zero_mask = se <= 0
    if np.any(zero_mask):
        out[zero_mask] = 1.0 if (lower_margin < delta < upper_margin) else 0.0

    pos_mask = se > 0
    if not np.any(pos_mask):
        return out

    se_pos = se[pos_mask]
    t_crit = float(stats.t.ppf(1.0 - alpha, df))
    z_u = (upper_margin - delta) / se_pos
    z_l = (lower_margin - delta) / se_pos

    if df > 500:
        p = stats.norm.cdf(z_u - t_crit) - stats.norm.cdf(z_l + t_crit)
        out[pos_mask] = np.clip(p, 0.0, 1.0)
        return out

    w_max = (upper_margin - lower_margin) / (2.0 * t_crit * se_pos)
    x_max = df * (w_max ** 2)

    x_lo = float(stats.chi2.ppf(1e-10, df)) if df > 2.0 else 0.0
    x_chi_hi = float(stats.chi2.ppf(1.0 - 1e-10, df))
    x_hi = np.minimum(x_max, x_chi_hi)

    valid = x_hi > x_lo
    if not np.any(valid):
        return out

    x_hi_v = x_hi[valid]
    z_u_v = z_u[valid, None]
    z_l_v = z_l[valid, None]

    # Map Gauss-Legendre nodes [-1, 1] -> [x_lo, x_hi_v]
    half_span = 0.5 * (x_hi_v - x_lo)
    mid = 0.5 * (x_hi_v + x_lo)
    x_grid = mid[:, None] + half_span[:, None] * _GL_NODES[None, :]  # (M, 64)
    w_grid = np.sqrt(x_grid / df)

    prob_z = np.maximum(
        stats.norm.cdf(z_u_v - t_crit * w_grid) - stats.norm.cdf(z_l_v + t_crit * w_grid),
        0.0,
    )
    pdf_x = stats.chi2.pdf(x_grid, df)
    integral = half_span * np.sum(prob_z * pdf_x * _GL_WEIGHTS[None, :], axis=1)

    res_pos = np.zeros_like(se_pos)
    res_pos[valid] = np.clip(integral, 0.0, 1.0)
    out[pos_mask] = res_pos
    return out


def exact_tost_power(
    delta: float,
    lower_margin: float,
    upper_margin: float,
    se: float,
    df: float,
    alpha: float = 0.05,
) -> float:
    """Exact TOST power via 1D numerical quadrature over chi-square scale factor (Owen's Q)."""
    return float(
        exact_tost_power_batch(
            delta=delta,
            lower_margin=lower_margin,
            upper_margin=upper_margin,
            se_arr=np.array([se], dtype=float),
            df=df,
            alpha=alpha,
        )[0]
    )


def precision_ratio_power(
    sd_ref: float,
    sd_rec: float,
    df_ref: float,
    df_rec: float,
    max_sd_ratio: float,
    alpha: float = 0.05,
) -> float:
    """Exact power of one-sided F-test for H0: sigma_rec / sigma_ref >= max_sd_ratio.

    Math: Under H0 boundary (sigma_rec/sigma_ref = R_max), (s_rec^2 / s_ref^2) / R_max^2 ~ F(df_rec, df_ref).
    We reject H0 when observed ratio is sufficiently small:
        s_rec^2 / s_ref^2 < R_max^2 * F_{alpha}(df_rec, df_ref).
    Under true ratio r = sigma_rec / sigma_ref, (s_rec^2 / s_ref^2) / r^2 ~ F(df_rec, df_ref), so:
        Power = F_cdf((R_max / r)^2 * F_{alpha}(df_rec, df_ref) | df_rec, df_ref).
    """
    if max_sd_ratio <= 0:
        return 0.0
    if sd_ref <= 0 and sd_rec <= 0:
        return 1.0
    if sd_ref <= 0:
        return 0.0
    if sd_rec <= 0:
        return 1.0
    true_ratio = sd_rec / sd_ref
    f_crit = float(stats.f.ppf(alpha, df_rec, df_ref))
    threshold = ((max_sd_ratio / true_ratio) ** 2) * f_crit
    return float(np.clip(stats.f.cdf(threshold, df_rec, df_ref), 0.0, 1.0))


def _sample_prior_sds(
    sd: float,
    df: float,
    n_draws: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw true SDs from Scaled-Inv-Chi2(df, sd^2) posterior given historical (sd, df).

    Math (O'Hagan et al., 2005 — Assurance Power):
      Given historical sample variance s0^2 on nu = df degrees of freedom (nu * s0^2 / sigma^2 ~ chi2_nu),
      under a Jeffreys reference prior p(sigma^2) proportional to 1/sigma^2 the posterior is:
          sigma^2 | s0^2  ~  nu * s0^2 / chi2_nu   =>   sigma = s0 * sqrt(nu / X),  X ~ chi2_nu.
      Stratified uniform quantiles u_k in ((k-1)/M, k/M) give unbiased low-variance MC integration.
    """
    if sd <= 0:
        return np.zeros(n_draws, dtype=float)
    if df >= 1000:
        return np.full(n_draws, sd, dtype=float)
    u = (np.arange(n_draws) + rng.uniform(0.0, 1.0, size=n_draws)) / n_draws
    rng.shuffle(u)
    u = np.clip(u, 1e-6, 1.0 - 1e-6)
    chi2_draws = stats.chi2.ppf(u, df)
    return sd * np.sqrt(df / chi2_draws)


def analyze_two_way_power(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
) -> PowerResult:
    """Compute exact conditional power, assurance power, and optional precision power for 2-way TOST."""
    site_names = list(sites.keys())
    if len(site_names) < 2:
        raise ValueError("Two-way transfer requires at least two sites (A and B).")
    design.validate(site_names[:2])
    site_a = sites[site_names[0]]
    site_b = sites[site_names[1]]
    comp_label = f"{site_b.site_name} vs {site_a.site_name}"

    se_cond, df_cond, notes = compute_pairwise_se_and_df(site_a, site_b, shared, design)
    cond_power = exact_tost_power(
        delta=criteria.expected_bias_b,
        lower_margin=criteria.lower_margin,
        upper_margin=criteria.upper_margin,
        se=se_cond,
        df=df_cond,
        alpha=criteria.alpha,
    )

    boundary_rate = exact_tost_power(
        delta=criteria.upper_margin,
        lower_margin=criteria.lower_margin,
        upper_margin=criteria.upper_margin,
        se=se_cond,
        df=df_cond,
        alpha=criteria.alpha,
    )

    prec_power: float | None = None
    if criteria.include_precision_check:
        _, _, v_ip_a, df_ip_a = _site_mean_variance_and_df(site_a, design)
        _, _, v_ip_b, df_ip_b = _site_mean_variance_and_df(site_b, design)
        prec_power = precision_ratio_power(
            sd_ref=math.sqrt(v_ip_a),
            sd_rec=math.sqrt(v_ip_b),
            df_ref=df_ip_a,
            df_rec=df_ip_b,
            max_sd_ratio=criteria.max_sd_ratio,
            alpha=criteria.precision_alpha,
        )

    if criteria.use_assurance_power:
        rng = np.random.default_rng(criteria.random_seed)
        n_draws = min(max(criteria.n_mc_sims // 4, 250), 800)
        run_a_draws = _sample_prior_sds(site_a.run_sd.sd, site_a.run_sd.df, n_draws, rng)
        rep_a_draws = _sample_prior_sds(site_a.rep_sd.sd, site_a.rep_sd.df, n_draws, rng)
        run_b_draws = _sample_prior_sds(site_b.run_sd.sd, site_b.run_sd.df, n_draws, rng)
        rep_b_draws = _sample_prior_sds(site_b.rep_sd.sd, site_b.rep_sd.df, n_draws, rng)
        item_draws = _sample_prior_sds(shared.item_sd.sd, shared.item_sd.df, n_draws, rng)
        si_draws = _sample_prior_sds(shared.site_by_item_sd.sd, shared.site_by_item_sd.df, n_draws, rng)

        sd_a = design.for_site(site_a.site_name)
        sd_b = design.for_site(site_b.site_name)
        v_draws = _pairwise_gls_contrast_variance_batch(
            sd_spec_a=sd_a,
            sd_spec_b=sd_b,
            pairing=design.pairing,
            run_structure=design.run_structure,
            s_run_a=run_a_draws,
            s_rep_a=rep_a_draws,
            s_run_b=run_b_draws,
            s_rep_b=rep_b_draws,
            s_item=item_draws,
            s_si=si_draws,
        )
        se_draws = np.sqrt(np.maximum(v_draws, 1e-18))

        powers = exact_tost_power_batch(
            delta=criteria.expected_bias_b,
            lower_margin=criteria.lower_margin,
            upper_margin=criteria.upper_margin,
            se_arr=se_draws,
            df=df_cond,
            alpha=criteria.alpha,
        )
        assurance_power = float(np.mean(powers))

        if criteria.include_precision_check:
            ip_a_draws = np.sqrt(run_a_draws ** 2 + rep_a_draws ** 2)
            ip_b_draws = np.sqrt(run_b_draws ** 2 + rep_b_draws ** 2)
            _, _, _, df_ip_a = _site_mean_variance_and_df(site_a, design)
            _, _, _, df_ip_b = _site_mean_variance_and_df(site_b, design)
            f_crit = float(stats.f.ppf(criteria.precision_alpha, df_ip_b, df_ip_a))
            ratios = np.where(ip_a_draws > 0, ip_b_draws / np.maximum(ip_a_draws, 1e-18), np.inf)
            thresholds = np.where(
                ratios > 0,
                ((criteria.max_sd_ratio / np.maximum(ratios, 1e-18)) ** 2) * f_crit,
                np.inf,
            )
            prec_draws = np.clip(stats.f.cdf(thresholds, df_ip_b, df_ip_a), 0.0, 1.0)
            prec_power = float(np.mean(prec_draws))
            joint_power = float(np.mean(powers * prec_draws))
        else:
            joint_power = assurance_power
    else:
        assurance_power = cond_power
        joint_power = cond_power * prec_power if prec_power is not None else cond_power

    return PowerResult(
        design=design,
        transfer_type="two_way",
        conditional_power=float(cond_power),
        assurance_power=float(assurance_power),
        precision_power=prec_power,
        joint_power=float(joint_power),
        se_by_comparison={comp_label: float(se_cond)},
        df_by_comparison={comp_label: float(df_cond)},
        power_by_comparison={comp_label: float(assurance_power if criteria.use_assurance_power else cond_power)},
        boundary_false_equiv_rate=float(boundary_rate),
        notes=notes,
    )


def _solve_three_site_partial_paired_gls(
    item_means_list: list[np.ndarray],
    d_item_site: np.ndarray,
    d_run_site: np.ndarray,
    var_item_hat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact 3-site GLS estimator and covariance for partially overlapping paired items.

    Args:
        item_means_list: list of 3 arrays, each of shape (M, n_items_s).
        d_item_site: shape (M, 3) within-item variance per site (excluding crossed run variance).
        d_run_site: shape (M, 3) crossed run variance per site (0 if nested).
        var_item_hat: shape (M,) estimated across-item variance.

    Returns:
        (mu_hat of shape (M, 3), cov_total of shape (M, 3, 3))
    """
    n_sims = d_item_site.shape[0]
    counts = [arr.shape[1] for arr in item_means_list]
    max_items = max(counts)

    # Accumulate 3x3 Fisher information I_0 and 3-vector RHS across items
    info = np.zeros((n_sims, 3, 3), dtype=float)
    rhs = np.zeros((n_sims, 3), dtype=float)
    d_safe = np.maximum(d_item_site, 1e-12)
    v_it = np.maximum(var_item_hat, 0.0)

    # Group items by the subset of sites measuring them (at most 3 distinct subsets!)
    subset_items: dict[tuple[int, ...], list[int]] = {}
    for i in range(max_items):
        present = tuple(s for s in range(3) if i < counts[s])
        subset_items.setdefault(present, []).append(i)

    for subset, item_indices in subset_items.items():
        k = len(subset)
        m_count = len(item_indices)
        # Sum of item means across all items in this subset: shape (M, k)
        z_sum = np.stack([item_means_list[s][:, item_indices].sum(axis=1) for s in subset], axis=1)

        if k == 1:
            s0 = subset[0]
            prec = 1.0 / np.maximum(v_it + d_safe[:, s0], 1e-12)
            info[:, s0, s0] += m_count * prec
            rhs[:, s0] += prec * z_sum[:, 0]
        else:
            # Build (M, k, k) covariance V_sub = v_it * 1 1^T + diag(d_safe[:, subset])
            V_sub = v_it[:, None, None] * np.ones((1, k, k), dtype=float)
            for idx_local, s in enumerate(subset):
                V_sub[:, idx_local, idx_local] += d_safe[:, s]
            V_inv = np.linalg.inv(V_sub)  # (M, k, k)
            # Add m_count * V_inv to info and V_inv @ z_sum to rhs
            rhs_sub = np.einsum("mij,mj->mi", V_inv, z_sum)
            for a_loc, sa in enumerate(subset):
                rhs[:, sa] += rhs_sub[:, a_loc]
                for b_loc, sb in enumerate(subset):
                    info[:, sa, sb] += m_count * V_inv[:, a_loc, b_loc]

    # Stabilize and invert 3x3 info matrix
    eye3 = np.eye(3, dtype=float)[None, :, :]
    cov_0 = np.linalg.inv(info + 1e-15 * eye3)
    mu_hat = np.einsum("mij,mj->mi", cov_0, rhs)
    cov_total = cov_0.copy()
    for s in range(3):
        cov_total[:, s, s] += d_run_site[:, s]
    return mu_hat, cov_total


def _simulate_three_way_bayesian_lmm_trials(
    sites_list: list[SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
    bias_b: float,
    bias_c: float,
    use_prior_uncertainty: bool,
    n_sims: int,
    seed: int,
) -> tuple[float, dict[str, float], float | None, float]:
    """Vectorized hierarchical Monte Carlo simulation of a 3-way Bayesian LMM transfer.

    Supports both balanced and unbalanced (site-specific items, runs, and replicates) layouts.
    """
    rng = np.random.default_rng(seed)
    site_a, site_b, site_c = sites_list[0], sites_list[1], sites_list[2]
    names = [site_a.site_name, site_b.site_name, site_c.site_name]
    sd_specs = [design.for_site(name) for name in names]

    lbl_ba = f"{names[1]} vs {names[0]}"
    lbl_ca = f"{names[2]} vs {names[0]}"
    lbl_cb = f"{names[2]} vs {names[1]}"

    # Draw true SDs per simulation (or fix at point estimates)
    if use_prior_uncertainty:
        s_run = np.stack(
            [_sample_prior_sds(s.run_sd.sd, s.run_sd.df, n_sims, rng) for s in sites_list],
            axis=1,
        )  # (M, 3)
        s_rep = np.stack(
            [_sample_prior_sds(s.rep_sd.sd, s.rep_sd.df, n_sims, rng) for s in sites_list],
            axis=1,
        )  # (M, 3)
        s_item = _sample_prior_sds(shared.item_sd.sd, shared.item_sd.df, n_sims, rng)
        s_si = _sample_prior_sds(shared.site_by_item_sd.sd, shared.site_by_item_sd.df, n_sims, rng)
    else:
        s_run = np.tile([s.run_sd.sd for s in sites_list], (n_sims, 1))
        s_rep = np.tile([s.rep_sd.sd for s in sites_list], (n_sims, 1))
        s_item = np.full(n_sims, shared.item_sd.sd)
        s_si = np.full(n_sims, shared.site_by_item_sd.sd)

    mu_true_vec = [0.0, bias_b, bias_c]
    max_items = max(sp.n_items for sp in sd_specs)
    min_items = min(sp.n_items for sp in sd_specs)
    all_equal_items = len({sp.n_items for sp in sd_specs}) == 1

    # Shared item effects for paired designs
    u_item_shared = (
        rng.normal(0.0, 1.0, size=(n_sims, max_items)) * s_item[:, None]
        if design.pairing == "paired"
        else None
    )

    y_site_mean = np.zeros((n_sims, 3), dtype=float)
    ms_rep_site = np.zeros((n_sims, 3), dtype=float)
    ms_run_site = np.zeros((n_sims, 3), dtype=float)
    df_rep_sites = np.zeros(3, dtype=float)
    df_run_sites = np.zeros(3, dtype=float)
    m_per_run_sites = np.zeros(3, dtype=float)
    v_mean_within_site = np.zeros((n_sims, 3), dtype=float)
    d_run_est = np.zeros((n_sims, 3), dtype=float)
    d_within_item_est = np.zeros((n_sims, 3), dtype=float)
    item_means_list: list[np.ndarray] = []

    for s_idx, sp in enumerate(sd_specs):
        ni, nr, nk = sp.n_items, sp.n_runs, sp.n_reps
        n_obs_s = float(sp.observations)

        if design.pairing == "paired" and u_item_shared is not None:
            u_i = u_item_shared[:, :ni, None, None]
        else:
            u_i = rng.normal(0.0, 1.0, size=(n_sims, ni, 1, 1)) * s_item[:, None, None, None]

        w_si = rng.normal(0.0, 1.0, size=(n_sims, ni, 1, 1)) * s_si[:, None, None, None]

        if design.run_structure == "crossed":
            v_r = rng.normal(0.0, 1.0, size=(n_sims, 1, nr, 1)) * s_run[:, s_idx, None, None, None]
        else:
            v_r = rng.normal(0.0, 1.0, size=(n_sims, ni, nr, 1)) * s_run[:, s_idx, None, None, None]

        eps = rng.normal(0.0, 1.0, size=(n_sims, ni, nr, nk)) * s_rep[:, s_idx, None, None, None]
        y_s = mu_true_vec[s_idx] + u_i + w_si + v_r + eps  # (M, ni, nr, nk)

        site_mean_s = y_s.mean(axis=(1, 2, 3))
        y_site_mean[:, s_idx] = site_mean_s
        item_means_s = y_s.mean(axis=(2, 3))  # (M, ni)
        item_means_list.append(item_means_s)

        # Within-cell repeatability MS
        if nk > 1:
            cell_means = y_s.mean(axis=3, keepdims=True)
            df_rep_s = float(ni * nr * (nk - 1))
            ms_rep_s = np.sum((y_s - cell_means) ** 2, axis=(1, 2, 3)) / df_rep_s
        else:
            df_rep_s = 0.0
            ms_rep_s = np.zeros(n_sims, dtype=float)
        df_rep_sites[s_idx] = df_rep_s
        ms_rep_site[:, s_idx] = ms_rep_s

        # Between-run MS and within-site variance contributions
        if design.run_structure == "crossed":
            m_per_run_s = float(ni * nk)
            m_per_run_sites[s_idx] = m_per_run_s
            if nr > 1:
                run_means = y_s.mean(axis=(1, 3))  # (M, nr)
                df_run_s = float(nr - 1)
                ms_run_s = np.sum((run_means - site_mean_s[:, None]) ** 2, axis=1) * m_per_run_s / df_run_s
                v_mean_s = ms_run_s / n_obs_s
                var_run_only = (
                    np.maximum((ms_run_s - ms_rep_s) / m_per_run_s, 0.0)
                    if nk > 1
                    else ms_run_s / m_per_run_s
                )
                d_run_est[:, s_idx] = var_run_only / float(nr)
                d_within_item_est[:, s_idx] = (ms_rep_s if nk > 1 else ms_run_s) / float(nr * nk)
            else:
                df_run_s = 0.0
                ms_run_s = ms_rep_s
                v_mean_s = ms_rep_s / n_obs_s if nk > 1 else np.full(n_sims, 1e-8)
                d_run_est[:, s_idx] = 0.0
                d_within_item_est[:, s_idx] = ms_rep_s / float(nr * nk) if nk > 1 else np.full(n_sims, 1e-8)
        else:
            m_per_run_s = float(nk)
            m_per_run_sites[s_idx] = m_per_run_s
            if nr > 1:
                run_item_means = y_s.mean(axis=3)  # (M, ni, nr)
                df_run_s = float(ni * (nr - 1))
                ms_run_s = (
                    np.sum((run_item_means - item_means_s[:, :, None]) ** 2, axis=(1, 2))
                    * nk
                    / df_run_s
                )
                v_mean_s = ms_run_s / n_obs_s
                d_run_est[:, s_idx] = 0.0
                d_within_item_est[:, s_idx] = ms_run_s / float(nr * nk)
            else:
                df_run_s = 0.0
                ms_run_s = ms_rep_s
                v_mean_s = ms_rep_s / n_obs_s if nk > 1 else np.full(n_sims, 1e-8)
                d_run_est[:, s_idx] = 0.0
                d_within_item_est[:, s_idx] = ms_rep_s / float(nr * nk) if nk > 1 else np.full(n_sims, 1e-8)

        df_run_sites[s_idx] = df_run_s
        ms_run_site[:, s_idx] = ms_run_s
        v_mean_within_site[:, s_idx] = v_mean_s

    # Site×Item interaction & Across-item variance estimation
    var_si_hat = np.zeros(n_sims, dtype=float)
    ms_si_shared = np.zeros(n_sims, dtype=float)
    if design.pairing == "paired" and min_items > 1:
        shared_mat = np.stack([item_means_list[s][:, :min_items] for s in range(3)], axis=1)  # (M, 3, min_I)
        item_grand = shared_mat.mean(axis=1, keepdims=True)
        site_grand = shared_mat.mean(axis=2, keepdims=True)
        overall_grand = shared_mat.mean(axis=(1, 2), keepdims=True)
        resid_si = shared_mat - item_grand - site_grand + overall_grand
        df_si = float(2 * (min_items - 1))
        ms_si_shared = np.sum(resid_si ** 2, axis=(1, 2)) / df_si
        within_on_item_avg = np.mean(d_within_item_est, axis=1)
        var_si_hat = np.maximum(ms_si_shared - within_on_item_avg, 0.0)

    # Estimate across-item variance (needed for partial-overlap paired GLS)
    item_var_estimates = []
    for s_idx, sp in enumerate(sd_specs):
        if sp.n_items > 1:
            im = item_means_list[s_idx]
            ms_it_s = np.sum((im - im.mean(axis=1, keepdims=True)) ** 2, axis=1) / float(sp.n_items - 1)
            item_var_estimates.append(np.maximum(ms_it_s - d_within_item_est[:, s_idx] - var_si_hat, 0.0))
    var_item_hat = (
        np.mean(np.stack(item_var_estimates, axis=1), axis=1)
        if item_var_estimates
        else np.zeros(n_sims, dtype=float)
    )

    # Construct site contrast estimates (delta_B, delta_C) and 2x2 sampling covariance Sigma_hat
    if design.pairing == "paired" and not all_equal_items:
        # Exact 3-site GLS for partially overlapping paired items
        d_item_total = d_within_item_est + var_si_hat[:, None]
        # Floor for single-run single-rep sites using shared interaction MS
        for s_idx, sp in enumerate(sd_specs):
            if sp.n_runs == 1 and sp.n_reps == 1 and min_items > 1:
                d_item_total[:, s_idx] = np.maximum(ms_si_shared, 1e-12)
        mu_hat, cov_total = _solve_three_site_partial_paired_gls(
            item_means_list=item_means_list,
            d_item_site=d_item_total,
            d_run_site=d_run_est,
            var_item_hat=var_item_hat,
        )
        delta_hat_ba = mu_hat[:, 1] - mu_hat[:, 0]
        delta_hat_ca = mu_hat[:, 2] - mu_hat[:, 0]
        s11 = np.maximum(cov_total[:, 0, 0] + cov_total[:, 1, 1] - 2.0 * cov_total[:, 0, 1], 1e-12)
        s22 = np.maximum(cov_total[:, 0, 0] + cov_total[:, 2, 2] - 2.0 * cov_total[:, 0, 2], 1e-12)
        s12 = cov_total[:, 0, 0] - cov_total[:, 0, 1] - cov_total[:, 0, 2] + cov_total[:, 1, 2]
    else:
        delta_hat_ba = y_site_mean[:, 1] - y_site_mean[:, 0]
        delta_hat_ca = y_site_mean[:, 2] - y_site_mean[:, 0]

        v_site_total = np.zeros((n_sims, 3), dtype=float)
        if design.pairing == "paired":
            for s_idx, sp in enumerate(sd_specs):
                if sp.n_runs == 1 and sp.n_reps == 1 and min_items > 1:
                    v_site_total[:, s_idx] = ms_si_shared / float(sp.n_items)
                else:
                    v_site_total[:, s_idx] = v_mean_within_site[:, s_idx] + var_si_hat / float(sp.n_items)
        else:
            for s_idx, sp in enumerate(sd_specs):
                if sp.n_items > 1:
                    im = item_means_list[s_idx]
                    ms_it_s = np.sum((im - im.mean(axis=1, keepdims=True)) ** 2, axis=1) / float(sp.n_items - 1)
                    if design.run_structure == "crossed" and sp.n_runs > 1:
                        v_site_total[:, s_idx] = (ms_it_s / float(sp.n_items)) + d_run_est[:, s_idx]
                    else:
                        v_site_total[:, s_idx] = ms_it_s / float(sp.n_items)
                else:
                    v_site_total[:, s_idx] = v_mean_within_site[:, s_idx]

        v_site_total = np.maximum(v_site_total, 1e-12)
        vA, vB, vC = v_site_total[:, 0], v_site_total[:, 1], v_site_total[:, 2]
        s11 = vA + vB
        s22 = vA + vC
        s12 = vA

    # Effective degrees of freedom for Student-t marginal posterior
    _, df_ba_nom, _ = compute_pairwise_se_and_df(site_a, site_b, shared, design)
    _, df_ca_nom, _ = compute_pairwise_se_and_df(site_a, site_c, shared, design)
    df_post = max(min(df_ba_nom, df_ca_nom) * 1.25, 2.0)

    # Conjugate 2x2 Normal-Normal posterior update for delta = (delta_BA, delta_CA)^T:
    #   Prior:      delta ~ N(0, tau^2 * I_2),  precision P_0 = tau^-2 * I_2
    #   Likelihood: delta_hat | delta ~ N(delta, Sigma_hat)  (with Cov(BA, CA) = s12 > 0 via shared Site A)
    #   Posterior:  Q = Sigma_hat^-1 + P_0,  Sigma_post = Q^-1,  mu_post = Sigma_post @ Sigma_hat^-1 @ delta_hat
    # For the indirect contrast delta_CB = delta_CA - delta_BA = [-1, 1] @ delta:
    #   Var(delta_CB | y) = post_v11 + post_v22 - 2 * post_v12.
    tau = criteria.effective_prior_bias_sd()
    p0 = 1.0 / (tau ** 2)

    det_s = np.maximum(s11 * s22 - s12 ** 2, 1e-24)
    inv_s11 = s22 / det_s
    inv_s22 = s11 / det_s
    inv_s12 = -s12 / det_s

    q11 = inv_s11 + p0
    q22 = inv_s22 + p0
    q12 = inv_s12

    det_q = np.maximum(q11 * q22 - q12 ** 2, 1e-24)
    post_v11 = q22 / det_q
    post_v22 = q11 / det_q
    post_v12 = -q12 / det_q

    rhs1 = inv_s11 * delta_hat_ba + inv_s12 * delta_hat_ca
    rhs2 = inv_s12 * delta_hat_ba + inv_s22 * delta_hat_ca

    mu_post_ba = post_v11 * rhs1 + post_v12 * rhs2
    mu_post_ca = post_v12 * rhs1 + post_v22 * rhs2
    mu_post_cb = mu_post_ca - mu_post_ba

    sd_post_ba = np.sqrt(np.maximum(post_v11, 1e-18))
    sd_post_ca = np.sqrt(np.maximum(post_v22, 1e-18))
    sd_post_cb = np.sqrt(np.maximum(post_v11 + post_v22 - 2.0 * post_v12, 1e-18))

    L = criteria.lower_margin
    U = criteria.upper_margin
    thresh = criteria.rope_prob_threshold

    prob_ba = stats.t.cdf((U - mu_post_ba) / sd_post_ba, df=df_post) - stats.t.cdf(
        (L - mu_post_ba) / sd_post_ba, df=df_post
    )
    prob_ca = stats.t.cdf((U - mu_post_ca) / sd_post_ca, df=df_post) - stats.t.cdf(
        (L - mu_post_ca) / sd_post_ca, df=df_post
    )
    prob_cb = stats.t.cdf((U - mu_post_cb) / sd_post_cb, df=df_post) - stats.t.cdf(
        (L - mu_post_cb) / sd_post_cb, df=df_post
    )

    pass_ba = prob_ba >= thresh
    pass_ca = prob_ca >= thresh
    pass_cb = prob_cb >= thresh

    if criteria.three_way_mode == "all_pairwise":
        pass_mean = pass_ba & pass_ca & pass_cb
        per_comp = {
            lbl_ba: float(np.mean(pass_ba)),
            lbl_ca: float(np.mean(pass_ca)),
            lbl_cb: float(np.mean(pass_cb)),
        }
    else:
        pass_mean = pass_ba & pass_ca
        per_comp = {
            lbl_ba: float(np.mean(pass_ba)),
            lbl_ca: float(np.mean(pass_ca)),
        }

    mean_joint_power = float(np.mean(pass_mean))

    # Optional Bayesian precision check per site (using each site's exact IP variance & df)
    prec_power: float | None = None
    if criteria.include_precision_check:
        v_ip_hat = np.zeros((n_sims, 3), dtype=float)
        for s_idx, sp in enumerate(sd_specs):
            m_r = m_per_run_sites[s_idx]
            if df_run_sites[s_idx] > 0 and df_rep_sites[s_idx] > 0:
                v_ip_hat[:, s_idx] = (ms_run_site[:, s_idx] / m_r) + (1.0 - 1.0 / m_r) * ms_rep_site[:, s_idx]
            elif df_run_sites[s_idx] > 0:
                v_ip_hat[:, s_idx] = ms_run_site[:, s_idx] / m_r
            elif df_rep_sites[s_idx] > 0:
                v_ip_hat[:, s_idx] = ms_rep_site[:, s_idx]
            else:
                v_ip_hat[:, s_idx] = v_mean_within_site[:, s_idx] * float(sp.observations)

        v_ip_hat = np.maximum(v_ip_hat, 1e-12)
        _, _, _, df_ip_a = _site_mean_variance_and_df(site_a, design)
        _, _, _, df_ip_b = _site_mean_variance_and_df(site_b, design)
        _, _, _, df_ip_c = _site_mean_variance_and_df(site_c, design)

        # Jeffreys-prior Bayesian posterior for variance ratio:
        #   sigma_s^2 | v_hat_s ~ df_s * v_hat_s / chi2(df_s)  independently for s in {A, B, C}
        # Therefore (sigma_s^2 / sigma_A^2) / (v_hat_s / v_hat_A) ~ F(df_A, df_s), yielding:
        #   P(sigma_s / sigma_A < R_max | y) = F_cdf(R_max^2 / (v_hat_s / v_hat_A) | df_A, df_s).
        ratio_sq_ba = v_ip_hat[:, 1] / v_ip_hat[:, 0]
        ratio_sq_ca = v_ip_hat[:, 2] / v_ip_hat[:, 0]
        r_max_sq = criteria.max_sd_ratio ** 2

        p_prec_ba = stats.f.cdf(r_max_sq / ratio_sq_ba, df_ip_a, df_ip_b)
        p_prec_ca = stats.f.cdf(r_max_sq / ratio_sq_ca, df_ip_a, df_ip_c)
        prec_thresh = 1.0 - criteria.precision_alpha

        pass_prec = (p_prec_ba >= prec_thresh) & (p_prec_ca >= prec_thresh)
        prec_power = float(np.mean(pass_prec))
        overall_joint = float(np.mean(pass_mean & pass_prec))
    else:
        overall_joint = mean_joint_power

    return mean_joint_power, per_comp, prec_power, overall_joint


def analyze_three_way_power(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
) -> PowerResult:
    """Compute conditional power, assurance power, and operating characteristics for 3-way Bayesian LMM."""
    site_names = list(sites.keys())
    if len(site_names) < 3:
        raise ValueError("Three-way transfer requires three sites (A, B, and C).")
    design.validate(site_names[:3])
    site_a, site_b, site_c = sites[site_names[0]], sites[site_names[1]], sites[site_names[2]]
    sites_list = [site_a, site_b, site_c]

    se_ba, df_ba, notes_ba = compute_pairwise_se_and_df(site_a, site_b, shared, design)
    se_ca, df_ca, notes_ca = compute_pairwise_se_and_df(site_a, site_c, shared, design)
    se_cb, df_cb, notes_cb = compute_pairwise_se_and_df(site_b, site_c, shared, design)

    notes = list(dict.fromkeys(notes_ba + notes_ca + notes_cb))

    lbl_ba = f"{site_b.site_name} vs {site_a.site_name}"
    lbl_ca = f"{site_c.site_name} vs {site_a.site_name}"
    lbl_cb = f"{site_c.site_name} vs {site_b.site_name}"

    se_map = {lbl_ba: se_ba, lbl_ca: se_ca}
    df_map = {lbl_ba: df_ba, lbl_ca: df_ca}
    if criteria.three_way_mode == "all_pairwise":
        se_map[lbl_cb] = se_cb
        df_map[lbl_cb] = df_cb

    cond_mean_pwr, cond_per_comp, cond_prec_pwr, cond_joint = _simulate_three_way_bayesian_lmm_trials(
        sites_list=sites_list,
        shared=shared,
        criteria=criteria,
        design=design,
        bias_b=criteria.expected_bias_b,
        bias_c=criteria.expected_bias_c,
        use_prior_uncertainty=False,
        n_sims=criteria.n_mc_sims,
        seed=criteria.random_seed,
    )

    if criteria.use_assurance_power:
        assur_mean_pwr, assur_per_comp, assur_prec_pwr, assur_joint = _simulate_three_way_bayesian_lmm_trials(
            sites_list=sites_list,
            shared=shared,
            criteria=criteria,
            design=design,
            bias_b=criteria.expected_bias_b,
            bias_c=criteria.expected_bias_c,
            use_prior_uncertainty=True,
            n_sims=criteria.n_mc_sims,
            seed=criteria.random_seed + 101,
        )
        per_comp_out = assur_per_comp
        prec_out = assur_prec_pwr
        joint_out = assur_joint
    else:
        assur_mean_pwr = cond_mean_pwr
        per_comp_out = cond_per_comp
        prec_out = cond_prec_pwr
        joint_out = cond_joint

    boundary_rate, _, _, _ = _simulate_three_way_bayesian_lmm_trials(
        sites_list=sites_list,
        shared=shared,
        criteria=criteria,
        design=design,
        bias_b=criteria.upper_margin,
        bias_c=0.0,
        use_prior_uncertainty=False,
        n_sims=max(criteria.n_mc_sims // 2, 500),
        seed=criteria.random_seed + 999,
    )

    return PowerResult(
        design=design,
        transfer_type="three_way",
        conditional_power=float(cond_mean_pwr),
        assurance_power=float(assur_mean_pwr),
        precision_power=prec_out,
        joint_power=float(joint_out),
        se_by_comparison=se_map,
        df_by_comparison=df_map,
        power_by_comparison=per_comp_out,
        boundary_false_equiv_rate=float(boundary_rate),
        notes=notes,
    )


def analyze_power(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
) -> PowerResult:
    """Dispatch power analysis based on criteria.transfer_type."""
    if criteria.transfer_type == "two_way":
        return analyze_two_way_power(sites, shared, criteria, design)
    return analyze_three_way_power(sites, shared, criteria, design)


def generate_power_curve_vs_bias(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
    n_points: int = 19,
) -> pd.DataFrame:
    """Evaluate operating characteristic curve (power vs true site bias)."""
    lo = criteria.lower_margin * 1.15
    hi = criteria.upper_margin * 1.15
    biases = np.linspace(lo, hi, n_points)
    rows = []
    fast_criteria = EquivalenceCriteria(**criteria.__dict__)
    if criteria.transfer_type == "three_way":
        fast_criteria.n_mc_sims = min(criteria.n_mc_sims, 800)

    for b in biases:
        fast_criteria.expected_bias_b = float(b)
        if criteria.transfer_type == "three_way":
            fast_criteria.expected_bias_c = float(criteria.expected_bias_c)
        res = analyze_power(sites, shared, fast_criteria, design)
        rows.append(
            {
                "true_bias": float(b),
                "conditional_power": res.conditional_power,
                "assurance_power": res.assurance_power,
                "joint_power": res.joint_power,
            }
        )
    return pd.DataFrame(rows)


def search_candidate_designs(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    base_design: DesignSpec,
    item_range: Iterable[int],
    run_range: Iterable[int],
    rep_range: Iterable[int],
    optimize_scope: Literal["all_sites", "receiving_only"] = "all_sites",
) -> pd.DataFrame:
    """Grid-search candidate DoE configurations and rank efficient designs hitting target power.

    Args:
        optimize_scope:
            - "all_sites": sweeps balanced (n_items, n_runs, n_reps) across all sites.
            - "receiving_only": keeps Reference Site A fixed at base_design.for_site(site_A)
              and sweeps (n_items, n_runs, n_reps) for the receiving site(s) B (and C).
    """
    site_names = list(sites.keys())
    n_sites = 2 if criteria.transfer_type == "two_way" else 3
    active_names = site_names[:n_sites]
    ref_name = active_names[0]
    ref_fixed = base_design.for_site(ref_name)

    fast_criteria = EquivalenceCriteria(**criteria.__dict__)
    if criteria.transfer_type == "three_way":
        fast_criteria.n_mc_sims = min(criteria.n_mc_sims, 800)

    records = []
    for n_items in item_range:
        for n_runs in run_range:
            for n_reps in rep_range:
                if optimize_scope == "receiving_only":
                    rec_spec = SiteDesignSpec(n_items=int(n_items), n_runs=int(n_runs), n_reps=int(n_reps))
                    site_designs = {ref_name: ref_fixed}
                    for rec_name in active_names[1:]:
                        site_designs[rec_name] = rec_spec
                    cand = DesignSpec(
                        n_items=int(n_items),
                        n_runs=int(n_runs),
                        n_reps=int(n_reps),
                        pairing=base_design.pairing,
                        run_structure=base_design.run_structure,
                        item_prefix=base_design.item_prefix,
                        run_prefix=base_design.run_prefix,
                        analyst_names=base_design.analyst_names,
                        unbalanced=True,
                        site_designs=site_designs,
                    )
                    obs_per_rec = rec_spec.observations
                else:
                    cand = DesignSpec(
                        n_items=int(n_items),
                        n_runs=int(n_runs),
                        n_reps=int(n_reps),
                        pairing=base_design.pairing,
                        run_structure=base_design.run_structure,
                        item_prefix=base_design.item_prefix,
                        run_prefix=base_design.run_prefix,
                        analyst_names=base_design.analyst_names,
                        unbalanced=False,
                    )
                    obs_per_rec = cand.observations_per_site

                res = analyze_power(sites, shared, fast_criteria, cand)
                meets_target = res.joint_power >= criteria.target_power
                records.append(
                    {
                        "n_items": int(n_items),
                        "n_runs": int(n_runs),
                        "n_reps": int(n_reps),
                        "obs_per_site": obs_per_rec,
                        "total_obs": cand.total_observations(n_sites, active_names),
                        "unique_items": cand.total_unique_items(n_sites, active_names),
                        "conditional_power": res.conditional_power,
                        "assurance_power": res.assurance_power,
                        "precision_power": res.precision_power,
                        "joint_power": res.joint_power,
                        "meets_target": meets_target,
                        "max_se": max(res.se_by_comparison.values()),
                        "min_df": min(res.df_by_comparison.values()),
                        "optimize_scope": optimize_scope,
                    }
                )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(
            by=["meets_target", "total_obs", "joint_power"],
            ascending=[False, True, False],
        ).reset_index(drop=True)
    return df
