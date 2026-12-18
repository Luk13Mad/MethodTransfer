"""Power analysis engine for Two-Way (TOST) and Three-Way (Bayesian LMM ROPE) method transfers.

ARCHITECTURAL ROLE (Step 1 Planning Engine — pure NumPy/SciPy, no Streamlit/PyMC):
- Owns all prospective sample-size, power, precision-power, operating-characteristic,
  DoE grid-search, and contrast variance-budget calculations for balanced paired designs.
- MUST NOT import `pymc` or `streamlit`. Interactive sliders and grid searches evaluate hundreds
  to thousands of candidate designs per click and require sub-second latency.

CRITICAL PERFORMANCE & STATISTICAL INVARIANTS:
1. Exact TOST quadrature (`exact_tost_power_batch`): Uses 64-point vectorized Gauss-Legendre
   quadrature over the active chi-square support (< 1 ms for vectorized batches).
   DO NOT revert to scalar `scipy.integrate.quad` loops, which caused > 25 s Streamlit stalls.
2. Exact balanced paired contrast variance (`_pairwise_contrast_variance_batch`):
   Because all sites share the same items in balanced counts, across-item variance `item_sd^2`
   cancels out identically in site mean contrasts.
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
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from src.models import (
    DesignSpec,
    EquivalenceCriteria,
    PowerResult,
    SharedUncertainty,
    SiteUncertainty,
    compute_within_prior_scale,
)


def _effective_run_divisor(design: DesignSpec) -> int:
    return (
        design.n_runs
        if design.run_structure == "crossed"
        else design.n_items * design.n_runs
    )


def _site_residual_and_run_df(design: DesignSpec) -> tuple[float, float, float]:
    """Return (df_run_exp, df_rep_exp, m_per_run) for a single site layout.

    For crossed runs without an item x run interaction term, within-site repeatability
    degrees of freedom include both pure cell duplicates I*R*(K-1) and crossed (I-1)*(R-1)
    residuals: df_rep_exp = I*R*K - I - R + 1.
    """
    ni = design.n_items
    nr = design.n_runs
    nk = design.n_reps
    if design.run_structure == "crossed":
        df_run_exp = float(nr - 1) if nr > 1 else 0.0
        df_rep_exp = float(max(ni * nr * nk - ni - nr + 1, 0))
        m_per_run = float(ni * nk)
    else:
        df_run_exp = float(ni * (nr - 1)) if nr > 1 else 0.0
        df_rep_exp = float(ni * nr * (nk - 1)) if nk > 1 else 0.0
        m_per_run = float(nk)
    return df_run_exp, df_rep_exp, m_per_run


def _site_ip_df_batch(
    design: DesignSpec,
    v_run: np.ndarray,
    v_rep: np.ndarray,
) -> np.ndarray:
    """Vectorized Satterthwaite df for site intermediate precision variance (v_run + v_rep)."""
    df_run_exp, df_rep_exp, m_per_run = _site_residual_and_run_df(design)
    var_ip = v_run + v_rep
    if design.run_structure == "nested" and design.n_runs == 1:
        # Nested R=1 assigns 1 run per item: if v_run > 0, single-site IP variance is confounded with items
        return np.where(v_run > 0, 1.0, max(df_rep_exp, 1.0))
    if df_run_exp > 0 and df_rep_exp > 0:
        c1 = 1.0 / m_per_run
        c2 = 1.0 - c1
        ms1 = m_per_run * v_run + v_rep
        ms2 = v_rep
        denom = ((c1 * ms1) ** 2) / df_run_exp + ((c2 * ms2) ** 2) / df_rep_exp
        out = np.where(denom > 0, (var_ip ** 2) / np.maximum(denom, 1e-30), df_run_exp)
        return np.maximum(out, 1.0)
    if df_run_exp > 0:
        return np.full_like(var_ip, max(df_run_exp, 1.0), dtype=float)
    if df_rep_exp > 0:
        return np.full_like(var_ip, max(df_rep_exp, 1.0), dtype=float)
    fallback = float(max(design.observations_per_site - design.n_items, 1))
    return np.full_like(var_ip, fallback, dtype=float)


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
    s_run = site.run_sd.sd if sigma_run_override is None else sigma_run_override
    s_rep = site.rep_sd.sd if sigma_rep_override is None else sigma_rep_override
    v_run = s_run ** 2
    v_rep = s_rep ** 2

    n_items = design.n_items
    n_obs = design.observations_per_site
    r_eff = _effective_run_divisor(design)

    var_mean = (v_run / r_eff) + (v_rep / n_obs)
    df_run_exp, df_rep_exp, _ = _site_residual_and_run_df(design)

    # Effective df for var_mean
    if v_run > 0 and df_run_exp > 0:
        df_mean = df_run_exp
    elif v_run > 0 and df_run_exp == 0:
        # Under-identified between-run variance (crossed R=1 or nested I=1,R=1 while run_sd > 0)
        df_mean = 1.0
    else:
        if df_rep_exp > 0:
            df_mean = df_rep_exp
        else:
            df_mean = float(max(n_obs - n_items, 1))

    var_ip = v_run + v_rep
    df_ip = float(
        _site_ip_df_batch(
            design,
            np.array([v_run], dtype=float),
            np.array([v_rep], dtype=float),
        )[0]
    )

    return float(var_mean), float(max(df_mean, 1.0)), float(var_ip), float(max(df_ip, 1.0))


def _pairwise_contrast_variance_batch(
    design: DesignSpec,
    s_run_a: np.ndarray,
    s_rep_a: np.ndarray,
    s_run_b: np.ndarray,
    s_rep_b: np.ndarray,
    s_si: np.ndarray,
) -> np.ndarray:
    """Exact vectorized contrast variance of (mu_hat_B - mu_hat_A) for balanced paired designs.

    Across-item variability cancels out identically across shared items.
    """
    n_items = float(design.n_items)
    n_runs = float(design.n_runs)
    n_obs = float(design.observations_per_site)

    v_run_a = s_run_a ** 2
    v_rep_a = s_rep_a ** 2
    v_run_b = s_run_b ** 2
    v_rep_b = s_rep_b ** 2
    v_si = s_si ** 2

    if design.run_structure == "crossed":
        return (2.0 * v_si) / n_items + (v_run_a + v_run_b) / n_runs + (v_rep_a + v_rep_b) / n_obs
    return (2.0 * v_si) / n_items + (v_run_a + v_run_b) / (n_items * n_runs) + (v_rep_a + v_rep_b) / n_obs


def _is_single_run_unidentifiable(
    design: DesignSpec,
    s_run: float,
) -> bool:
    """Return True when between-run SD > 0 cannot be estimated from the site's design."""
    if s_run <= 0:
        return False
    if design.run_structure == "crossed":
        return design.n_runs == 1
    # Nested runs: each item has independent runs, so n_items >= 2 provides I distinct runs
    return design.n_items == 1 and design.n_runs == 1


def _pairwise_contrast_df_batch(
    design: DesignSpec,
    s_run_a: np.ndarray,
    s_rep_a: np.ndarray,
    s_run_b: np.ndarray,
    s_rep_b: np.ndarray,
    s_si: np.ndarray,
    total_var: np.ndarray,
) -> np.ndarray:
    """Vectorized exact orthogonal-MS Satterthwaite df for (mu_hat_B - mu_hat_A) in balanced paired designs."""
    v_run_a = s_run_a ** 2
    v_rep_a = s_rep_a ** 2
    v_run_b = s_run_b ** 2
    v_rep_b = s_rep_b ** 2
    v_si = s_si ** 2

    n_items = design.n_items
    n_runs = design.n_runs
    n_reps = design.n_reps
    obs_s = float(design.observations_per_site)

    df_run_s, df_rep_s, _ = _site_residual_and_run_df(design)

    # Pure paired t-test reduction: 1 obs per item per site (n_items >= 2)
    if n_runs == 1 and n_reps == 1 and n_items >= 2:
        return np.full_like(total_var, float(n_items - 1), dtype=float)

    fallback_df = float(max(2 * design.observations_per_site - 2, 1))
    df_si = float(max(n_items - 1, 1))
    has_si = v_si > 0
    df_e_safe = df_rep_s if df_rep_s > 0 else float(max(int(obs_s) - n_items, 1))

    if design.run_structure == "nested":
        # In nested paired designs, item differences d_i = ybar_Bi - ybar_Ai absorb
        # site×item AND (when R=1) nested run variance across the I shared items on df = I - 1.
        m_si_tot = (
            (2.0 * v_si) / float(n_items)
            + (v_run_a + v_run_b) / float(n_items * n_runs)
            + (v_rep_a + v_rep_b) / obs_s
        )
        m_ra = v_run_a / float(n_items * n_runs) + v_rep_a / obs_s
        m_rb = v_run_b / float(n_items * n_runs) + v_rep_b / obs_s
        m_ea = v_rep_a / obs_s
        m_eb = v_rep_b / obs_s

        d_no_si_a = np.where(
            v_run_a > 0,
            (m_ra ** 2) / max(df_run_s, 1.0),
            (m_ea ** 2) / df_e_safe,
        )
        d_no_si_b = np.where(
            v_run_b > 0,
            (m_rb ** 2) / max(df_run_s, 1.0),
            (m_eb ** 2) / df_e_safe,
        )
        nested_item_level = has_si | ((n_runs == 1) & (n_items >= 2) & ((v_run_a > 0) | (v_run_b > 0)))
        denom = np.where(nested_item_level, (m_si_tot ** 2) / df_si, d_no_si_a + d_no_si_b)
    else:
        # Crossed paired exact independent-MS linear combination:
        #   Var(delta_hat) = E[M_rA + M_rB + M_si - M_eA - M_eB]
        # where:
        #   M_rA = v_run_a / R + v_rep_a / N   (df = R - 1)
        #   M_rB = v_run_b / R + v_rep_b / N   (df = R - 1)
        #   M_si = 2*v_si/I + v_rep_a/N + v_rep_b/N   (df = I - 1)
        #   M_eA = v_rep_a / N                 (df = df_rep)
        #   M_eB = v_rep_b / N                 (df = df_rep)
        m_ea = v_rep_a / obs_s
        m_eb = v_rep_b / obs_s
        m_ra = v_run_a / float(n_runs) + m_ea
        m_rb = v_run_b / float(n_runs) + m_eb
        m_si = (2.0 * v_si) / float(n_items) + m_ea + m_eb

        has_ra = v_run_a > 0
        has_rb = v_run_b > 0

        d_a = np.where(
            has_ra,
            (m_ra ** 2) / max(df_run_s, 1.0)
            + np.where(has_si & (df_rep_s > 0), (m_ea ** 2) / df_e_safe, 0.0),
            np.where(has_si, 0.0, (m_ea ** 2) / df_e_safe),
        )
        d_b = np.where(
            has_rb,
            (m_rb ** 2) / max(df_run_s, 1.0)
            + np.where(has_si & (df_rep_s > 0), (m_eb ** 2) / df_e_safe, 0.0),
            np.where(has_si, 0.0, (m_eb ** 2) / df_e_safe),
        )
        d_si_part = np.where(has_si, (m_si ** 2) / df_si, 0.0)
        denom = d_a + d_b + d_si_part

    df_eff = np.where(
        (total_var > 0) & (denom > 1e-30),
        (total_var ** 2) / np.maximum(denom, 1e-30),
        fallback_df,
    )
    max_df = float(max(2 * design.observations_per_site - 2, 1))
    return np.clip(df_eff, 1.0, max_df)


def compute_pairwise_se_and_df(
    site_ref: SiteUncertainty,
    site_rec: SiteUncertainty,
    shared: SharedUncertainty,
    design: DesignSpec,
    overrides: dict[str, float] | None = None,
) -> tuple[float, float, list[str]]:
    """Compute exact standard error and orthogonal-MS Satterthwaite df for (mean_rec - mean_ref)."""
    ov = overrides or {}
    notes: list[str] = []

    s_run_1 = ov.get("run_ref", site_ref.run_sd.sd)
    s_rep_1 = ov.get("rep_ref", site_ref.rep_sd.sd)
    s_run_2 = ov.get("run_rec", site_rec.run_sd.sd)
    s_rep_2 = ov.get("rep_rec", site_rec.rep_sd.sd)
    s_si = ov.get("site_by_item", shared.site_by_item_sd.sd)

    if _is_single_run_unidentifiable(design, s_run_1):
        notes.append(
            f"Warning ({site_ref.site_name}): n_runs = 1 while between-run SD > 0. "
            "A single run's shift is confounded with site bias and cannot be estimated from this study alone; "
            "increase n_runs >= 2 for standalone equivalence."
        )
    if _is_single_run_unidentifiable(design, s_run_2):
        notes.append(
            f"Warning ({site_rec.site_name}): n_runs = 1 while between-run SD > 0. "
            "A single run's shift is confounded with site bias and cannot be estimated from this study alone; "
            "increase n_runs >= 2 for standalone equivalence."
        )
    if s_si > 0 and design.n_items == 1:
        notes.append(
            "Warning: Site×Item SD > 0 requires >= 2 shared items to estimate interaction."
        )

    a_run1 = np.array([s_run_1], dtype=float)
    a_rep1 = np.array([s_rep_1], dtype=float)
    a_run2 = np.array([s_run_2], dtype=float)
    a_rep2 = np.array([s_rep_2], dtype=float)
    a_si = np.array([s_si], dtype=float)

    total_var_arr = _pairwise_contrast_variance_batch(
        design=design,
        s_run_a=a_run1,
        s_rep_a=a_rep1,
        s_run_b=a_run2,
        s_rep_b=a_rep2,
        s_si=a_si,
    )
    total_var = float(total_var_arr[0])

    if total_var <= 0:
        fallback_df = float(max(2 * design.observations_per_site - 2, 1))
        return 1e-9, fallback_df, notes

    df_eff = float(
        _pairwise_contrast_df_batch(
            design=design,
            s_run_a=a_run1,
            s_rep_a=a_rep1,
            s_run_b=a_run2,
            s_rep_b=a_rep2,
            s_si=a_si,
            total_var=total_var_arr,
        )[0]
    )

    return float(math.sqrt(total_var)), float(max(df_eff, 1.0)), notes


def compute_contrast_variance_budget(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
) -> pd.DataFrame:
    """Decompose planned contrast variance Var(delta_hat) into exact component shares (%)."""
    site_names = list(sites.keys())
    if criteria.transfer_type == "two_way":
        pairs = [(site_names[0], site_names[1])]
    else:
        pairs = [(site_names[0], site_names[1]), (site_names[0], site_names[2])]
        if criteria.three_way_mode == "all_pairwise":
            pairs.append((site_names[1], site_names[2]))

    r_eff = float(_effective_run_divisor(design))
    n_obs = float(design.observations_per_site)
    n_items = float(design.n_items)
    v_si = shared.site_by_item_sd.sd ** 2

    rows = []
    for ref_name, rec_name in pairs:
        s_ref, s_rec = sites[ref_name], sites[rec_name]
        c_run = (s_ref.run_sd.sd ** 2 + s_rec.run_sd.sd ** 2) / r_eff
        c_rep = (s_ref.rep_sd.sd ** 2 + s_rec.rep_sd.sd ** 2) / n_obs
        c_si = (2.0 * v_si) / n_items
        v_tot = c_run + c_rep + c_si

        if v_tot <= 1e-18:
            pct_run = pct_rep = pct_si = 0.0
        else:
            pct_run = 100.0 * c_run / v_tot
            pct_rep = 100.0 * c_rep / v_tot
            pct_si = 100.0 * c_si / v_tot

        rows.append(
            {
                "Comparison": f"{rec_name} vs {ref_name}",
                "Total Var": v_tot,
                "Planned SE": math.sqrt(max(v_tot, 0.0)),
                "Between-Run (%)": pct_run,
                "Repeatability (%)": pct_rep,
                "Site × Item (%)": pct_si,
            }
        )
    return pd.DataFrame(rows)


_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def exact_tost_power_batch(
    delta: float,
    lower_margin: float,
    upper_margin: float,
    se_arr: np.ndarray,
    df: float | np.ndarray,
    alpha: float = 0.05,
) -> np.ndarray:
    """Vectorized exact TOST power via 64-point Gauss-Legendre quadrature over W = sqrt(chi2(df)/df).

    Statistical derivation (Owen, 1965; Schuirmann, 1987; Phillips, 1990):
      Let Z = (delta_hat - delta)/SE ~ N(0, 1) and W = SE_hat/SE = sqrt(X / df) with X ~ chi2(df),
      independent of Z. TOST rejects both one-sided nulls iff:
          z_L + t_crit * W  <  Z  <  z_U - t_crit * W
      where z_L = (L - delta)/SE, z_U = (U - delta)/SE, and W < W_max = (U - L)/(2 * t_crit * SE).
      Integrating directly over W (rather than X) eliminates the x^(df/2 - 1) singularity at x = 0
      when df < 2, because f_W(w) proportional to w^(df - 1) * exp(-df * w^2 / 2) is C^infinity
      smooth on [0, inf) for all df >= 1. Supports both scalar and per-element array `df`.
    """
    se = np.asarray(se_arr, dtype=float)
    df_arr = np.broadcast_to(np.asarray(df, dtype=float), se.shape).copy()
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
    df_pos = np.maximum(df_arr[pos_mask], 1.0)
    t_crit = stats.t.ppf(1.0 - alpha, df_pos)
    z_u = (upper_margin - delta) / se_pos
    z_l = (lower_margin - delta) / se_pos

    res_pos = np.zeros_like(se_pos, dtype=float)

    # Large-df normal limit
    large_df = df_pos > 500.0
    if np.any(large_df):
        p_norm = stats.norm.cdf(z_u[large_df] - t_crit[large_df]) - stats.norm.cdf(
            z_l[large_df] + t_crit[large_df]
        )
        res_pos[large_df] = np.clip(p_norm, 0.0, 1.0)

    fin_df = ~large_df
    if np.any(fin_df):
        se_f = se_pos[fin_df]
        df_f = df_pos[fin_df]
        tc_f = t_crit[fin_df]
        zu_f = z_u[fin_df]
        zl_f = z_l[fin_df]

        w_max = (upper_margin - lower_margin) / (2.0 * tc_f * se_f)
        w_lo = np.where(df_f > 2.0, np.sqrt(stats.chi2.ppf(1e-10, df_f) / df_f), 0.0)
        w_chi_hi = np.sqrt(stats.chi2.ppf(1.0 - 1e-10, df_f) / df_f)
        w_hi = np.minimum(w_max, w_chi_hi)

        valid = w_hi > w_lo
        if np.any(valid):
            w_lo_v = w_lo[valid]
            w_hi_v = w_hi[valid]
            df_v = df_f[valid, None]
            tc_v = tc_f[valid, None]
            zu_v = zu_f[valid, None]
            zl_v = zl_f[valid, None]

            half_span = 0.5 * (w_hi_v - w_lo_v)
            mid = 0.5 * (w_hi_v + w_lo_v)
            w_grid = mid[:, None] + half_span[:, None] * _GL_NODES[None, :]  # (M, 64)

            prob_z = np.maximum(
                stats.norm.cdf(zu_v - tc_v * w_grid) - stats.norm.cdf(zl_v + tc_v * w_grid),
                0.0,
            )
            half_df = 0.5 * df_v
            log_f_w = (
                math.log(2.0)
                + half_df * np.log(half_df)
                - special.gammaln(half_df)
                + (df_v - 1.0) * np.log(np.maximum(w_grid, 1e-300))
                - half_df * (w_grid ** 2)
            )
            pdf_w = np.exp(log_f_w)
            integral = half_span * np.sum(prob_z * pdf_w * _GL_WEIGHTS[None, :], axis=1)

            res_fin = np.zeros_like(se_f, dtype=float)
            res_fin[valid] = np.clip(integral, 0.0, 1.0)
            res_pos[fin_df] = res_fin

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


def compute_mls_variance_ratio_ucb_sq(
    num_terms: list[tuple[float | np.ndarray, float]],
    den_terms: list[tuple[float | np.ndarray, float]],
    alpha: float = 0.05,
) -> np.ndarray | float:
    """Modified Large Sample (Burdick & Graybill / Ting et al., 1990) UCB on a variance ratio.

    Computes the one-sided (1 - alpha) upper confidence bound on
        theta_num / theta_den = (sum_i c_{1,i} E[MS_{1,i}]) / (sum_j c_{2,j} E[MS_{2,j}])
    where each tuple in `num_terms` is (a_i = c_{1,i} * MS_{1,i}, df_i) and each tuple in
    `den_terms` is (b_j = c_{2,j} * MS_{2,j}, df_j). Supports both scalar floats and vectorized
    1D NumPy arrays. Reduces to the exact single F-test when both lists have length 1.
    """
    a_vals = [t[0] for t in num_terms]
    df_a = [float(max(t[1], 1.0)) for t in num_terms]
    b_vals = [t[0] for t in den_terms]
    df_b = [float(max(t[1], 1.0)) for t in den_terms]

    sum_a = sum(a_vals)
    sum_b = sum(b_vals)

    if len(a_vals) == 1 and len(b_vals) == 1:
        f_ucb = float(stats.f.ppf(1.0 - alpha, df_b[0], df_a[0]))
        return (a_vals[0] / np.maximum(b_vals[0], 1e-30)) * f_ucb

    h_list = [d / float(stats.chi2.ppf(alpha, d)) - 1.0 for d in df_a]
    g_list = [1.0 - d / float(stats.chi2.ppf(1.0 - alpha, d)) for d in df_b]

    q2 = (sum_b ** 2) - sum((g ** 2) * (bt ** 2) for g, bt in zip(g_list, b_vals))
    q0 = (sum_a ** 2) - sum((h ** 2) * (at ** 2) for h, at in zip(h_list, a_vals))

    cross = 0.0
    for hi, di, at in zip(h_list, df_a, a_vals):
        for gj, dj, bt in zip(g_list, df_b, b_vals):
            f_ij = float(stats.f.ppf(1.0 - alpha, dj, di))
            h_ij = ((f_ij - 1.0) ** 2 - (hi ** 2) - (gj ** 2) * (f_ij ** 2)) / f_ij
            cross = cross + h_ij * at * bt

    q1 = 2.0 * sum_a * sum_b + cross
    disc = np.maximum(q1 ** 2 - 4.0 * q2 * q0, 0.0)
    return (q1 + np.sqrt(disc)) / np.maximum(2.0 * q2, 1e-30)


def compute_mls_precision_test(
    num_terms: list[tuple[float, float]],
    den_terms: list[tuple[float, float]],
    max_sd_ratio: float,
    alpha: float = 0.05,
) -> tuple[float, float, float, bool]:
    """Evaluate Burdick-Graybill MLS precision ratio test H0: sigma_rec / sigma_ref >= R_max.

    Returns:
        (sd_ratio_est, sd_ratio_ucb, p_prec, passed_prec)
    """
    var_rec = max(sum(float(a) for a, _ in num_terms), 0.0)
    var_ref = max(sum(float(b) for b, _ in den_terms), 0.0)
    if var_ref <= 0.0:
        est = float("inf") if var_rec > 0.0 else 1.0
        ucb = est
        p_val = 1.0 if var_rec > 0.0 else 0.0
        return est, ucb, p_val, bool(var_rec == 0.0)

    sd_ratio_est = math.sqrt(var_rec / var_ref)
    if var_rec <= 0.0:
        return 0.0, 0.0, 0.0, True

    if len(num_terms) == 1 and len(den_terms) == 1:
        df_a = float(max(num_terms[0][1], 1.0))
        df_b = float(max(den_terms[0][1], 1.0))
        f_ucb = float(stats.f.ppf(1.0 - alpha, df_b, df_a))
        sd_ratio_ucb = sd_ratio_est * math.sqrt(f_ucb)
        p_prec = float(stats.f.cdf((sd_ratio_est / max_sd_ratio) ** 2, df_a, df_b))
        return sd_ratio_est, sd_ratio_ucb, p_prec, bool(sd_ratio_ucb < max_sd_ratio)

    ucb_sq = float(compute_mls_variance_ratio_ucb_sq(num_terms, den_terms, alpha))
    sd_ratio_ucb = math.sqrt(max(ucb_sq, 0.0))
    passed_prec = bool(sd_ratio_ucb < max_sd_ratio)

    r_sq_max = max_sd_ratio ** 2
    max_alpha_pos = min(
        1.0 - float(stats.chi2.cdf(max(df_j, 1.0), max(df_j, 1.0))) for _, df_j in den_terms
    )
    max_beta_pos = min(
        1.0 - float(stats.chi2.cdf(max(df_i, 1.0), max(df_i, 1.0))) for _, df_i in num_terms
    )
    alpha_cap = max(min(0.49, 0.95 * max_alpha_pos), 1e-6)
    beta_cap = max(min(0.49, 0.95 * max_beta_pos), 1e-6)

    if float(compute_mls_variance_ratio_ucb_sq(num_terms, den_terms, alpha_cap)) < r_sq_max:
        if float(compute_mls_variance_ratio_ucb_sq(num_terms, den_terms, 1e-12)) <= r_sq_max:
            p_prec = 1e-12
        else:
            p_prec = float(
                optimize.brentq(
                    lambda a: float(compute_mls_variance_ratio_ucb_sq(num_terms, den_terms, a)) - r_sq_max,
                    1e-12,
                    alpha_cap,
                    xtol=1e-9,
                )
            )
    elif 1.0 / max(float(compute_mls_variance_ratio_ucb_sq(den_terms, num_terms, beta_cap)), 1e-30) > r_sq_max:
        if 1.0 / max(float(compute_mls_variance_ratio_ucb_sq(den_terms, num_terms, 1e-12)), 1e-30) >= r_sq_max:
            p_prec = 1.0 - 1e-12
        else:
            beta_star = float(
                optimize.brentq(
                    lambda b: 1.0 / max(float(compute_mls_variance_ratio_ucb_sq(den_terms, num_terms, b)), 1e-30)
                    - r_sq_max,
                    1e-12,
                    beta_cap,
                    xtol=1e-9,
                )
            )
            p_prec = 1.0 - beta_star
    else:
        df_num_eff = (var_rec ** 2) / max(sum((a ** 2) / max(df_i, 1.0) for a, df_i in num_terms), 1e-30)
        df_den_eff = (var_ref ** 2) / max(sum((b ** 2) / max(df_j, 1.0) for b, df_j in den_terms), 1e-30)
        p_satt = float(stats.f.cdf((sd_ratio_est / max_sd_ratio) ** 2, df_num_eff, df_den_eff))
        lo_p = min(alpha_cap, 1.0 - beta_cap)
        hi_p = max(alpha_cap, 1.0 - beta_cap)
        p_prec = float(np.clip(p_satt, lo_p, hi_p))

    return sd_ratio_est, sd_ratio_ucb, p_prec, passed_prec


def precision_ratio_power(
    sd_ref: float,
    sd_rec: float,
    df_ref: float,
    df_rec: float,
    max_sd_ratio: float,
    alpha: float = 0.05,
) -> float:
    """Exact power of one-sided F-test for H0: sigma_rec / sigma_ref >= max_sd_ratio."""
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


def _simulate_two_way_reml_and_mls(
    site_a: SiteUncertainty,
    site_b: SiteUncertainty,
    shared: SharedUncertainty,
    design: DesignSpec,
    lower_margin: float,
    upper_margin: float,
    bias_b: float,
    alpha: float,
    include_precision_check: bool,
    max_sd_ratio: float,
    precision_alpha: float,
    precision_identifiable: bool,
    n_sims: int,
    seed: int,
) -> tuple[float, float, float | None, float]:
    """Vectorized orthogonal-MS REML-analog TOST + MLS precision simulation for balanced paired 2-way designs."""
    rng = np.random.default_rng(seed)
    ni, nr, nk = design.n_items, design.n_runs, design.n_reps
    n_obs = float(design.observations_per_site)
    df_run, df_rep, m_run = _site_residual_and_run_df(design)
    r_eff = float(_effective_run_divisor(design))
    nested_r1 = (design.run_structure == "nested") and (nr == 1) and (ni >= 2)
    has_si_mod = (ni >= 2) and (nr * nk >= 2) and (not nested_r1)
    df_si = float(max(ni - 1, 1))

    s_run_a, s_rep_a = site_a.run_sd.sd, site_a.rep_sd.sd
    s_run_b, s_rep_b = site_b.run_sd.sd, site_b.rep_sd.sd
    s_si = shared.site_by_item_sd.sd

    if design.run_structure == "crossed":
        v_true = (
            (2.0 * s_si ** 2) / float(ni)
            + (s_run_a ** 2 + s_run_b ** 2) / float(nr)
            + (s_rep_a ** 2 + s_rep_b ** 2) / n_obs
        )
        within_item_true = (s_rep_a ** 2 + s_rep_b ** 2) / float(nr * nk)
    else:
        v_true = (
            (2.0 * s_si ** 2) / float(ni)
            + (s_run_a ** 2 + s_run_b ** 2) / float(ni * nr)
            + (s_rep_a ** 2 + s_rep_b ** 2) / n_obs
        )
        within_item_true = (s_run_a ** 2 + s_run_b ** 2) / float(nr) + (s_rep_a ** 2 + s_rep_b ** 2) / float(nr * nk)

    if v_true <= 1e-18:
        in_mean = float(lower_margin < bias_b < upper_margin)
        prec_ok = 1.0 if include_precision_check and precision_identifiable else (0.0 if include_precision_check else None)
        joint_ok = in_mean * (prec_ok if prec_ok is not None else 1.0)
        return in_mean, 0.0, prec_ok, joint_ok

    def _run_batch(true_delta: float, sim_rng: np.random.Generator, m_sims: int) -> tuple[np.ndarray, np.ndarray | None]:
        delta_hat = sim_rng.normal(true_delta, math.sqrt(v_true), size=m_sims)
        ms_rep = []
        ms_run = []
        for sr, sp in [(s_run_a, s_rep_a), (s_run_b, s_rep_b)]:
            rep_s = (sp ** 2) * sim_rng.chisquare(df_rep, size=m_sims) / df_rep if df_rep > 0 else np.zeros(m_sims)
            if df_run > 0:
                run_s = (m_run * (sr ** 2) + sp ** 2) * sim_rng.chisquare(df_run, size=m_sims) / df_run
            else:
                run_s = rep_s.copy()
            ms_rep.append(rep_s)
            ms_run.append(run_s)

        if ni >= 2 and (has_si_mod or nested_r1):
            ms_si = (2.0 * (s_si ** 2) + within_item_true) * sim_rng.chisquare(df_si, size=m_sims) / df_si
        else:
            ms_si = np.zeros(m_sims, dtype=float)

        if nested_r1 and nk >= 2:
            # Nested R=1, I>=2, K>=2: Tab 4 REML omits collinear si_var and fits per-site run_var
            # from the I-1 item contrasts vs within-cell ms_rep (collapsing to pooled df if MS_si <= within).
            within_nested_rep = (ms_rep[0] + ms_rep[1]) / float(nk)
            active_nested_run = ms_si > within_nested_rep
            df_rep_pair = ((ms_rep[0] + ms_rep[1]) ** 2) / np.maximum(
                (ms_rep[0] ** 2 + ms_rep[1] ** 2) / df_rep, 1e-30
            )
            df_pool_nested = df_si + df_rep_pair
            v_pool_nested = (df_si * ms_si + df_rep_pair * within_nested_rep) / df_pool_nested
            v_hat_tot = np.where(active_nested_run, ms_si / float(ni), v_pool_nested / float(ni))
            df_hat = np.where(active_nested_run, df_si, df_pool_nested)
        else:
            v_run_hat = [np.zeros(m_sims, dtype=float), np.zeros(m_sims, dtype=float)]
            v_rep_hat = [np.zeros(m_sims, dtype=float), np.zeros(m_sims, dtype=float)]
            df_site_m = [np.zeros(m_sims, dtype=float), np.zeros(m_sims, dtype=float)]
            within_item_hat = np.zeros(m_sims, dtype=float)

            for s in range(2):
                if df_run > 0 and df_rep > 0:
                    active_run = ms_run[s] > ms_rep[s]
                    v_run_hat[s] = np.where(active_run, (ms_run[s] - ms_rep[s]) / m_run, 0.0)
                    v_rep_hat[s] = np.where(
                        active_run,
                        ms_rep[s],
                        (df_run * ms_run[s] + df_rep * ms_rep[s]) / (df_run + df_rep),
                    )
                    df_site_m[s] = np.where(active_run, df_run, df_run + df_rep)
                elif df_run > 0:
                    v_run_hat[s] = ms_run[s] / m_run
                    v_rep_hat[s] = np.zeros(m_sims, dtype=float)
                    df_site_m[s] = np.full(m_sims, df_run, dtype=float)
                else:
                    v_rep_hat[s] = ms_rep[s]
                    df_site_m[s] = np.full(m_sims, max(df_rep, 1.0), dtype=float)

                if design.run_structure == "crossed":
                    within_item_hat += v_rep_hat[s] / float(nr * nk)
                else:
                    within_item_hat += v_run_hat[s] / float(nr) + v_rep_hat[s] / float(nr * nk)

            if has_si_mod:
                active_si = ms_si > within_item_hat
                v_si_hat = np.where(active_si, 0.5 * (ms_si - within_item_hat), 0.0)
                v_si_term = (2.0 * v_si_hat) / float(ni)
            else:
                active_si = np.zeros(m_sims, dtype=bool)
                v_si_term = np.zeros(m_sims, dtype=float)

            v_s_part = [v_run_hat[s] / r_eff + v_rep_hat[s] / n_obs for s in range(2)]
            v_hat_tot = np.maximum(v_s_part[0] + v_s_part[1] + v_si_term, 1e-18)

            den_exact = np.where(active_si, ((ms_si / float(ni)) ** 2) / df_si, 0.0)
            for s in range(2):
                if design.run_structure == "crossed":
                    if df_run > 0 and df_rep > 0:
                        c_si_run_active = ((ms_run[s] / n_obs) ** 2) / df_run + ((v_rep_hat[s] / n_obs) ** 2) / df_rep
                        den_s = np.where(
                            active_si,
                            np.where(ms_run[s] > ms_rep[s], c_si_run_active, 0.0),
                            (v_s_part[s] ** 2) / df_site_m[s],
                        )
                    else:
                        c_si_k1 = ((ms_run[s] / n_obs) ** 2) / max(df_run, 1.0)
                        den_s = np.where(active_si, c_si_k1 if df_run > 0 else 0.0, (v_s_part[s] ** 2) / df_site_m[s])
                else:
                    den_s = np.where(active_si, 0.0, (v_s_part[s] ** 2) / df_site_m[s])
                den_exact = den_exact + den_s

            max_df = float(max(2 * design.observations_per_site - 2, 1))
            df_hat = np.clip((v_hat_tot ** 2) / np.maximum(den_exact, 1e-30), 1.0, max_df)

        se_hat = np.sqrt(np.maximum(v_hat_tot, 1e-18))
        t_crit = stats.t.ppf(1.0 - alpha, df_hat)
        pass_m = ((delta_hat - t_crit * se_hat) > lower_margin) & ((delta_hat + t_crit * se_hat) < upper_margin)

        pass_p: np.ndarray | None = None
        if include_precision_check:
            if not precision_identifiable:
                pass_p = np.zeros(m_sims, dtype=bool)
            elif df_run > 0 and df_rep > 0:
                c1 = 1.0 / m_run
                c2 = 1.0 - c1
                ucb_sq = compute_mls_variance_ratio_ucb_sq(
                    num_terms=[(c1 * ms_run[1], df_run), (c2 * ms_rep[1], df_rep)],
                    den_terms=[(c1 * ms_run[0], df_run), (c2 * ms_rep[0], df_rep)],
                    alpha=precision_alpha,
                )
                pass_p = np.asarray(ucb_sq < (max_sd_ratio ** 2), dtype=bool)
            elif df_run > 0:
                ucb_sq = compute_mls_variance_ratio_ucb_sq(
                    num_terms=[(ms_run[1], df_run)],
                    den_terms=[(ms_run[0], df_run)],
                    alpha=precision_alpha,
                )
                pass_p = np.asarray(ucb_sq < (max_sd_ratio ** 2), dtype=bool)
            elif df_rep > 0:
                ucb_sq = compute_mls_variance_ratio_ucb_sq(
                    num_terms=[(ms_rep[1], df_rep)],
                    den_terms=[(ms_rep[0], df_rep)],
                    alpha=precision_alpha,
                )
                pass_p = np.asarray(ucb_sq < (max_sd_ratio ** 2), dtype=bool)
            else:
                pass_p = np.zeros(m_sims, dtype=bool)

        return pass_m, pass_p

    pass_m_alt, pass_p_alt = _run_batch(bias_b, rng, n_sims)
    cond_pwr = float(np.mean(pass_m_alt))
    if include_precision_check:
        assert pass_p_alt is not None
        prec_pwr: float | None = float(np.mean(pass_p_alt))
        joint_pwr = float(np.mean(pass_m_alt & pass_p_alt))
    else:
        prec_pwr = None
        joint_pwr = cond_pwr

    n_bnd = max(n_sims // 2, 1000)
    pm_hi, _ = _run_batch(upper_margin, np.random.default_rng(seed + 701), n_bnd)
    pm_lo, _ = _run_batch(lower_margin, np.random.default_rng(seed + 702), n_bnd)
    bnd_rate = float(max(np.mean(pm_hi), np.mean(pm_lo)))

    return cond_pwr, bnd_rate, prec_pwr, joint_pwr


def analyze_two_way_power(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
) -> PowerResult:
    """Compute mean equivalence power and optional MLS precision power for balanced paired 2-way TOST."""
    site_names = list(sites.keys())
    if len(site_names) != 2:
        raise ValueError("Two-way transfer requires exactly two sites.")
    design.validate()
    site_a = sites[site_names[0]]
    site_b = sites[site_names[1]]
    comp_label = f"{site_b.site_name} vs {site_a.site_name}"

    if design.observations_per_site == 1:
        return PowerResult(
            design=design,
            transfer_type="two_way",
            conditional_power=0.0,
            precision_power=0.0 if criteria.include_precision_check else None,
            joint_power=0.0,
            se_by_comparison={comp_label: float("nan")},
            df_by_comparison={comp_label: 0.0},
            power_by_comparison={comp_label: 0.0},
            boundary_false_equiv_rate=0.0,
            notes=[
                "Unidentifiable design: 1 observation per site (I=1, R=1, K=1) provides 0 residual "
                "degrees of freedom to estimate measurement error — equivalence cannot be tested."
            ],
        )

    se_cond, df_cond, notes = compute_pairwise_se_and_df(site_a, site_b, shared, design)
    for su in (site_a, site_b):
        if su.run_rep_confounded and su.run_sd.sd == 0.0:
            notes.append(
                f"Warning ({su.site_name}): Historical nested data had K=1 replicate per item-run "
                "(between-run and repeatability variance confounded into IP with run_sd=0). "
                "Assign a conservative Between-Run share before finalizing your DoE."
            )

    # Hard unidentifiability guard 1: single shared item (I=1) with Site×Item SD > 0
    if design.n_items == 1 and shared.site_by_item_sd.sd > 0.0:
        notes.append(
            "Unidentifiable standalone 2-way TOST: 1 shared item (I = 1) with Site×Item SD > 0 "
            "confounds item-specific matrix bias with fixed site bias. Increase n_items >= 2."
        )
        return PowerResult(
            design=design,
            transfer_type="two_way",
            conditional_power=0.0,
            precision_power=0.0 if criteria.include_precision_check else None,
            joint_power=0.0,
            se_by_comparison={comp_label: float(se_cond)},
            df_by_comparison={comp_label: 0.0},
            power_by_comparison={comp_label: 0.0},
            boundary_false_equiv_rate=None,
            notes=notes,
        )

    # Hard unidentifiability guard 2: R=1 crossed (or nested I=1,R=1) with Between-Run SD > 0
    if _is_single_run_unidentifiable(design, site_a.run_sd.sd) or _is_single_run_unidentifiable(
        design, site_b.run_sd.sd
    ):
        notes.append(
            "Unidentifiable standalone 2-way TOST: a single run with Between-Run SD > 0 confounds "
            "run drift with site bias, so frequentist TOST cannot control Type I error. "
            "Increase n_runs >= 2 (or set Between-Run SD = 0 if drift is genuinely negligible)."
        )
        return PowerResult(
            design=design,
            transfer_type="two_way",
            conditional_power=0.0,
            precision_power=0.0 if criteria.include_precision_check else None,
            joint_power=0.0,
            se_by_comparison={comp_label: float(se_cond)},
            df_by_comparison={comp_label: 0.0},
            power_by_comparison={comp_label: 0.0},
            boundary_false_equiv_rate=None,
            notes=notes,
        )

    # Check precision identifiability in 2-way:
    # - 1 obs per item per site (R=1, K=1): site IP SDs cannot be separated from paired differences
    # - Nested R=1 with planned run_sd > 0: 1 run per item per site confounds between-run with item / site×item
    is_paired_1obs = design.n_runs == 1 and design.n_reps == 1
    is_nested_r1_with_run = (
        design.run_structure == "nested"
        and design.n_runs == 1
        and (site_a.run_sd.sd > 0.0 or site_b.run_sd.sd > 0.0)
    )
    precision_identifiable = not (is_paired_1obs or is_nested_r1_with_run)
    if criteria.include_precision_check and not precision_identifiable:
        if is_nested_r1_with_run:
            notes.append(
                "Precision comparability unidentifiable: nested R=1 assigns 1 run per item at each site, "
                "so per-site Between-Run SD > 0 cannot be separated from item / site×item variance. "
                "Increase n_runs >= 2 for a 2-way precision check."
            )
        else:
            notes.append(
                "Precision comparability unidentifiable: 1 observation per item per site (R=1, K=1) "
                "cannot separate individual site IP SDs from paired differences."
            )

    # Exact Owen's Q for pure single-component cases (exact paired-t R=1,K=1 or crossed I=1,R=1,K>=2 with run_sd=0)
    pure_paired_t = is_paired_1obs and design.n_items >= 2
    df_run_exp, df_rep_exp, _ = _site_residual_and_run_df(design)
    pure_single_rep = (df_run_exp == 0.0) and (design.n_items == 1) and (df_rep_exp > 0) and (not is_nested_r1_with_run)

    if pure_paired_t or pure_single_rep:
        cond_power = exact_tost_power(
            delta=criteria.expected_bias_b,
            lower_margin=criteria.lower_margin,
            upper_margin=criteria.upper_margin,
            se=se_cond,
            df=df_cond,
            alpha=criteria.alpha,
        )
        boundary_rate = max(
            exact_tost_power(
                delta=criteria.upper_margin,
                lower_margin=criteria.lower_margin,
                upper_margin=criteria.upper_margin,
                se=se_cond,
                df=df_cond,
                alpha=criteria.alpha,
            ),
            exact_tost_power(
                delta=criteria.lower_margin,
                lower_margin=criteria.lower_margin,
                upper_margin=criteria.upper_margin,
                se=se_cond,
                df=df_cond,
                alpha=criteria.alpha,
            ),
        )
        prec_power: float | None = None
        if criteria.include_precision_check:
            if not precision_identifiable:
                prec_power = 0.0
            else:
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
        joint_power = cond_power * prec_power if prec_power is not None else cond_power
    else:
        cond_power, boundary_rate, prec_power, joint_power = _simulate_two_way_reml_and_mls(
            site_a=site_a,
            site_b=site_b,
            shared=shared,
            design=design,
            lower_margin=criteria.lower_margin,
            upper_margin=criteria.upper_margin,
            bias_b=criteria.expected_bias_b,
            alpha=criteria.alpha,
            include_precision_check=criteria.include_precision_check,
            max_sd_ratio=criteria.max_sd_ratio,
            precision_alpha=criteria.precision_alpha,
            precision_identifiable=precision_identifiable,
            n_sims=criteria.n_mc_sims,
            seed=criteria.random_seed,
        )

    return PowerResult(
        design=design,
        transfer_type="two_way",
        conditional_power=float(cond_power),
        precision_power=prec_power,
        joint_power=float(joint_power),
        se_by_comparison={comp_label: float(se_cond)},
        df_by_comparison={comp_label: float(df_cond)},
        power_by_comparison={comp_label: float(cond_power)},
        boundary_false_equiv_rate=float(boundary_rate),
        notes=notes,
    )


def _half_student_t_logpdf_sd(sd: np.ndarray, nu: float, scale: np.ndarray | float) -> np.ndarray:
    c = (
        math.log(2.0)
        + math.lgamma(0.5 * (nu + 1.0))
        - math.lgamma(0.5 * nu)
        - 0.5 * math.log(nu * math.pi)
        - np.log(scale)
    )
    return c - 0.5 * (nu + 1.0) * np.log1p((sd ** 2) / (nu * (scale ** 2)))


def _invgamma_logpdf(x: np.ndarray, alpha: float | np.ndarray, beta: float | np.ndarray) -> np.ndarray:
    return alpha * np.log(beta) - special.gammaln(alpha) - (alpha + 1.0) * np.log(x) - beta / x


def _sample_shifted_tig_or_hst_mixture(
    rng: np.random.Generator,
    ss: np.ndarray,
    df_eff: float,
    m_mult: float,
    v_base: np.ndarray,
    sc_loc: np.ndarray,
    sc_wide: np.ndarray,
    prior_scale: float,
    var_floor: float = 1e-18,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample positive variance component v > 0 with likelihood on lambda = m_mult * v + v_base.

    Uses a conditional truncated InverseGamma(a, b) on lambda > v_base mixed with defensive
    Half-t_4 components when df_eff >= 2 and truncation mass >= 0.05, falling back cleanly
    to the 3-component Half-t_4 mixture otherwise.
    """
    shape = v_base.shape

    def _fallback_hst() -> tuple[np.ndarray, np.ndarray]:
        w1_fb, w2_fb, w3_fb = (0.50, 0.25, 0.25) if df_eff <= 2.0 else (0.75, 0.15, 0.10)
        u_mix = rng.uniform(size=shape)
        sc_pick = np.where(
            u_mix < w1_fb,
            sc_loc[:, None],
            np.where(u_mix < (w1_fb + w2_fb), sc_wide[:, None], prior_scale),
        )
        chi = rng.chisquare(4.0, size=shape)
        z_norm = np.abs(rng.normal(size=shape))
        sd_hst = np.maximum(sc_pick * z_norm / np.sqrt(chi / 4.0), 1e-12)
        vs = np.maximum(sd_hst ** 2, var_floor)
        sv = np.sqrt(vs)
        log_jac = np.log(2.0 * sv)
        lp_loc = _half_student_t_logpdf_sd(sv, 4.0, sc_loc[:, None]) - log_jac
        lp_wide = _half_student_t_logpdf_sd(sv, 4.0, sc_wide[:, None]) - log_jac
        lp_pri = _half_student_t_logpdf_sd(sv, 4.0, prior_scale) - log_jac
        lqs = np.logaddexp(
            np.logaddexp(math.log(w1_fb) + lp_loc, math.log(w2_fb) + lp_wide),
            math.log(w3_fb) + lp_pri,
        )
        return vs, lqs

    if df_eff < 2.0:
        return _fallback_hst()

    ss_2d = np.maximum(ss[:, None], 1e-18)
    v_base_safe = np.maximum(v_base, var_floor)
    a = max(0.45 * df_eff - 0.5, 0.75)
    b = 0.45 * ss_2d
    z_max = b / v_base_safe
    p_trunc = special.gammainc(a, z_max)
    use_ig = p_trunc >= 0.05
    if not np.any(use_ig):
        return _fallback_hst()

    if df_eff >= 4.0:
        w1_ig, w2_ig, w3_ig = 0.75, 0.15, 0.10
    else:
        w1_ig, w2_ig, w3_ig = 0.60, 0.25, 0.15
    w1_fb, w2_fb, w3_fb = 0.75, 0.15, 0.10

    u_mix = rng.uniform(size=shape)
    need_ig = use_ig & (u_mix < w1_ig)
    vs = np.empty(shape, dtype=float)

    n_ig = int(np.sum(need_ig))
    if n_ig > 0:
        g_draw = rng.gamma(a, scale=1.0, size=n_ig)
        z_ig = z_max[need_ig]
        rej = g_draw >= z_ig
        if np.any(rej):
            u_rej = rng.uniform(1e-12, 1.0 - 1e-12, size=int(np.sum(rej)))
            p_rej = np.clip(u_rej * p_trunc[need_ig][rej], 1e-15, 1.0 - 1e-15)
            g_draw[rej] = special.gammaincinv(a, p_rej)
        b_ig = np.broadcast_to(b, shape)[need_ig]
        vb_ig = v_base_safe[need_ig]
        lam_draw = b_ig / np.maximum(g_draw, 1e-30)
        vs[need_ig] = np.maximum((lam_draw - vb_ig) / m_mult, var_floor)

    need_hst = ~need_ig
    n_hst = int(np.sum(need_hst))
    if n_hst > 0:
        all_use_ig = bool(np.all(use_ig))
        if all_use_ig:
            sc_hst = np.where(u_mix[need_hst] < (w1_ig + w2_ig), np.broadcast_to(sc_loc[:, None], shape)[need_hst], prior_scale)
        else:
            sc_pick_fb = np.where(
                u_mix < w1_fb,
                sc_loc[:, None],
                np.where(u_mix < (w1_fb + w2_fb), sc_wide[:, None], prior_scale),
            )
            sc_pick_ig_tail = np.where(u_mix < (w1_ig + w2_ig), sc_loc[:, None], prior_scale)
            sc_hst = np.where(use_ig, sc_pick_ig_tail, sc_pick_fb)[need_hst]
        chi = rng.chisquare(4.0, size=n_hst)
        z_norm = np.abs(rng.normal(size=n_hst))
        sd_hst = np.maximum(sc_hst * z_norm / np.sqrt(chi / 4.0), 1e-12)
        vs[need_hst] = np.maximum(sd_hst ** 2, var_floor)

    sv = np.sqrt(vs)
    log_jac = np.log(2.0 * sv)
    lp_loc = _half_student_t_logpdf_sd(sv, 4.0, sc_loc[:, None]) - log_jac
    lp_pri = _half_student_t_logpdf_sd(sv, 4.0, prior_scale) - log_jac

    lam_v = m_mult * vs + v_base_safe
    p_tr_safe = np.maximum(p_trunc, 1e-15)
    lp_ig = math.log(m_mult) + _invgamma_logpdf(lam_v, a, b) - np.log(p_tr_safe)
    lq_ig = np.logaddexp(
        np.logaddexp(math.log(w1_ig) + lp_ig, math.log(w2_ig) + lp_loc),
        math.log(w3_ig) + lp_pri,
    )
    if bool(np.all(use_ig)):
        return vs, lq_ig

    lp_wide = _half_student_t_logpdf_sd(sv, 4.0, sc_wide[:, None]) - log_jac
    lq_fb = np.logaddexp(
        np.logaddexp(math.log(w1_fb) + lp_loc, math.log(w2_fb) + lp_wide),
        math.log(w3_fb) + lp_pri,
    )
    lqs = np.where(use_ig, lq_ig, lq_fb)
    return vs, lqs


def _simulate_three_way_bayesian_lmm_trials(
    sites_list: list[SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
    bias_b: float,
    bias_c: float,
    n_sims: int,
    seed: int,
    q_draws: int = 512,
) -> tuple[float, dict[str, float], float | None, float, float]:
    """Vectorized sufficient-statistic Bayesian SNIS simulation matching Tab 4 PyMC 1-to-1."""
    rng = np.random.default_rng(seed)
    site_a, site_b, site_c = sites_list[0], sites_list[1], sites_list[2]
    names = [site_a.site_name, site_b.site_name, site_c.site_name]
    ni, nr, nk = design.n_items, design.n_runs, design.n_reps

    lbl_ba = f"{names[1]} vs {names[0]}"
    lbl_ca = f"{names[2]} vs {names[0]}"
    lbl_cb = f"{names[2]} vs {names[1]}"

    margin_hw = max(0.5 * (criteria.upper_margin - criteria.lower_margin), 1e-6)
    within_prior_scale = compute_within_prior_scale(sites_list, shared, margin_hw)
    tau = criteria.effective_prior_bias_sd()

    nested_r1 = (design.run_structure == "nested") and (nr == 1) and (ni >= 2)
    nested_r1_k1 = nested_r1 and (nk == 1)
    has_si_re = (ni >= 2) and (nr * nk >= 2) and (not nested_r1)
    df_run, df_rep, m_run = _site_residual_and_run_df(design)
    single_obs_per_run = (df_rep == 0) and (df_run > 0)

    # Bias prior covariance/precision on (delta_BA, delta_CA)
    if criteria.three_way_mode == "all_pairwise":
        sigma0 = (tau ** 2) * np.array([[1.0, 0.5], [0.5, 1.0]], dtype=float)
        p0 = (1.0 / (tau ** 2)) * np.array([[4.0 / 3.0, -2.0 / 3.0], [-2.0 / 3.0, 4.0 / 3.0]], dtype=float)
    else:
        sigma0 = (tau ** 2) * np.eye(2, dtype=float)
        p0 = (1.0 / (tau ** 2)) * np.eye(2, dtype=float)

    s_run_true = [s.run_sd.sd for s in sites_list]
    s_rep_true = [s.rep_sd.sd for s in sites_list]
    s_si_true = shared.site_by_item_sd.sd

    opt_in_priors = [s.effective_run_prior() for s in sites_list]
    prior_run_sd = [p[0] if p is not None else 0.0 for p in opt_in_priors]
    nu_run_prior = [p[1] if p is not None else 10.0 for p in opt_in_priors]

    # True sampling covariance of (delta_hat_BA, delta_hat_CA) and orthogonal sufficient stats
    if design.run_structure == "crossed":
        v_mean_true = [
            (s_run_true[s] ** 2) / float(nr)
            + (s_rep_true[s] ** 2) / float(ni * nr * nk)
            + (s_si_true ** 2) / float(ni)
            for s in range(3)
        ]
        r_plus_true = [(s_rep_true[s] ** 2) / float(nr * nk) for s in range(3)]
    else:
        v_mean_true = [
            (s_run_true[s] ** 2) / float(ni * nr)
            + (s_rep_true[s] ** 2) / float(ni * nr * nk)
            + (s_si_true ** 2) / float(ni)
            for s in range(3)
        ]
        r_plus_true = [(s_run_true[s] ** 2) / float(nr) + (s_rep_true[s] ** 2) / float(nr * nk) for s in range(3)]

    sigma_m_true = np.array(
        [
            [max(v_mean_true[0] + v_mean_true[1], 1e-18), v_mean_true[0]],
            [v_mean_true[0], max(v_mean_true[0] + v_mean_true[2], 1e-18)],
        ],
        dtype=float,
    )
    deltas = rng.multivariate_normal([bias_b, bias_c], sigma_m_true, size=n_sims)

    ss_rep = np.zeros((n_sims, 3), dtype=float)
    if df_rep > 0:
        for s in range(3):
            ss_rep[:, s] = (s_rep_true[s] ** 2) * rng.chisquare(df_rep, size=n_sims)

    ss_run = np.zeros((n_sims, 3), dtype=float)
    if df_run > 0:
        for s in range(3):
            ss_run[:, s] = (m_run * (s_run_true[s] ** 2) + s_rep_true[s] ** 2) * rng.chisquare(df_run, size=n_sims)

    w_si = np.zeros((n_sims, 2, 2), dtype=float)
    if ni >= 2:
        ca_t, cb_t, cc_t = [s_si_true ** 2 + r_plus_true[s] for s in range(3)]
        s_cell_true = np.array(
            [[max(ca_t + cb_t, 1e-18), ca_t], [ca_t, max(ca_t + cc_t, 1e-18)]],
            dtype=float,
        )
        l_cell = np.linalg.cholesky(s_cell_true)
        z_cell = rng.normal(size=(n_sims, ni - 1, 2)) @ l_cell.T
        w_si = np.einsum("mik,mil->mkl", z_cell, z_cell)

    has_run_in_mod = ((df_run > 0) and (not single_obs_per_run)) or (nested_r1 and not nested_r1_k1)
    use_hist_run = [
        (opt_in_priors[s] is not None) and (not nested_r1_k1) and (not single_obs_per_run)
        for s in range(3)
    ]
    exp_run_df_for_prec = float(max(df_run, float(ni - 1) if nested_r1 else 1.0))
    prior_dominated_rec_prec = any(
        use_hist_run[s] and (nu_run_prior[s] > exp_run_df_for_prec) for s in (1, 2)
    )
    single_obs_per_si_with_si = (nr == 1 and nk == 1 and ni >= 2 and s_si_true > 0.0)
    prec_identifiable_3way = not (
        (
            design.run_structure == "crossed"
            and nr == 1
            and (any(sr > 0.0 for sr in s_run_true) or any(p is not None for p in opt_in_priors))
        )
        or (nested_r1 and (any(sr > 0.0 for sr in s_run_true) or s_si_true > 0.0))
        or single_obs_per_si_with_si
        or prior_dominated_rec_prec
    )

    batch_size = 250
    pass_ba = np.zeros(n_sims, dtype=bool)
    pass_ca = np.zeros(n_sims, dtype=bool)
    pass_cb = np.zeros(n_sims, dtype=bool)
    pass_prec = np.zeros(n_sims, dtype=bool)
    ess_all = np.zeros(n_sims, dtype=float)

    def _sample_hst(nu: float, sc: float | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        chi = rng.chisquare(nu, size=shape)
        z = np.abs(rng.normal(size=shape))
        return sc * z / np.sqrt(chi / nu)

    def _sample_invgamma(alpha_v: float | np.ndarray, beta_v: float | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        g = rng.gamma(alpha_v, scale=1.0, size=shape)
        return beta_v / np.maximum(g, 1e-30)

    L = criteria.lower_margin
    U = criteria.upper_margin
    thresh = criteria.rope_prob_threshold
    prec_thresh = 1.0 - criteria.precision_alpha
    r_max = criteria.max_sd_ratio
    var_floor = 1e-18

    def _eval_batch(
        d_b: np.ndarray,
        sr_b: np.ndarray,
        sn_b: np.ndarray,
        w_b: np.ndarray,
        q_size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        bs_cur = len(d_b)
        v_rep_prop = np.zeros((bs_cur, q_size, 3), dtype=float)
        log_q_rep = np.zeros((bs_cur, q_size, 3), dtype=float)
        for s in range(3):
            if df_rep > 0 or single_obs_per_run:
                ss_eff = sr_b[:, s] if df_rep > 0 else sn_b[:, s]
                df_eff = float(df_rep if df_rep > 0 else df_run)
                sd_loc = np.maximum(np.sqrt(np.maximum(ss_eff / max(df_eff, 1.0), 1e-18)), 1e-7)
                sc_loc = np.minimum(1.3 * sd_loc, within_prior_scale)
                sc_mid = np.minimum(
                    np.maximum(np.sqrt(sc_loc * within_prior_scale), 3.5 * sc_loc),
                    within_prior_scale,
                )
                if df_eff <= 2.0:
                    w1, w2, w3 = 0.45, 0.30, 0.25
                    a1 = max(0.5 * df_eff, 0.75)
                    b1 = np.maximum(0.5 * ss_eff, 1e-18)
                    nu_mid = 2.0
                elif df_eff >= 10.0:
                    w1, w2, w3 = 0.90, 0.06, 0.04
                    a1 = max(0.45 * df_eff - 0.5, 1.2)
                    b1 = np.maximum(0.45 * ss_eff, 1e-18)
                    nu_mid = 3.0
                else:
                    w1, w2, w3 = 0.85, 0.10, 0.05
                    a1 = max(0.45 * df_eff, 1.2)
                    b1 = np.maximum(0.45 * ss_eff, 1e-18)
                    nu_mid = 3.0
                u_rep = rng.uniform(size=(bs_cur, q_size))
                v1 = _sample_invgamma(a1, b1[:, None], (bs_cur, q_size))
                v2 = np.maximum(_sample_hst(nu_mid, sc_mid[:, None], (bs_cur, q_size)), 1e-12) ** 2
                v3 = np.maximum(_sample_hst(4.0, within_prior_scale, (bs_cur, q_size)), 1e-12) ** 2
                vs = np.where(u_rep < w1, v1, np.where(u_rep < (w1 + w2), v2, v3))
                vs = np.maximum(vs, var_floor)
                sv = np.sqrt(vs)
                lp1 = math.log(w1) + _invgamma_logpdf(vs, a1, b1[:, None])
                lp2 = math.log(w2) + _half_student_t_logpdf_sd(sv, nu_mid, sc_mid[:, None]) - np.log(2.0 * sv)
                lp3 = math.log(w3) + _half_student_t_logpdf_sd(sv, 4.0, within_prior_scale) - np.log(2.0 * sv)
                lqs = np.logaddexp(np.logaddexp(lp1, lp2), lp3)
            elif nested_r1_k1 or (design.run_structure == "crossed" and nr == 1 and nk == 1):
                df_w = max(ni - 1, 1)
                avg_w = (w_b[:, 0, 0] + w_b[:, 1, 1]) / (4.0 * df_w)
                a1 = max(0.45 * df_w, 1.2)
                b1 = np.maximum(a1 * avg_w, 1e-18)
                mf = rng.uniform(size=(bs_cur, q_size)) < 0.92
                sd_p = np.maximum(_sample_hst(4.0, within_prior_scale, (bs_cur, q_size)), 1e-12)
                vs = np.where(mf, _sample_invgamma(a1, b1[:, None], (bs_cur, q_size)), sd_p ** 2)
                vs = np.maximum(vs, var_floor)
                lp1 = math.log(0.92) + _invgamma_logpdf(vs, a1, b1[:, None])
                lp2 = math.log(0.08) + _half_student_t_logpdf_sd(np.sqrt(vs), 4.0, within_prior_scale) - np.log(2.0 * np.sqrt(vs))
                lqs = np.logaddexp(lp1, lp2)
            else:
                sd_p = np.maximum(_sample_hst(4.0, within_prior_scale, (bs_cur, q_size)), 1e-12)
                vs = np.maximum(sd_p ** 2, var_floor)
                lqs = _half_student_t_logpdf_sd(np.sqrt(vs), 4.0, within_prior_scale) - np.log(2.0 * np.sqrt(vs))
            v_rep_prop[:, :, s] = vs
            log_q_rep[:, :, s] = lqs

        v_run_prop = np.zeros((bs_cur, q_size, 3), dtype=float)
        log_q_run = np.zeros((bs_cur, q_size, 3), dtype=float)
        for s in range(3):
            if has_run_in_mod:
                if df_run > 0:
                    rep_est = (sr_b[:, s] / df_rep) if df_rep > 0 else np.zeros(bs_cur)
                    v_run_est = np.maximum((sn_b[:, s] / df_run - rep_est) / m_run, 0.0)
                    if use_hist_run[s]:
                        au = 0.5 * (nu_run_prior[s] + 0.85 * df_run)
                        bu = np.maximum(
                            0.5 * (nu_run_prior[s] * (prior_run_sd[s] ** 2) + 0.85 * df_run * v_run_est),
                            1e-18,
                        )
                        b_prior = max(0.5 * nu_run_prior[s] * (prior_run_sd[s] ** 2), 1e-18)
                        mf = rng.uniform(size=(bs_cur, q_size)) < 0.92
                        vs = np.where(
                            mf,
                            _sample_invgamma(au, bu[:, None], (bs_cur, q_size)),
                            _sample_invgamma(0.5 * nu_run_prior[s], b_prior, (bs_cur, q_size)),
                        )
                        vs = np.maximum(vs, var_floor)
                        lp1 = math.log(0.92) + _invgamma_logpdf(vs, au, bu[:, None])
                        lp2 = math.log(0.08) + _invgamma_logpdf(vs, 0.5 * nu_run_prior[s], b_prior)
                        lqs = np.logaddexp(lp1, lp2)
                    else:
                        sc_loc = np.minimum(
                            np.maximum(1.2 * np.sqrt(v_run_est + rep_est / max(m_run, 1.0) + 1e-18), 1e-7),
                            within_prior_scale,
                        )
                        sc_wide = np.minimum(
                            np.maximum(np.sqrt(sc_loc * within_prior_scale), 3.5 * sc_loc),
                            within_prior_scale,
                        )
                        vs, lqs = _sample_shifted_tig_or_hst_mixture(
                            rng=rng,
                            ss=sn_b[:, s],
                            df_eff=df_run,
                            m_mult=m_run,
                            v_base=v_rep_prop[:, :, s],
                            sc_loc=sc_loc,
                            sc_wide=sc_wide,
                            prior_scale=within_prior_scale,
                            var_floor=var_floor,
                        )
                else:
                    # Nested R=1, K>=2: run_var informed by w_si (df = ni-1) + prior
                    df_w = max(ni - 1, 1)
                    avg_w = (w_b[:, 0, 0] + w_b[:, 1, 1]) / (4.0 * df_w)
                    rep_cell = (sr_b[:, s] / max(df_rep, 1.0)) / float(nk)
                    v_run_est = np.maximum(avg_w - rep_cell, 0.0)
                    if use_hist_run[s]:
                        au = 0.5 * (nu_run_prior[s] + 0.85 * df_w)
                        bu = np.maximum(
                            0.5 * (nu_run_prior[s] * (prior_run_sd[s] ** 2) + 0.85 * df_w * v_run_est),
                            1e-18,
                        )
                        b_prior = max(0.5 * nu_run_prior[s] * (prior_run_sd[s] ** 2), 1e-18)
                        mf = rng.uniform(size=(bs_cur, q_size)) < 0.92
                        vs = np.where(
                            mf,
                            _sample_invgamma(au, bu[:, None], (bs_cur, q_size)),
                            _sample_invgamma(0.5 * nu_run_prior[s], b_prior, (bs_cur, q_size)),
                        )
                        vs = np.maximum(vs, var_floor)
                        lp1 = math.log(0.92) + _invgamma_logpdf(vs, au, bu[:, None])
                        lp2 = math.log(0.08) + _invgamma_logpdf(vs, 0.5 * nu_run_prior[s], b_prior)
                        lqs = np.logaddexp(lp1, lp2)
                    else:
                        sc_loc = np.minimum(
                            np.maximum(1.2 * np.sqrt(v_run_est + rep_cell + 1e-18), 1e-7),
                            within_prior_scale,
                        )
                        sc_wide = np.minimum(
                            np.maximum(np.sqrt(sc_loc * within_prior_scale), 3.5 * sc_loc),
                            within_prior_scale,
                        )
                        if s == 0:
                            c_raw = w_b[:, 0, 1] / float(df_w)
                        elif s == 1:
                            c_raw = (w_b[:, 0, 0] - w_b[:, 0, 1]) / float(df_w)
                        else:
                            c_raw = (w_b[:, 1, 1] - w_b[:, 0, 1]) / float(df_w)
                        ss_c = np.maximum(c_raw, 0.25 * avg_w) * float(df_w)
                        vs, lqs = _sample_shifted_tig_or_hst_mixture(
                            rng=rng,
                            ss=ss_c,
                            df_eff=float(df_w),
                            m_mult=1.0,
                            v_base=v_rep_prop[:, :, s] / float(nk),
                            sc_loc=sc_loc,
                            sc_wide=sc_wide,
                            prior_scale=within_prior_scale,
                            var_floor=var_floor,
                        )
                v_run_prop[:, :, s] = vs
                log_q_run[:, :, s] = lqs
            elif design.run_structure == "crossed" and nr == 1 and opt_in_priors[s] is not None:
                b_prior = max(0.5 * nu_run_prior[s] * (prior_run_sd[s] ** 2), 1e-18)
                vs = np.maximum(
                    _sample_invgamma(0.5 * nu_run_prior[s], b_prior, (bs_cur, q_size)),
                    var_floor,
                )
                v_run_prop[:, :, s] = vs
                log_q_run[:, :, s] = _invgamma_logpdf(vs, 0.5 * nu_run_prior[s], b_prior)

        if has_si_re:
            df_w = float(ni - 1)
            avg_w = (w_b[:, 0, 0] + w_b[:, 1, 1]) / (4.0 * df_w)
            rep_cell = (np.mean(sr_b, axis=1) / max(df_rep, 1.0)) / float(nr * nk) if df_rep > 0 else np.zeros(bs_cur)
            sc_si_loc = np.minimum(
                np.maximum(1.2 * np.sqrt(np.maximum(avg_w, rep_cell) + 1e-18), 1e-7),
                within_prior_scale,
            )
            sc_si_wide = np.minimum(
                np.maximum(np.sqrt(sc_si_loc * within_prior_scale), 3.5 * sc_si_loc),
                within_prior_scale,
            )
            if design.run_structure == "crossed":
                r_bar = np.mean(v_rep_prop, axis=2) / float(nr * nk)
            else:
                r_bar = np.mean(v_run_prop, axis=2) / float(nr) + np.mean(v_rep_prop, axis=2) / float(nr * nk)
            ss_int = (2.0 / 3.0) * np.maximum(w_b[:, 0, 0] + w_b[:, 1, 1] - w_b[:, 0, 1], 1e-18)
            df_int = 2.0 * float(ni - 1)
            v_si_prop, log_q_si = _sample_shifted_tig_or_hst_mixture(
                rng=rng,
                ss=ss_int,
                df_eff=df_int,
                m_mult=1.0,
                v_base=r_bar,
                sc_loc=sc_si_loc,
                sc_wide=sc_si_wide,
                prior_scale=within_prior_scale,
                var_floor=var_floor,
            )
        else:
            v_si_prop = np.zeros((bs_cur, q_size), dtype=float)
            log_q_si = np.zeros((bs_cur, q_size), dtype=float)

        # Log target = log prior + log likelihood(SS_rep, SS_run, W_si, marginal delta)
        log_target = np.zeros((bs_cur, q_size), dtype=float)
        for s in range(3):
            vr = v_rep_prop[:, :, s]
            log_target += _half_student_t_logpdf_sd(np.sqrt(vr), 7.0, within_prior_scale) - np.log(2.0 * np.sqrt(vr))
            if has_run_in_mod:
                vrs = v_run_prop[:, :, s]
                if use_hist_run[s]:
                    b_prior = max(0.5 * nu_run_prior[s] * (prior_run_sd[s] ** 2), 1e-18)
                    log_target += _invgamma_logpdf(vrs, 0.5 * nu_run_prior[s], b_prior)
                else:
                    log_target += _half_student_t_logpdf_sd(np.sqrt(vrs), 7.0, within_prior_scale) - np.log(
                        2.0 * np.sqrt(vrs)
                    )
            elif design.run_structure == "crossed" and nr == 1 and opt_in_priors[s] is not None:
                vrs = v_run_prop[:, :, s]
                b_prior = max(0.5 * nu_run_prior[s] * (prior_run_sd[s] ** 2), 1e-18)
                log_target += _invgamma_logpdf(vrs, 0.5 * nu_run_prior[s], b_prior)
        if has_si_re:
            log_target += _half_student_t_logpdf_sd(np.sqrt(v_si_prop), 7.0, within_prior_scale) - np.log(
                2.0 * np.sqrt(v_si_prop)
            )

        if df_rep > 0:
            for s in range(3):
                vr = v_rep_prop[:, :, s]
                log_target += -0.5 * df_rep * np.log(vr) - 0.5 * sr_b[:, s, None] / vr
        if df_run > 0:
            for s in range(3):
                lam = m_run * v_run_prop[:, :, s] + v_rep_prop[:, :, s]
                log_target += -0.5 * df_run * np.log(lam) - 0.5 * sn_b[:, s, None] / lam
        if ni >= 2:
            if design.run_structure == "crossed":
                ca = v_si_prop + v_rep_prop[:, :, 0] / float(nr * nk)
                cb = v_si_prop + v_rep_prop[:, :, 1] / float(nr * nk)
                cc = v_si_prop + v_rep_prop[:, :, 2] / float(nr * nk)
            elif has_si_re:
                ca = v_si_prop + v_run_prop[:, :, 0] / float(nr) + v_rep_prop[:, :, 0] / float(nr * nk)
                cb = v_si_prop + v_run_prop[:, :, 1] / float(nr) + v_rep_prop[:, :, 1] / float(nr * nk)
                cc = v_si_prop + v_run_prop[:, :, 2] / float(nr) + v_rep_prop[:, :, 2] / float(nr * nk)
            elif not nested_r1_k1:
                ca = v_run_prop[:, :, 0] + v_rep_prop[:, :, 0] / float(nk)
                cb = v_run_prop[:, :, 1] + v_rep_prop[:, :, 1] / float(nk)
                cc = v_run_prop[:, :, 2] + v_rep_prop[:, :, 2] / float(nk)
            else:
                ca = v_rep_prop[:, :, 0]
                cb = v_rep_prop[:, :, 1]
                cc = v_rep_prop[:, :, 2]
            s11_c, s22_c, s12_c = ca + cb, ca + cc, ca
            det_s_c = np.maximum(s11_c * s22_c - s12_c ** 2, 1e-36)
            tr_w = (s22_c * w_b[:, 0, 0, None] + s11_c * w_b[:, 1, 1, None] - 2.0 * s12_c * w_b[:, 0, 1, None]) / det_s_c
            log_target += -0.5 * float(ni - 1) * np.log(det_s_c) - 0.5 * tr_w

        if design.run_structure == "crossed":
            vma = v_run_prop[:, :, 0] / float(nr) + v_rep_prop[:, :, 0] / float(ni * nr * nk) + v_si_prop / float(ni)
            vmb = v_run_prop[:, :, 1] / float(nr) + v_rep_prop[:, :, 1] / float(ni * nr * nk) + v_si_prop / float(ni)
            vmc = v_run_prop[:, :, 2] / float(nr) + v_rep_prop[:, :, 2] / float(ni * nr * nk) + v_si_prop / float(ni)
        else:
            vma = v_run_prop[:, :, 0] / float(ni * nr) + v_rep_prop[:, :, 0] / float(ni * nr * nk) + v_si_prop / float(ni)
            vmb = v_run_prop[:, :, 1] / float(ni * nr) + v_rep_prop[:, :, 1] / float(ni * nr * nk) + v_si_prop / float(ni)
            vmc = v_run_prop[:, :, 2] / float(ni * nr) + v_rep_prop[:, :, 2] / float(ni * nr * nk) + v_si_prop / float(ni)

        sm11, sm22, sm12 = vma + vmb, vma + vmc, vma
        mt11, mt22, mt12 = sm11 + sigma0[0, 0], sm22 + sigma0[1, 1], sm12 + sigma0[0, 1]
        det_m = np.maximum(mt11 * mt22 - mt12 ** 2, 1e-36)
        d1, d2 = d_b[:, 0, None], d_b[:, 1, None]
        log_target += -0.5 * np.log(det_m) - 0.5 * (mt22 * (d1 ** 2) + mt11 * (d2 ** 2) - 2.0 * mt12 * d1 * d2) / det_m

        log_q = np.sum(log_q_rep, axis=2) + np.sum(log_q_run, axis=2) + log_q_si
        lw = log_target - log_q
        lw -= np.max(lw, axis=1, keepdims=True)
        w = np.exp(lw)
        w /= np.sum(w, axis=1, keepdims=True)
        ess_b = 1.0 / np.maximum(np.sum(w ** 2, axis=1), 1e-30)

        # Conditional posterior (delta_BA, delta_CA) | delta_hat, theta
        det_sm = np.maximum(sm11 * sm22 - sm12 ** 2, 1e-36)
        is11, is22, is12 = sm22 / det_sm, sm11 / det_sm, -sm12 / det_sm
        qp11, qp22, qp12 = is11 + p0[0, 0], is22 + p0[1, 1], is12 + p0[0, 1]
        det_qp = np.maximum(qp11 * qp22 - qp12 ** 2, 1e-36)
        pv11, pv22, pv12 = qp22 / det_qp, qp11 / det_qp, -qp12 / det_qp
        rhs1 = is11 * d1 + is12 * d2
        rhs2 = is12 * d1 + is22 * d2
        mu_ba = pv11 * rhs1 + pv12 * rhs2
        mu_ca = pv12 * rhs1 + pv22 * rhs2
        mu_cb = mu_ca - mu_ba
        sd_ba = np.sqrt(np.maximum(pv11, 1e-18))
        sd_ca = np.sqrt(np.maximum(pv22, 1e-18))
        sd_cb = np.sqrt(np.maximum(pv11 + pv22 - 2.0 * pv12, 1e-18))

        if criteria.bayesian_equivalence_rule == "two_one_sided":
            pr_ba = np.minimum(
                np.sum(w * special.ndtr((U - mu_ba) / sd_ba), axis=1),
                np.sum(w * special.ndtr((mu_ba - L) / sd_ba), axis=1),
            )
            pr_ca = np.minimum(
                np.sum(w * special.ndtr((U - mu_ca) / sd_ca), axis=1),
                np.sum(w * special.ndtr((mu_ca - L) / sd_ca), axis=1),
            )
            pr_cb = np.minimum(
                np.sum(w * special.ndtr((U - mu_cb) / sd_cb), axis=1),
                np.sum(w * special.ndtr((mu_cb - L) / sd_cb), axis=1),
            )
        else:
            pr_ba = np.sum(w * (special.ndtr((U - mu_ba) / sd_ba) - special.ndtr((L - mu_ba) / sd_ba)), axis=1)
            pr_ca = np.sum(w * (special.ndtr((U - mu_ca) / sd_ca) - special.ndtr((L - mu_ca) / sd_ca)), axis=1)
            pr_cb = np.sum(w * (special.ndtr((U - mu_cb) / sd_cb) - special.ndtr((L - mu_cb) / sd_cb)), axis=1)

        p_ba = pr_ba >= thresh
        p_ca = pr_ca >= thresh
        p_cb = pr_cb >= thresh

        p_prec = np.zeros(bs_cur, dtype=bool)
        if criteria.include_precision_check and prec_identifiable_3way:
            ip_a = np.sqrt(v_run_prop[:, :, 0] + v_rep_prop[:, :, 0])
            ip_b = np.sqrt(v_run_prop[:, :, 1] + v_rep_prop[:, :, 1])
            ip_c = np.sqrt(v_run_prop[:, :, 2] + v_rep_prop[:, :, 2])
            p_prec_ba = np.sum(w * ((ip_b / ip_a) < r_max), axis=1)
            p_prec_ca = np.sum(w * ((ip_c / ip_a) < r_max), axis=1)
            p_prec = (p_prec_ba >= prec_thresh) & (p_prec_ca >= prec_thresh)

        return p_ba, p_ca, p_cb, p_prec, ess_b

    for start in range(0, n_sims, batch_size):
        end = min(start + batch_size, n_sims)
        d_b = deltas[start:end]
        sr_b = ss_rep[start:end]
        sn_b = ss_run[start:end]
        w_b = w_si[start:end]

        p_ba, p_ca, p_cb, p_prec, ess_b = _eval_batch(d_b, sr_b, sn_b, w_b, q_draws)
        if q_draws < 2048:
            low_idx = np.flatnonzero(ess_b < 40.0)
            if len(low_idx) > 0:
                p_ba_r, p_ca_r, p_cb_r, p_prec_r, ess_r = _eval_batch(
                    d_b[low_idx], sr_b[low_idx], sn_b[low_idx], w_b[low_idx], 2048
                )
                p_ba[low_idx] = p_ba_r
                p_ca[low_idx] = p_ca_r
                p_cb[low_idx] = p_cb_r
                p_prec[low_idx] = p_prec_r
                ess_b[low_idx] = ess_r

        pass_ba[start:end] = p_ba
        pass_ca[start:end] = p_ca
        pass_cb[start:end] = p_cb
        pass_prec[start:end] = p_prec
        ess_all[start:end] = ess_b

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
    med_ess = float(np.median(ess_all)) if len(ess_all) > 0 else 0.0
    if criteria.include_precision_check:
        if not prec_identifiable_3way:
            return mean_joint_power, per_comp, 0.0, 0.0, med_ess
        prec_power = float(np.mean(pass_prec))
        overall_joint = float(np.mean(pass_mean & pass_prec))
        return mean_joint_power, per_comp, prec_power, overall_joint, med_ess
    return mean_joint_power, per_comp, None, mean_joint_power, med_ess


def analyze_three_way_power(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
    compute_boundary_rate: bool = True,
) -> PowerResult:
    """Compute mean equivalence power and operating characteristics for 3-way Bayesian LMM."""
    site_names = list(sites.keys())
    if len(site_names) != 3:
        raise ValueError("Three-way transfer requires exactly three sites (A, B, and C).")
    design.validate()
    site_a, site_b, site_c = sites[site_names[0]], sites[site_names[1]], sites[site_names[2]]
    sites_list = [site_a, site_b, site_c]

    lbl_ba = f"{site_b.site_name} vs {site_a.site_name}"
    lbl_ca = f"{site_c.site_name} vs {site_a.site_name}"
    lbl_cb = f"{site_c.site_name} vs {site_b.site_name}"

    if design.observations_per_site == 1:
        zero_comps = {lbl_ba: 0.0, lbl_ca: 0.0}
        nan_comps = {lbl_ba: float("nan"), lbl_ca: float("nan")}
        if criteria.three_way_mode == "all_pairwise":
            zero_comps[lbl_cb] = 0.0
            nan_comps[lbl_cb] = float("nan")
        return PowerResult(
            design=design,
            transfer_type="three_way",
            conditional_power=0.0,
            precision_power=0.0 if criteria.include_precision_check else None,
            joint_power=0.0,
            se_by_comparison=nan_comps,
            df_by_comparison=zero_comps,
            power_by_comparison=zero_comps,
            boundary_false_equiv_rate=0.0,
            notes=[
                "Unidentifiable design: 1 observation per site (I=1, R=1, K=1) provides 0 residual "
                "degrees of freedom to estimate measurement error — equivalence cannot be tested."
            ],
        )

    se_ba, df_ba, notes_ba = compute_pairwise_se_and_df(site_a, site_b, shared, design)
    se_ca, df_ca, notes_ca = compute_pairwise_se_and_df(site_a, site_c, shared, design)
    se_cb, df_cb, notes_cb = compute_pairwise_se_and_df(site_b, site_c, shared, design)

    notes = list(dict.fromkeys(notes_ba + notes_ca + notes_cb))
    for su in sites_list:
        if su.run_rep_confounded and su.run_sd.sd == 0.0:
            notes.append(
                f"Warning ({su.site_name}): Historical nested data had K=1 replicate per item-run "
                "(between-run and repeatability variance confounded into IP with run_sd=0). "
                "Assign a conservative Between-Run share before finalizing your DoE."
            )

    se_map = {lbl_ba: se_ba, lbl_ca: se_ca}
    df_map = {lbl_ba: df_ba, lbl_ca: df_ca}
    zero_comps = {lbl_ba: 0.0, lbl_ca: 0.0}
    zero_dfs = {lbl_ba: 0.0, lbl_ca: 0.0}
    if criteria.three_way_mode == "all_pairwise":
        se_map[lbl_cb] = se_cb
        df_map[lbl_cb] = df_cb
        zero_comps[lbl_cb] = 0.0
        zero_dfs[lbl_cb] = 0.0

    # Hard unidentifiability guard 1: single shared item (I=1) with Site×Item SD > 0
    if design.n_items == 1 and shared.site_by_item_sd.sd > 0.0:
        notes.append(
            "Unidentifiable standalone 3-way Bayesian LMM: 1 shared item (I = 1) with Site×Item SD > 0 "
            "confounds item-specific matrix bias with fixed site bias. Increase n_items >= 2."
        )
        return PowerResult(
            design=design,
            transfer_type="three_way",
            conditional_power=0.0,
            precision_power=0.0 if criteria.include_precision_check else None,
            joint_power=0.0,
            se_by_comparison=se_map,
            df_by_comparison=zero_dfs,
            power_by_comparison=zero_comps,
            boundary_false_equiv_rate=None,
            notes=notes,
        )

    # Hard unidentifiability guard 2: single run with Between-Run SD > 0 and no opted-in historical run prior
    unid_single_run_sites = [
        s.site_name
        for s in sites_list
        if _is_single_run_unidentifiable(design, s.run_sd.sd) and s.effective_run_prior() is None
    ]
    if unid_single_run_sites:
        notes.append(
            f"Unidentifiable standalone 3-way Bayesian LMM ({', '.join(unid_single_run_sites)}): "
            "single run with Between-Run SD > 0 and no opted-in historical run prior confounds run drift "
            "with site bias. Increase n_runs >= 2 (or opt into a validated historical run prior)."
        )
        return PowerResult(
            design=design,
            transfer_type="three_way",
            conditional_power=0.0,
            precision_power=0.0 if criteria.include_precision_check else None,
            joint_power=0.0,
            se_by_comparison=se_map,
            df_by_comparison=zero_dfs,
            power_by_comparison=zero_comps,
            boundary_false_equiv_rate=None,
            notes=notes,
        )

    single_run_with_opt_in_prior = (
        design.run_structure == "crossed"
        and design.n_runs == 1
        and any(s.effective_run_prior() is not None for s in sites_list)
    )
    if single_run_with_opt_in_prior:
        notes.append(
            "Single-run Bayesian mode (opted-in historical prior): because n_runs = 1 confounds run drift "
            "with site bias, both planning and Tab 4 PyMC inject the opted-in historical Between-Run SD prior "
            "(Student-t) into the contrast posterior."
        )
        if criteria.include_precision_check:
            notes.append(
                "Precision comparability unidentifiable: crossed n_runs = 1 with Between-Run SD > 0 "
                "provides 0 experimental run degrees of freedom, so receiving-site intermediate precision "
                "cannot be certified (precision power = 0.0%; increase n_runs >= 2)."
            )

    nested_r1_unid_prec = (
        design.run_structure == "nested"
        and design.n_runs == 1
        and design.n_items >= 2
        and (any(s.run_sd.sd > 0.0 for s in sites_list) or shared.site_by_item_sd.sd > 0.0)
    )
    if criteria.include_precision_check and nested_r1_unid_prec:
        notes.append(
            "Precision comparability unidentifiable: nested n_runs = 1 assigns 1 run per item at each site, "
            "confounding per-site Between-Run SD with Site×Item variance (precision power = 0.0%; increase n_runs >= 2)."
        )

    single_obs_si_unid_prec = (
        design.n_runs == 1
        and design.n_reps == 1
        and design.n_items >= 2
        and shared.site_by_item_sd.sd > 0.0
    )
    if criteria.include_precision_check and single_obs_si_unid_prec and not (single_run_with_opt_in_prior or nested_r1_unid_prec):
        notes.append(
            "Precision comparability unidentifiable: 1 observation per (site, item) cell (R=1, K=1) "
            "with Site×Item SD > 0 confounds site×item interaction into every site's residual variance, "
            "biasing the SD ratio toward 1.0 (precision power = 0.0%; increase n_runs or n_reps >= 2)."
        )

    df_run_p, df_rep_p, _ = _site_residual_and_run_df(design)
    single_obs_per_run_prec = (df_rep_p == 0.0) and (df_run_p > 0.0)
    df_run_prec = float(max(
        (design.n_runs - 1) if design.run_structure == "crossed" else (design.n_items * (design.n_runs - 1)),
        design.n_items - 1 if (design.run_structure == "nested" and design.n_runs == 1) else 1,
    ))
    prior_dom_sites = (
        []
        if single_obs_per_run_prec
        else [
            s.site_name
            for s in (site_b, site_c)
            if s.effective_run_prior() is not None and s.effective_run_prior()[1] > df_run_prec  # type: ignore[index]
        ]
    )
    if criteria.include_precision_check and prior_dom_sites and not (
        single_run_with_opt_in_prior or nested_r1_unid_prec or single_obs_si_unid_prec
    ):
        notes.append(
            f"Precision comparability blocked ({', '.join(prior_dom_sites)}): opted-in historical run prior df "
            f"exceeds experimental run df ({df_run_prec:.0f}); receiving-site precision cannot be certified by a prior."
        )

    cond_mean_pwr, per_comp_out, prec_out, joint_out, med_ess = _simulate_three_way_bayesian_lmm_trials(
        sites_list=sites_list,
        shared=shared,
        criteria=criteria,
        design=design,
        bias_b=criteria.expected_bias_b,
        bias_c=criteria.expected_bias_c,
        n_sims=criteria.n_mc_sims,
        seed=criteria.random_seed,
    )
    if med_ess < 50.0:
        notes.append(
            f"Warning: 3-way SNIS median effective sample size was low ({med_ess:.1f}); "
            "verify this design in Tab 4 PyMC."
        )

    # Evaluate worst-case null boundary false equivalence rate across distinct boundary faces
    boundary_rate: float | None = None
    if compute_boundary_rate:
        L_m, U_m = criteria.lower_margin, criteria.upper_margin
        sym_margins = math.isclose(abs(L_m), abs(U_m), rel_tol=1e-6, abs_tol=1e-9)
        sym_bc = (
            math.isclose(site_b.run_sd.sd, site_c.run_sd.sd, rel_tol=1e-6, abs_tol=1e-9)
            and math.isclose(site_b.rep_sd.sd, site_c.rep_sd.sd, rel_tol=1e-6, abs_tol=1e-9)
            and (site_b.effective_run_prior() == site_c.effective_run_prior())
        )
        if criteria.three_way_mode == "all_pairwise":
            c_mid_u = 0.5 * (max(L_m, U_m + L_m) + U_m)
            c_mid_l = 0.5 * (L_m + min(U_m, U_m + L_m))
            b_cb_u = 0.5 * (max(L_m, L_m - U_m) + min(U_m, 0.0))
            b_cb_l = 0.5 * (max(L_m, 0.0) + min(U_m, U_m - L_m))
            boundary_vertices: list[tuple[float, float]] = [
                (U_m, c_mid_u),
                (b_cb_u, b_cb_u + U_m),
            ]
            if not sym_margins:
                boundary_vertices.append((L_m, c_mid_l))
                boundary_vertices.append((b_cb_l, b_cb_l + L_m))
            if not sym_bc:
                boundary_vertices.append((c_mid_u, U_m))
                if not sym_margins:
                    boundary_vertices.append((c_mid_l, L_m))
        else:
            boundary_vertices = [(U_m, 0.0)]
            if not sym_margins:
                boundary_vertices.append((L_m, 0.0))
            if not sym_bc:
                boundary_vertices.append((0.0, U_m))
                if not sym_margins:
                    boundary_vertices.append((0.0, L_m))

        n_bnd_sims = max(criteria.n_mc_sims // 2, 500)
        boundary_rate = 0.0
        for v_idx, (b_b, b_c) in enumerate(boundary_vertices):
            rate_v, _, _, _, _ = _simulate_three_way_bayesian_lmm_trials(
                sites_list=sites_list,
                shared=shared,
                criteria=criteria,
                design=design,
                bias_b=b_b,
                bias_c=b_c,
                n_sims=n_bnd_sims,
                seed=criteria.random_seed + 999 + v_idx * 17,
            )
            boundary_rate = max(boundary_rate, float(rate_v))

    return PowerResult(
        design=design,
        transfer_type="three_way",
        conditional_power=float(cond_mean_pwr),
        precision_power=prec_out,
        joint_power=float(joint_out),
        se_by_comparison=se_map,
        df_by_comparison=df_map,
        power_by_comparison=per_comp_out,
        boundary_false_equiv_rate=float(boundary_rate) if boundary_rate is not None else None,
        notes=notes,
    )


def analyze_power(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    criteria: EquivalenceCriteria,
    design: DesignSpec,
    compute_boundary_rate: bool = True,
) -> PowerResult:
    """Dispatch power analysis based on criteria.transfer_type."""
    if criteria.transfer_type == "two_way":
        return analyze_two_way_power(sites, shared, criteria, design)
    return analyze_three_way_power(
        sites, shared, criteria, design, compute_boundary_rate=compute_boundary_rate
    )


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
        res = analyze_power(sites, shared, fast_criteria, design, compute_boundary_rate=False)
        rows.append(
            {
                "true_bias": float(b),
                "conditional_power": res.conditional_power,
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
) -> pd.DataFrame:
    """Grid-search balanced paired DoE configurations and rank efficient designs hitting target power."""
    n_sites = 2 if criteria.transfer_type == "two_way" else 3

    fast_criteria = EquivalenceCriteria(**criteria.__dict__)
    if criteria.transfer_type == "three_way":
        fast_criteria.n_mc_sims = min(criteria.n_mc_sims, 800)

    records = []
    for n_items in item_range:
        for n_runs in run_range:
            for n_reps in rep_range:
                cand = DesignSpec(
                    n_items=int(n_items),
                    n_runs=int(n_runs),
                    n_reps=int(n_reps),
                    run_structure=base_design.run_structure,
                    item_prefix=base_design.item_prefix,
                    run_prefix=base_design.run_prefix,
                    analyst_names=base_design.analyst_names,
                )

                res = analyze_power(sites, shared, fast_criteria, cand, compute_boundary_rate=False)
                meets_target = res.joint_power >= criteria.target_power
                records.append(
                    {
                        "n_items": int(n_items),
                        "n_runs": int(n_runs),
                        "n_reps": int(n_reps),
                        "obs_per_site": cand.observations_per_site,
                        "total_obs": cand.total_observations(n_sites),
                        "unique_items": cand.total_unique_items(),
                        "conditional_power": res.conditional_power,
                        "precision_power": res.precision_power,
                        "joint_power": res.joint_power,
                        "meets_target": meets_target,
                        "max_se": max(res.se_by_comparison.values()),
                        "min_df": min(res.df_by_comparison.values()),
                    }
                )

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(
            by=["meets_target", "total_obs", "joint_power"],
            ascending=[False, True, False],
        ).reset_index(drop=True)
    return df
