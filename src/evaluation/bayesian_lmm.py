"""Three-Way Method Transfer Evaluator powered by PyMC (NUTS) and ArviZ.

ARCHITECTURAL ROLE (Step 2 Three-Way Engine — PyMC 6.5+ & ArviZ 1.3+, no Streamlit):
- Implements `MethodTransferEvaluator` for `transfer_type == "three_way"` plus
  `run_prior_sensitivity_analysis()` for 3-regime prior robustness checks.
- Reuses `_clean_evaluation_df` and `_compute_site_summaries` from `src/evaluation/tost.py`
  to guarantee identical input filtering and site summary statistics across 2-way and 3-way.

CRITICAL RUNTIME & STATISTICAL INVARIANTS (DO NOT VIOLATE):
1. `PYTENSOR_FLAGS` MUST be configured BEFORE `import pymc` so PyTensor writes its compile
   cache to a writable temp directory rather than `~/.pytensor` (which fails in sandboxes/CI).
2. `pm.sample` uses `cores=1` and `compile_kwargs={"mode": "NUMBA"}`:
   - `cores=1` prevents macOS `multiprocessing` fork deadlocks inside Streamlit worker threads.
   - `mode="NUMBA"` eliminates C-compiler toolchain requirements while sampling in seconds.
3. Non-centered parameterizations (`u = sd * z`, `z ~ N(0, 1)`) are mandatory for `item`,
   `site_item`, and `run` random effects to avoid Neal's funnel divergences in small studies.
4. Within-site SD priors (`rep_sd`, `site_by_item_sd`, and zero-prior fallback `run_sd`) use
   margin-anchored, data-independent `HalfStudentT(nu=4)` scales; when historical `(run_sd, df)`
   is provided (`run_sd > 0`), `run_var` uses the informative `InverseGamma(df/2, df*sd^2/2)`
   prior consistently across all R >= 1 (exact marginal Student-t shift at crossed R = 1).
5. ArviZ 1.3+ API: Always pass `ci_prob=... / ci_kind="hdi"` to `az.summary` and `prob=...`
   to `az.hdi` (legacy `hdi_prob=` was removed in ArviZ 1.x).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import tempfile
from typing import Any

# Ensure PyTensor uses a writable cache directory before importing PyMC
if "PYTENSOR_FLAGS" not in os.environ:
    _cache_dir = Path(tempfile.gettempdir()) / "method_transfer_pytensor_cache"
    _cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PYTENSOR_FLAGS"] = f"base_compiledir={_cache_dir}"

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from src.evaluation.interface import (
    ComparisonOutcome,
    EvaluationResult,
    MethodTransferEvaluator,
)
from src.evaluation.tost import (
    _clean_evaluation_df,
    _compute_site_summaries,
)
from src.models import TransferPlan, compute_within_prior_scale

# Keep PyMC logger tidy inside Streamlit
logging.getLogger("pymc").setLevel(logging.WARNING)
logging.getLogger("pytensor").setLevel(logging.WARNING)


def _extract_scalar_stat(dataset: Any, var_name: str) -> float:
    return float(np.asarray(dataset[var_name].values).reshape(-1)[0])


def _compute_ppc_summary(
    y_obs: np.ndarray,
    y_rep_flat: np.ndarray,
    site_names: list[str],
    site_masks: list[np.ndarray],
    seed: int = 42,
) -> tuple[dict[str, Any], list[str]]:
    """Summarize posterior predictive draws (shape: S x N) against observed data."""
    n_draws_total = y_rep_flat.shape[0]
    rng = np.random.default_rng(seed + 77)
    n_keep = min(25, n_draws_total)
    sample_idx = rng.choice(n_draws_total, size=n_keep, replace=False)

    # Pointwise 90% posterior predictive interval empirical coverage
    q05_obs = np.quantile(y_rep_flat, 0.05, axis=0)
    q95_obs = np.quantile(y_rep_flat, 0.95, axis=0)
    coverage_90 = float(np.mean((y_obs >= q05_obs) & (y_obs <= q95_obs)))

    site_stats: list[dict[str, Any]] = []
    ppc_warnings: list[str] = []
    for s_name, mask in zip(site_names, site_masks):
        y_s_obs = y_obs[mask]
        y_s_rep = y_rep_flat[:, mask]  # (S, N_s)

        obs_mean = float(np.mean(y_s_obs))
        obs_sd = float(np.std(y_s_obs, ddof=1)) if len(y_s_obs) > 1 else 0.0

        rep_means = y_s_rep.mean(axis=1)
        rep_sds = y_s_rep.std(axis=1, ddof=1) if y_s_rep.shape[1] > 1 else np.zeros(n_draws_total)

        # Bayesian posterior predictive p-values: P(T(y_rep) >= T(y_obs) | y_obs).
        # Values near 0.5 indicate well-calibrated model fit; values < 0.02 or > 0.98 flag misfit.
        mean_pval = float(np.mean(rep_means >= obs_mean))
        sd_pval = float(np.mean(rep_sds >= obs_sd))

        site_stats.append(
            {
                "site": s_name,
                "obs_mean": obs_mean,
                "ppc_mean_q05": float(np.quantile(rep_means, 0.05)),
                "ppc_mean_median": float(np.median(rep_means)),
                "ppc_mean_q95": float(np.quantile(rep_means, 0.95)),
                "ppc_mean_pval": mean_pval,
                "obs_sd": obs_sd,
                "ppc_sd_q05": float(np.quantile(rep_sds, 0.05)),
                "ppc_sd_median": float(np.median(rep_sds)),
                "ppc_sd_q95": float(np.quantile(rep_sds, 0.95)),
                "ppc_sd_pval": sd_pval,
            }
        )
        if sd_pval < 0.02 or sd_pval > 0.98:
            ppc_warnings.append(
                f"PPC check ({s_name}): extreme Bayesian predictive p-value for site SD (p = {sd_pval:.3f}). "
                "Inspect residuals or consider switching residual variance / Student-t likelihood settings."
            )

    summary = {
        "y_obs": y_obs.tolist(),
        "y_rep_sample_draws": y_rep_flat[sample_idx].tolist(),
        "coverage_90": coverage_90,
        "site_stats": site_stats,
    }
    return summary, ppc_warnings


def _fit_three_way_pymc_lmm(
    df: pd.DataFrame,
    site_names: list[str],
    prior_bias_sd: float,
    margin_half_width: float,
    planned_item_sd: float = 0.0,
    planned_si_sd: float = 0.0,
    planned_run_sds: dict[int, float] | None = None,
    opt_in_run_priors: dict[int, tuple[float, float] | None] | None = None,
    three_way_mode: str = "vs_reference",
    sd_prior_scale_multiplier: float = 1.0,
    within_prior_scale_base: float | None = None,
    run_prior_sensitivity_mode: str = "baseline",
    pooled_residual_variance: bool = False,
    n_chains: int = 4,
    n_warmup: int = 800,
    n_draws: int = 1000,
    target_accept: float = 0.92,
    robust_likelihood: bool = False,
    run_ppc: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Build and sample the 3-way hierarchical LMM with PyMC NUTS (NUMBA backend)."""
    y = df["_y"].to_numpy(dtype=float)
    n = len(y)
    site_a, site_b, site_c = site_names[0], site_names[1], site_names[2]
    site_arr = df["site"].to_numpy()
    site_idx = np.where(site_arr == site_a, 0, np.where(site_arr == site_b, 1, 2)).astype(int)
    site_masks = [site_idx == s for s in range(3)]
    site_counts = [int(m.sum()) for m in site_masks]

    is_a = (site_idx == 0).astype(float)
    is_b = (site_idx == 1).astype(float)
    is_c = (site_idx == 2).astype(float)

    y_mean = float(np.mean(y))
    y_sd = max(float(np.std(y, ddof=1)), 1e-12 * max(abs(y_mean), 1.0))
    margin_hw = max(float(margin_half_width), 1e-6)
    base_within = (
        float(within_prior_scale_base)
        if (within_prior_scale_base is not None and within_prior_scale_base > 0.0)
        else margin_hw
    )
    within_prior_scale = max(float(sd_prior_scale_multiplier) * base_within, 1e-6)
    item_prior_scale = max(5.0 * margin_hw, 2.0 * float(planned_item_sd), 1e-6)
    mu_ref_sigma = max(10.0 * item_prior_scale, 10.0 * y_sd, 1e-3)

    coords: dict[str, Any] = {"site": site_names, "obs_id": np.arange(n)}
    model_notes: list[str] = []

    item_codes, unique_items = pd.factorize(df["item_id"], sort=True)
    has_item_re = len(unique_items) >= 2 and n > len(unique_items) + 2
    if has_item_re:
        coords["item"] = unique_items.tolist()

    item_site_counts = df.groupby("item_id")["site"].nunique()
    shared_items = item_site_counts[item_site_counts >= 2].index.tolist()
    si_codes, unique_si = pd.factorize(df["site"] + "__" + df["item_id"], sort=True)
    n_si_run_cells = int(df.groupby(["site", "item_id", "run_id"]).ngroups)
    site_run_item_1to1 = all(
        df.loc[site_masks[s_i], "run_id"].nunique() == df.loc[site_masks[s_i], "item_id"].nunique()
        and df.loc[site_masks[s_i], "run_id"].nunique() >= 2
        for s_i in range(3)
    )
    runs_collinear_with_si = (n_si_run_cells == len(unique_si)) and site_run_item_1to1
    has_si_re = (
        len(shared_items) >= 2
        and n > len(unique_si) + 2
        and not runs_collinear_with_si
    )
    if runs_collinear_with_si and len(shared_items) >= 2:
        model_notes.append(
            "Each (site, item) cell has a single unique run_id (nested R=1); site×item interaction "
            "is collinear with per-site run effects and is absorbed into run_sd to keep the posterior identifiable."
        )
    if has_si_re:
        coords["site_item"] = unique_si.tolist()

    nested_r1_unid_prec = bool(
        runs_collinear_with_si
        and len(shared_items) >= 2
        and (
            planned_si_sd > 0.0
            or planned_run_sds is None
            or any(v > 0.0 for v in planned_run_sds.values())
        )
    )
    single_obs_si_unid_prec = bool(
        (not has_si_re)
        and (not runs_collinear_with_si)
        and len(shared_items) >= 2
        and planned_si_sd > 0.0
    )

    site_tags = ["ref", "rec1", "rec2"]
    run_info: dict[int, dict[str, Any] | None] = {0: None, 1: None, 2: None}
    single_run_prior_info: dict[int, dict[str, Any] | None] = {0: None, 1: None, 2: None}
    single_run_prec_sites: list[str] = []
    prior_dominant_prec_sites: list[str] = []
    prior_dominant_prec_warnings: list[str] = []
    for s_i, (s_name, tag) in enumerate(zip(site_names, site_tags)):
        mask = site_masks[s_i]
        sub_s = df.loc[mask]
        runs_s = sub_s["run_id"].to_numpy()
        unique_runs_s = np.unique(runs_s)
        opt_p = opt_in_run_priors.get(s_i) if opt_in_run_priors else None
        if opt_p is not None:
            prior_sd_s, prior_df_s = float(opt_p[0]), float(max(opt_p[1], 2.0))
            if run_prior_sensitivity_mode == "narrower":
                prior_sd_s = max(prior_sd_s * 0.5, 1e-9)
            elif run_prior_sensitivity_mode == "wider_weak":
                prior_sd_s = prior_sd_s * 2.0
                prior_df_s = max(prior_df_s * 0.5, 2.0)
        else:
            prior_sd_s, prior_df_s = 0.0, 10.0

        if len(unique_runs_s) >= 2 and site_counts[s_i] > len(unique_runs_s):
            run_map = {r: idx for idx, r in enumerate(unique_runs_s)}
            run_idx_full = np.zeros(n, dtype=int)
            run_idx_full[mask] = [run_map[r] for r in runs_s]
            coord_name = f"run_{tag}"
            coords[coord_name] = [str(r) for r in unique_runs_s]
            use_hist_ig = (opt_p is not None) and (prior_sd_s > 0) and (run_prior_sensitivity_mode != "wider_weak")
            nu_run = float(max(prior_df_s, 2.0))
            run_info[s_i] = {
                "tag": tag,
                "coord": coord_name,
                "idx": run_idx_full,
                "mask_f": mask.astype(float),
                "var_name": f"run_sd_{tag}",
                "display_name": f"run_sd ({s_name})",
                "use_hist_ig": use_hist_ig,
                "prior_sd": float(prior_sd_s),
                "prior_df": nu_run,
            }
            if use_hist_ig:
                model_notes.append(
                    f"{s_name}: opted into historical InverseGamma(df={nu_run:.1f}, SD={prior_sd_s:.4g}) prior "
                    f"on between-run variance, updated by {len(unique_runs_s)} experimental runs."
                )
                n_items_s = int(sub_s["item_id"].nunique())
                n_ir_s = int(sub_s.groupby(["item_id", "run_id"]).ngroups)
                if n_ir_s == len(unique_runs_s) and len(unique_runs_s) > n_items_s:
                    exp_run_df = max(len(unique_runs_s) - n_items_s, 1)
                else:
                    exp_run_df = max(len(unique_runs_s) - 1, 1)
                if s_i > 0 and nu_run > float(exp_run_df):
                    prior_dominant_prec_sites.append(s_name)
                    prior_dominant_prec_warnings.append(
                        f"Precision comparability blocked ({s_name}): opted-in historical between-run prior "
                        f"(df={nu_run:.1f}) exceeds the transfer's experimental run df ({exp_run_df}); "
                        "receiving-site precision cannot be certified by a prior."
                    )
        elif len(unique_runs_s) == 1:
            if opt_p is not None and prior_sd_s > 0:
                nu_run = float(max(prior_df_s, 2.0))
                single_run_prior_info[s_i] = {
                    "tag": tag,
                    "mask_f": mask.astype(float),
                    "prior_sd": float(prior_sd_s),
                    "prior_df": nu_run,
                    "display_name": f"run_sd ({s_name}, prior-only)",
                }
                single_run_prec_sites.append(s_name)
                model_notes.append(
                    f"{s_name} has only 1 distinct run_id: a single run's shift is confounded with site bias "
                    f"(NOT residual noise). Injected the opted-in historical Between-Run SD prior "
                    f"(SD={prior_sd_s:.4g}, df={nu_run:.1f}) as a Student-t shift into the posterior."
                )
            else:
                model_notes.append(
                    f"{s_name} has only 1 distinct run_id (planned Between-Run SD = 0); "
                    "any unmodeled run shift is confounded with fixed site bias."
                )

    single_run_unidentifiable_precision = len(single_run_prec_sites) > 0
    vc_var_names: list[tuple[str, str]] = []

    with pm.Model(coords=coords) as model:
        # Hierarchical LMM mean structure:
        #   y_n = mu_ref + delta_BA*I(B) + delta_CA*I(C) + u_item[i] + w_si[s,i] + v_run[s,j] + eps_n
        mu_ref = pm.Normal("mu_ref", mu=y_mean, sigma=mu_ref_sigma)
        if three_way_mode == "all_pairwise":
            # Permutation-symmetric zero-sum Helmert contrast prior:
            # delta_BA, delta_CA, delta_CB all share identical marginal Normal(0, prior_bias_sd^2),
            # while adding alpha_s directly per site keeps mu_ref orthogonal to the contrasts.
            sigma_alpha = float(prior_bias_sd) / float(np.sqrt(2.0))
            z_bias = pm.Normal("z_site_bias", mu=0.0, sigma=sigma_alpha, shape=2)
            alpha_a = -z_bias[0] / float(np.sqrt(2.0)) - z_bias[1] / float(np.sqrt(6.0))
            alpha_b = z_bias[0] / float(np.sqrt(2.0)) - z_bias[1] / float(np.sqrt(6.0))
            alpha_c = float(np.sqrt(2.0 / 3.0)) * z_bias[1]
            delta_BA = pm.Deterministic("delta_BA", alpha_b - alpha_a)
            delta_CA = pm.Deterministic("delta_CA", alpha_c - alpha_a)
            pm.Deterministic("delta_CB", alpha_c - alpha_b)
            mu_lin = mu_ref + alpha_a * is_a + alpha_b * is_b + alpha_c * is_c
        else:
            delta_BA = pm.Normal("delta_BA", mu=0.0, sigma=prior_bias_sd)
            delta_CA = pm.Normal("delta_CA", mu=0.0, sigma=prior_bias_sd)
            pm.Deterministic("delta_CB", delta_CA - delta_BA)
            mu_lin = mu_ref + delta_BA * is_b + delta_CA * is_c

        # Across-item random effect — non-centered, margin- & plan-anchored prior
        if has_item_re:
            item_sd = pm.HalfStudentT("item_sd", nu=4, sigma=item_prior_scale)
            z_item = pm.Normal("z_item", mu=0.0, sigma=1.0, dims="item")
            mu_lin = mu_lin + (item_sd * z_item)[item_codes]
            vc_var_names.append(("item_sd", "item_sd"))

        # Site x Item interaction random effect — non-centered, physical-scale Half-t(7) prior
        if has_si_re:
            si_sd = pm.HalfStudentT("site_by_item_sd", nu=7, sigma=within_prior_scale)
            z_si = pm.Normal("z_si", mu=0.0, sigma=1.0, dims="site_item")
            mu_lin = mu_lin + (si_sd * z_si)[si_codes]
            vc_var_names.append(("site_by_item_sd", "site_by_item_sd"))

        # Between-run random effects per site:
        # - For R >= 2 (or nested R=1, I>=2) with opted-in historical prior: InverseGamma prior
        # - Otherwise (default): weakly informative physical-scale HalfStudentT(7)
        # - For crossed R = 1 with opted-in prior: exact analytical marginal StudentT shift
        run_sd_vars: dict[int, Any] = {}
        for s_i in range(3):
            r_meta = run_info[s_i]
            sr_meta = single_run_prior_info[s_i]
            if r_meta is not None:
                if r_meta["use_hist_ig"]:
                    r_var = pm.InverseGamma(
                        f"run_var_{r_meta['tag']}",
                        alpha=0.5 * r_meta["prior_df"],
                        beta=0.5 * r_meta["prior_df"] * (r_meta["prior_sd"] ** 2),
                    )
                    r_sd = pm.Deterministic(r_meta["var_name"], pm.math.sqrt(r_var))
                else:
                    r_sd = pm.HalfStudentT(r_meta["var_name"], nu=7, sigma=within_prior_scale)
                z_run = pm.Normal(f"z_{r_meta['var_name']}", mu=0.0, sigma=1.0, dims=r_meta["coord"])
                mu_lin = mu_lin + r_meta["mask_f"] * (r_sd * z_run)[r_meta["idx"]]
                run_sd_vars[s_i] = r_sd
                vc_var_names.append((r_meta["var_name"], r_meta["display_name"]))
            elif sr_meta is not None:
                v_single = pm.StudentT(
                    f"single_run_shift_{sr_meta['tag']}",
                    nu=sr_meta["prior_df"],
                    mu=0.0,
                    sigma=sr_meta["prior_sd"],
                )
                mu_lin = mu_lin + sr_meta["mask_f"] * v_single

        pm.Deterministic("mu_fitted", mu_lin, dims="obs_id")

        # Residual SD: pooled (homoscedastic) OR per-site (heteroscedastic), physical-scale Half-StudentT(nu=7)
        if pooled_residual_variance:
            rep_sd_scalar = pm.HalfStudentT("rep_sd_pooled", nu=7, sigma=within_prior_scale)
            obs_sigma = rep_sd_scalar
            rep_sd_by_site = [rep_sd_scalar, rep_sd_scalar, rep_sd_scalar]
            model_notes.append("Fitted with pooled (homoscedastic) residual SD across all three sites.")
        else:
            rep_sd_vec = pm.HalfStudentT("rep_sd", nu=7, sigma=within_prior_scale, dims="site")
            obs_sigma = rep_sd_vec[site_idx]
            rep_sd_by_site = [rep_sd_vec[0], rep_sd_vec[1], rep_sd_vec[2]]

        # Likelihood: Normal OR robust Student-t (nu_obs > 2 for finite variance E[eps^2] = sigma^2 * nu/(nu-2))
        if robust_likelihood:
            nu_raw = pm.Exponential("nu_obs_minus_2", lam=1.0 / 28.0)
            nu_obs = pm.Deterministic("nu_obs", nu_raw + 2.0)
            pm.StudentT("y_obs", nu=nu_obs, mu=mu_lin, sigma=obs_sigma, observed=y, dims="obs_id")
            model_notes.append(
                "Used robust Student-t likelihood (nu_obs > 2); intermediate precision uses Student-t SD sqrt(nu/(nu-2)) * sigma."
            )
        else:
            nu_obs = None
            pm.Normal("y_obs", mu=mu_lin, sigma=obs_sigma, observed=y, dims="obs_id")

        # Site intermediate precision: sigma_IP,s = sqrt(sigma_run,s^2 + Var(eps_s))
        ip_sd_vars = []
        for s_i, (s_name, tag) in enumerate(zip(site_names, site_tags)):
            rep_var_eff = (
                (rep_sd_by_site[s_i] ** 2) * (nu_obs / (nu_obs - 2.0))
                if (robust_likelihood and nu_obs is not None)
                else (rep_sd_by_site[s_i] ** 2)
            )
            if s_i in run_sd_vars:
                ip_s = pm.Deterministic(
                    f"ip_sd_{tag}",
                    pm.math.sqrt(run_sd_vars[s_i] ** 2 + rep_var_eff),
                )
            else:
                ip_s = pm.Deterministic(f"ip_sd_{tag}", pm.math.sqrt(rep_var_eff))
            ip_sd_vars.append(ip_s)

        pm.Deterministic("sd_ratio_BA", ip_sd_vars[1] / ip_sd_vars[0])
        pm.Deterministic("sd_ratio_CA", ip_sd_vars[2] / ip_sd_vars[0])

        idata = pm.sample(
            draws=n_draws,
            tune=n_warmup,
            chains=n_chains,
            cores=1,
            target_accept=target_accept,
            random_seed=seed,
            progressbar=False,
            compute_convergence_checks=False,
            compile_kwargs={"mode": "NUMBA"},
        )

        ppc_summary: dict[str, Any] | None = None
        ppc_warnings: list[str] = []
        if run_ppc:
            ppc_idata = pm.sample_posterior_predictive(
                idata,
                var_names=["y_obs"],
                random_seed=seed + 17,
                progressbar=False,
            )
            y_rep_arr = np.asarray(ppc_idata.posterior_predictive["y_obs"].values, dtype=float)
            y_rep_flat = y_rep_arr.reshape(-1, n)
            ppc_summary, ppc_warnings = _compute_ppc_summary(
                y_obs=y,
                y_rep_flat=y_rep_flat,
                site_names=site_names,
                site_masks=site_masks,
                seed=seed,
            )

    fitted_mean = np.asarray(idata.posterior["mu_fitted"].values).mean(axis=(0, 1))
    residuals_mean = y - fitted_mean

    return {
        "idata": idata,
        "vc_var_names": vc_var_names,
        "site_tags": site_tags,
        "pooled_residual_variance": pooled_residual_variance,
        "fitted": fitted_mean,
        "residuals": residuals_mean,
        "ppc": ppc_summary,
        "ppc_warnings": ppc_warnings,
        "model_notes": model_notes,
        "robust_likelihood": robust_likelihood,
        "single_run_unidentifiable_precision": single_run_unidentifiable_precision,
        "single_run_prec_sites": single_run_prec_sites,
        "nested_r1_unid_prec": nested_r1_unid_prec,
        "single_obs_si_unid_prec": single_obs_si_unid_prec,
        "prior_dominant_prec_sites": prior_dominant_prec_sites,
        "prior_dominant_prec_warnings": prior_dominant_prec_warnings,
    }


class ThreeWayBayesianLMMEvaluator(MethodTransferEvaluator):
    """Evaluates a completed three-way method transfer using PyMC (NUTS) + ArviZ."""

    REQUIRED_COLUMNS = ("site", "item_id", "run_id", "replicate", "observed_value")

    def __init__(
        self,
        n_chains: int = 4,
        n_warmup: int = 800,
        n_draws: int = 1000,
        target_accept: float = 0.92,
        hdi_prob: float = 0.95,
        robust_likelihood: bool = False,
        pooled_residual_variance: bool = False,
        sd_prior_scale_multiplier: float = 1.0,
        bias_prior_scale_multiplier: float = 1.0,
        run_prior_sensitivity_mode: str = "baseline",
        run_ppc: bool = True,
    ) -> None:
        self.n_chains = n_chains
        self.n_warmup = n_warmup
        self.n_draws = n_draws
        self.target_accept = target_accept
        self.hdi_prob = hdi_prob
        self.robust_likelihood = robust_likelihood
        self.pooled_residual_variance = pooled_residual_variance
        self.sd_prior_scale_multiplier = sd_prior_scale_multiplier
        self.bias_prior_scale_multiplier = bias_prior_scale_multiplier
        self.run_prior_sensitivity_mode = run_prior_sensitivity_mode
        self.run_ppc = run_ppc

    def validate_data(self, plan: TransferPlan, data: pd.DataFrame) -> list[str]:
        errors: list[str] = []
        missing = [c for c in self.REQUIRED_COLUMNS if c not in data.columns]
        if missing:
            errors.append(f"Missing required columns: {', '.join(missing)}")
            return errors
        if plan.transfer_type != "three_way":
            errors.append("ThreeWayBayesianLMMEvaluator requires a 'three_way' TransferPlan.")
            return errors

        site_names = list(plan.sites.keys())[:3]
        df_valid = data.copy()
        df_valid["observed_value"] = pd.to_numeric(df_valid["observed_value"], errors="coerce")
        df_valid = df_valid.dropna(subset=["observed_value"])
        if df_valid.empty:
            errors.append("No numeric values found in `observed_value`.")
            return errors

        if plan.criteria.scale == "relative_log" and (df_valid["observed_value"] <= 0).any():
            errors.append("Relative / log scale requires all `observed_value` entries to be strictly > 0.")

        present_lc = set(df_valid["site"].astype(str).str.strip().str.lower().unique())
        for s in site_names:
            if s.strip().lower() not in present_lc:
                errors.append(f"Missing observations for planned site '{s}'.")
            else:
                cnt = int((df_valid["site"].astype(str).str.strip().str.lower() == s.strip().lower()).sum())
                if cnt < 2:
                    errors.append(f"Site '{s}' requires at least 2 valid observations (found {cnt}).")
        return errors

    def evaluate(self, plan: TransferPlan, data: pd.DataFrame) -> EvaluationResult:
        errors = self.validate_data(plan, data)
        if errors:
            raise ValueError("; ".join(errors))

        site_names = list(plan.sites.keys())[:3]
        site_a, site_b, site_c = site_names[0], site_names[1], site_names[2]
        df, warnings = _clean_evaluation_df(plan, data, site_names)
        c = plan.criteria
        eff_bias_prior = c.effective_prior_bias_sd() * self.bias_prior_scale_multiplier

        planned_run_sds = {
            idx: plan.sites[sname].run_sd.sd
            for idx, sname in enumerate(site_names)
        }
        opt_in_run_priors = {
            idx: plan.sites[sname].effective_run_prior()
            for idx, sname in enumerate(site_names)
        }
        planned_si_sd = plan.shared_uncertainty.site_by_item_sd.sd

        # Hard unidentifiability fast-fail BEFORE PyMC compilation
        unidentifiable_mean = False
        if df["item_id"].nunique() == 1 and planned_si_sd > 0.0:
            unidentifiable_mean = True
            warnings.append(
                f"CRITICAL: Only 1 unique item observed while planned Site×Item SD = {planned_si_sd:.4g} > 0. "
                "Item-specific matrix bias is confounded with fixed site bias, so standalone 3-way equivalence is unidentifiable."
            )
        for s_i, s_name in enumerate(site_names):
            n_runs_s = int(df.loc[df["site"] == s_name, "run_id"].nunique())
            if n_runs_s == 1 and planned_run_sds[s_i] > 0.0 and opt_in_run_priors[s_i] is None:
                unidentifiable_mean = True
                warnings.append(
                    f"CRITICAL ({s_name}): Planned Between-Run SD > 0, but only 1 distinct run_id was observed "
                    "with no opted-in historical run prior. A single run's shift is confounded with fixed site bias, "
                    "so standalone 3-way equivalence is unidentifiable."
                )

        if unidentifiable_mean:
            mean_a = float(df.loc[df["site"] == site_a, "_y"].mean())
            mean_b = float(df.loc[df["site"] == site_b, "_y"].mean())
            mean_c = float(df.loc[df["site"] == site_c, "_y"].mean())
            raw_specs = [
                (f"{site_b} vs {site_a}", mean_b - mean_a, True),
                (f"{site_c} vs {site_a}", mean_c - mean_a, True),
            ]
            if c.three_way_mode == "all_pairwise":
                raw_specs.append((f"{site_c} vs {site_b}", mean_c - mean_b, False))
            unid_comps = [
                ComparisonOutcome(
                    comparison=lbl,
                    estimate=est_v,
                    se_or_sd=float("nan"),
                    df=None,
                    lower_bound=float("nan"),
                    upper_bound=float("nan"),
                    equivalence_lower=c.lower_margin,
                    equivalence_upper=c.upper_margin,
                    passed_mean=False,
                    p_value_or_rope_prob=0.0,
                    metric_label=(
                        "min(P(δ > L), P(δ < U))"
                        if c.bayesian_equivalence_rule == "two_one_sided"
                        else "P(δ in ROPE | data)"
                    ),
                    threshold=c.rope_prob_threshold,
                    sd_ratio_estimate=float("nan") if (c.include_precision_check and has_ratio) else None,
                    sd_ratio_upper_bound=float("nan") if (c.include_precision_check and has_ratio) else None,
                    precision_metric=0.0 if (c.include_precision_check and has_ratio) else None,
                    max_sd_ratio=c.max_sd_ratio if (c.include_precision_check and has_ratio) else None,
                    passed_precision=False if (c.include_precision_check and has_ratio) else None,
                )
                for lbl, est_v, has_ratio in raw_specs
            ]
            return EvaluationResult(
                plan_id=plan.plan_id,
                method="Three-Way Bayesian LMM (PyMC + ArviZ)",
                scale=c.scale,
                overall_pass=False,
                passed_mean_all=False,
                passed_precision_all=False if c.include_precision_check else None,
                comparisons=unid_comps,
                site_summaries=_compute_site_summaries(df, site_names, c.scale),
                diagnostics={
                    "n_observations": int(len(df)),
                    "unidentifiable": True,
                },
                warnings=warnings,
            )

        effective_pooled_resid = bool(self.pooled_residual_variance)
        if self.pooled_residual_variance and c.include_precision_check:
            effective_pooled_resid = False
            warnings.append(
                "Note: Pooled residual SD was overridden to per-site (heteroscedastic) residuals "
                "because certifying precision comparability requires unconstrained site-specific "
                "repeatability SDs (sharing one residual SD biases SD ratios toward 1.0)."
            )
        margin_hw = 0.5 * (c.upper_margin - c.lower_margin)
        within_scale_base = compute_within_prior_scale(
            plan.sites.values(), plan.shared_uncertainty, margin_hw
        )
        fit = _fit_three_way_pymc_lmm(
            df=df,
            site_names=site_names,
            prior_bias_sd=eff_bias_prior,
            margin_half_width=margin_hw,
            planned_item_sd=plan.shared_uncertainty.item_sd.sd,
            planned_si_sd=planned_si_sd,
            planned_run_sds=planned_run_sds,
            opt_in_run_priors=opt_in_run_priors,
            three_way_mode=c.three_way_mode,
            sd_prior_scale_multiplier=self.sd_prior_scale_multiplier,
            within_prior_scale_base=within_scale_base,
            run_prior_sensitivity_mode=self.run_prior_sensitivity_mode,
            pooled_residual_variance=effective_pooled_resid,
            n_chains=self.n_chains,
            n_warmup=self.n_warmup,
            n_draws=self.n_draws,
            target_accept=self.target_accept,
            robust_likelihood=self.robust_likelihood,
            run_ppc=self.run_ppc,
            seed=c.random_seed,
        )
        warnings.extend(fit["model_notes"])
        warnings.extend(fit["ppc_warnings"])
        single_run_prec_block = bool(
            c.include_precision_check and fit.get("single_run_unidentifiable_precision", False)
        )
        nested_r1_prec_block = bool(
            c.include_precision_check and fit.get("nested_r1_unid_prec", False)
        )
        single_obs_si_prec_block = bool(
            c.include_precision_check and fit.get("single_obs_si_unid_prec", False)
        )
        prior_dom_prec_block = bool(
            c.include_precision_check and bool(fit.get("prior_dominant_prec_sites"))
        )
        precision_blocked = (
            single_run_prec_block
            or nested_r1_prec_block
            or single_obs_si_prec_block
            or prior_dom_prec_block
        )
        if single_run_prec_block:
            blocked_sites = ", ".join(fit.get("single_run_prec_sites", []))
            warnings.append(
                f"Precision comparability check FAILED (unidentifiable): {blocked_sites} has only 1 experimental run "
                "with planned Between-Run SD > 0. Mean equivalence borrowed the opted-in historical run prior, "
                "but certifying intermediate precision comparability requires >= 2 experimental runs per site."
            )
        if nested_r1_prec_block:
            warnings.append(
                "Precision comparability check FAILED (unidentifiable): nested R=1 assigns 1 unique run per (site, item) cell, "
                "confounding per-site run variance with site×item variance. Increase n_runs >= 2."
            )
        if single_obs_si_prec_block:
            warnings.append(
                "Precision comparability check FAILED (unidentifiable): 1 observation per (site, item) cell "
                "with planned Site×Item SD > 0 confounds site×item variance into every site's residual variance, "
                "biasing the SD ratio toward 1.0. Increase n_runs or n_reps >= 2."
            )
        if prior_dom_prec_block:
            warnings.extend(fit["prior_dominant_prec_warnings"])

        idata = fit["idata"]
        n_divergences = int(np.asarray(idata.sample_stats["diverging"].values).sum())
        if n_divergences > 0:
            warnings.append(
                f"NUTS reported {n_divergences} divergent transition(s). "
                "Consider increasing `target_accept` (e.g. 0.95–0.98) or tune iterations."
            )

        contrast_specs = [
            (f"{site_b} vs {site_a}", "delta_BA", "sd_ratio_BA"),
            (f"{site_c} vs {site_a}", "delta_CA", "sd_ratio_CA"),
        ]
        if c.three_way_mode == "all_pairwise":
            contrast_specs.append((f"{site_c} vs {site_b}", "delta_CB", None))

        contrast_var_names = [v for _, v, _ in contrast_specs]
        rhat_ds = az.rhat(idata, var_names=contrast_var_names)
        ess_bulk_ds = az.ess(idata, var_names=contrast_var_names, method="bulk")
        ess_tail_ds = az.ess(idata, var_names=contrast_var_names, method="tail")

        comparisons: list[ComparisonOutcome] = []
        posterior_draws: dict[str, list[float]] = {}
        posterior_chains_out: dict[str, list[list[float]]] = {}
        max_rhat = 1.0
        min_ess_bulk = float("inf")
        min_ess_tail = float("inf")
        prec_threshold = 1.0 - c.precision_alpha

        joint_in_rope_mask: np.ndarray | None = None
        if c.bayesian_equivalence_rule == "two_one_sided":
            decision_interval_label = f"{100.0 * (2.0 * c.rope_prob_threshold - 1.0):.0f}% ETI"
        else:
            decision_interval_label = f"{self.hdi_prob:.0%} HDI"

        for label, var_name, ratio_var in contrast_specs:
            ch_arr = np.asarray(idata.posterior[var_name].values, dtype=float)
            flat = ch_arr.reshape(-1)
            mean_est = float(np.mean(flat))
            sd_post = float(np.std(flat, ddof=1))

            in_rope = (flat > c.lower_margin) & (flat < c.upper_margin)
            joint_in_rope_mask = in_rope if joint_in_rope_mask is None else (joint_in_rope_mask & in_rope)
            p_gt_l = float(np.mean(flat > c.lower_margin))
            p_lt_u = float(np.mean(flat < c.upper_margin))
            if c.bayesian_equivalence_rule == "two_one_sided":
                # Align interval exactly with min(P(delta > L), P(delta < U)) >= rope_prob_threshold
                # (equal-tailed credible interval: e.g. 90% ETI for threshold = 0.95).
                tail = max(min(1.0 - c.rope_prob_threshold, 0.5), 0.0)
                q_lo, q_hi = np.quantile(flat, [tail, 1.0 - tail])
                hdi_lo, hdi_hi = float(q_lo), float(q_hi)
                equiv_prob = min(p_gt_l, p_lt_u)
                metric_lbl = "min(P(δ > L), P(δ < U))"
            else:
                hdi_bounds = np.asarray(az.hdi(flat, prob=self.hdi_prob), dtype=float).reshape(-1)
                hdi_lo, hdi_hi = float(hdi_bounds[0]), float(hdi_bounds[1])
                equiv_prob = float(np.mean(in_rope))
                metric_lbl = "P(δ in ROPE | data)"
            passed_mean = bool(equiv_prob >= c.rope_prob_threshold)
            if (
                c.bayesian_equivalence_rule == "joint_rope"
                and passed_mean
                and (hdi_lo < c.lower_margin or hdi_hi > c.upper_margin)
            ):
                warnings.append(
                    f"Note ({label}): {metric_lbl} = {equiv_prob:.2%} met the {c.rope_prob_threshold:.0%} "
                    f"threshold while the two-sided {self.hdi_prob:.0%} HDI slightly extends past a margin "
                    "(an expected asymmetry when posterior tail mass is concentrated on one side)."
                )

            r_hat = _extract_scalar_stat(rhat_ds, var_name)
            ess_b = _extract_scalar_stat(ess_bulk_ds, var_name)
            ess_t = _extract_scalar_stat(ess_tail_ds, var_name)
            max_rhat = max(max_rhat, r_hat)
            min_ess_bulk = min(min_ess_bulk, ess_b)
            min_ess_tail = min(min_ess_tail, ess_t)

            sd_ratio_est: float | None = None
            sd_ratio_ub: float | None = None
            prec_prob: float | None = None
            passed_prec: bool | None = None
            if c.include_precision_check and ratio_var is not None:
                if precision_blocked:
                    sd_ratio_est = float("nan")
                    sd_ratio_ub = float("nan")
                    prec_prob = 0.0
                    passed_prec = False
                else:
                    ratio_draws = np.asarray(idata.posterior[ratio_var].values, dtype=float).reshape(-1)
                    sd_ratio_est = float(np.median(ratio_draws))
                    sd_ratio_ub = float(np.quantile(ratio_draws, 1.0 - c.precision_alpha))
                    prec_prob = float(np.mean(ratio_draws < c.max_sd_ratio))
                    passed_prec = bool(prec_prob >= prec_threshold)

            comparisons.append(
                ComparisonOutcome(
                    comparison=label,
                    estimate=mean_est,
                    se_or_sd=sd_post,
                    df=None,
                    lower_bound=hdi_lo,
                    upper_bound=hdi_hi,
                    equivalence_lower=c.lower_margin,
                    equivalence_upper=c.upper_margin,
                    passed_mean=passed_mean,
                    p_value_or_rope_prob=equiv_prob,
                    metric_label=metric_lbl,
                    threshold=c.rope_prob_threshold,
                    r_hat=r_hat,
                    ess=ess_b,
                    sd_ratio_estimate=sd_ratio_est,
                    sd_ratio_upper_bound=sd_ratio_ub,
                    precision_metric=prec_prob,
                    max_sd_ratio=c.max_sd_ratio if (c.include_precision_check and ratio_var is not None) else None,
                    passed_precision=passed_prec,
                )
            )
            posterior_draws[label] = flat.tolist()
            posterior_chains_out[label] = ch_arr.tolist()

        if max_rhat > 1.05:
            warnings.append(
                f"MCMC convergence warning: max ArviZ R-hat = {max_rhat:.3f} (> 1.05). "
                "Consider increasing tune/draws."
            )
        if min_ess_bulk < 400:
            warnings.append(
                f"Low effective sample size warning: min ArviZ Bulk ESS = {min_ess_bulk:.0f} (< 400)."
            )

        # Variance component posterior summaries via ArviZ HDI
        vc_medians: dict[str, float] = {}
        vc_hdis: dict[str, tuple[float, float]] = {}
        for var_name, disp_name in fit["vc_var_names"]:
            arr = np.asarray(idata.posterior[var_name].values, dtype=float).reshape(-1)
            hdi_v = np.asarray(az.hdi(arr, prob=self.hdi_prob), dtype=float).reshape(-1)
            vc_medians[disp_name] = float(np.median(arr))
            vc_hdis[disp_name] = (float(hdi_v[0]), float(hdi_v[1]))

        if effective_pooled_resid:
            r_flat = np.asarray(idata.posterior["rep_sd_pooled"].values, dtype=float).reshape(-1)
            r_hdi = np.asarray(az.hdi(r_flat, prob=self.hdi_prob), dtype=float).reshape(-1)
            vc_medians["rep_sd (pooled)"] = float(np.median(r_flat))
            vc_hdis["rep_sd (pooled)"] = (float(r_hdi[0]), float(r_hdi[1]))
            for s_name, tag in zip(site_names, fit["site_tags"]):
                ip_flat = np.asarray(idata.posterior[f"ip_sd_{tag}"].values, dtype=float).reshape(-1)
                ip_hdi = np.asarray(az.hdi(ip_flat, prob=self.hdi_prob), dtype=float).reshape(-1)
                vc_medians[f"IP_sd ({s_name})"] = float(np.median(ip_flat))
                vc_hdis[f"IP_sd ({s_name})"] = (float(ip_hdi[0]), float(ip_hdi[1]))
            rep_summary_var = "rep_sd_pooled"
        else:
            rep_all = np.asarray(idata.posterior["rep_sd"].values, dtype=float)
            for s_i, (s_name, tag) in enumerate(zip(site_names, fit["site_tags"])):
                r_flat = rep_all[:, :, s_i].reshape(-1)
                r_hdi = np.asarray(az.hdi(r_flat, prob=self.hdi_prob), dtype=float).reshape(-1)
                vc_medians[f"rep_sd ({s_name})"] = float(np.median(r_flat))
                vc_hdis[f"rep_sd ({s_name})"] = (float(r_hdi[0]), float(r_hdi[1]))

                ip_flat = np.asarray(idata.posterior[f"ip_sd_{tag}"].values, dtype=float).reshape(-1)
                ip_hdi = np.asarray(az.hdi(ip_flat, prob=self.hdi_prob), dtype=float).reshape(-1)
                vc_medians[f"IP_sd ({s_name})"] = float(np.median(ip_flat))
                vc_hdis[f"IP_sd ({s_name})"] = (float(ip_hdi[0]), float(ip_hdi[1]))
            rep_summary_var = "rep_sd"

        # Official ArviZ summary table
        summary_vars = list(contrast_var_names) + [v for v, _ in fit["vc_var_names"]] + [rep_summary_var]
        if c.include_precision_check and not precision_blocked:
            summary_vars.extend(["sd_ratio_BA", "sd_ratio_CA"])
        if self.robust_likelihood:
            summary_vars.append("nu_obs")
        az_summary_df = az.summary(
            idata,
            var_names=summary_vars,
            ci_prob=self.hdi_prob,
            ci_kind="hdi",
        ).reset_index()
        az_summary_records = az_summary_df.to_dict(orient="records")

        passed_mean_all = all(comp.passed_mean for comp in comparisons)
        prec_checks = [comp.passed_precision for comp in comparisons if comp.passed_precision is not None]
        passed_prec_all = all(prec_checks) if prec_checks else None
        overall_pass = passed_mean_all and (passed_prec_all if passed_prec_all is not None else True)

        return EvaluationResult(
            plan_id=plan.plan_id,
            method="Three-Way Bayesian LMM (PyMC + ArviZ)",
            scale=c.scale,
            overall_pass=overall_pass,
            passed_mean_all=passed_mean_all,
            passed_precision_all=passed_prec_all,
            comparisons=comparisons,
            site_summaries=_compute_site_summaries(df, site_names, c.scale),
            variance_components=vc_medians,
            variance_component_intervals=vc_hdis,
            diagnostics={
                "backend": f"PyMC {pm.__version__} (NUTS / NUMBA) + ArviZ {az.__version__}",
                "likelihood": "Student-t (robust)" if self.robust_likelihood else "Normal",
                "residual_variance_model": (
                    "Pooled (homoscedastic)" if effective_pooled_resid else "Per-site (heteroscedastic)"
                ),
                "n_chains": self.n_chains,
                "n_warmup": self.n_warmup,
                "n_draws_per_chain": self.n_draws,
                "total_posterior_draws": self.n_chains * self.n_draws,
                "target_accept": self.target_accept,
                "divergences": n_divergences,
                "hdi_prob": f"{self.hdi_prob:.0%}",
                "decision_interval": decision_interval_label,
                "max_r_hat": max_rhat,
                "min_ess": min_ess_bulk,
                "min_ess_tail": min_ess_tail,
                "n_observations": int(len(df)),
                "prior_bias_sd": eff_bias_prior,
                "sd_prior_scale_multiplier": self.sd_prior_scale_multiplier,
                "within_prior_scale": within_scale_base * self.sd_prior_scale_multiplier,
                "bayesian_equivalence_rule": c.bayesian_equivalence_rule,
                "joint_rope_prob": float(np.mean(joint_in_rope_mask)) if joint_in_rope_mask is not None else None,
                "arviz_summary": az_summary_records,
                "ppc": fit["ppc"],
            },
            residuals=[float(v) for v in fit["residuals"]],
            fitted_values=[float(v) for v in fit["fitted"]],
            posterior_draws=posterior_draws,
            posterior_chains=posterior_chains_out,
            warnings=warnings,
        )


def run_prior_sensitivity_analysis(
    plan: TransferPlan,
    data: pd.DataFrame,
    base_evaluator: ThreeWayBayesianLMMEvaluator,
) -> pd.DataFrame:
    """Compare Baseline, Wider/Skeptical (less zero-shrinkage), and Narrower prior regimes on the same dataset.

    Note for Equivalence Testing:
        Because 0 lies inside the equivalence region [L, U], a WIDER/diffuse prior on delta
        exerts less shrinkage toward 0 and is the conservative/skeptical stress test, whereas
        a NARROWER prior pulls estimates toward 0 and is anti-conservative for equivalence.
    """
    base_sd_mult = base_evaluator.sd_prior_scale_multiplier
    regimes = [
        ("Baseline (Planned Prior)", 1.0, base_sd_mult, "baseline"),
        ("Wider / Skeptical for Equivalence (2.5× τ, 2.0× SD scale / Weak Run)", 2.5, max(base_sd_mult * 2.0, 2.0), "wider_weak"),
        ("Narrower / Stronger Zero-Shrinkage (0.5× τ, 0.5× SD scale)", 0.5, max(base_sd_mult * 0.5, 0.5), "narrower"),
    ]
    rows: list[dict[str, Any]] = []
    # Use streamlined draws for fast interactive sensitivity check while keeping solid convergence
    sens_chains = min(base_evaluator.n_chains, 2)
    sens_warm = min(base_evaluator.n_warmup, 500)
    sens_draws = min(base_evaluator.n_draws, 600)

    for regime_label, bias_mult, sd_mult, run_sens_mode in regimes:
        ev = ThreeWayBayesianLMMEvaluator(
            n_chains=sens_chains,
            n_warmup=sens_warm,
            n_draws=sens_draws,
            target_accept=base_evaluator.target_accept,
            hdi_prob=base_evaluator.hdi_prob,
            robust_likelihood=base_evaluator.robust_likelihood,
            pooled_residual_variance=base_evaluator.pooled_residual_variance,
            sd_prior_scale_multiplier=sd_mult,
            bias_prior_scale_multiplier=bias_mult,
            run_prior_sensitivity_mode=run_sens_mode,
            run_ppc=False,
        )
        res = ev.evaluate(plan, data)
        for comp in res.comparisons:
            rows.append(
                {
                    "Prior Regime": regime_label,
                    "Comparison": comp.comparison,
                    "Post Mean": comp.estimate,
                    "HDI Lower": comp.lower_bound,
                    "HDI Upper": comp.upper_bound,
                    "P(δ ∈ ROPE)": comp.p_value_or_rope_prob,
                    "R-hat": comp.r_hat,
                    "Decision": "PASS" if comp.passed_mean else "FAIL",
                }
            )
    return pd.DataFrame(rows)
