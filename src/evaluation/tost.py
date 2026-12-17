"""Two-Way Method Transfer Evaluator: Hierarchical REML Linear Mixed Model + TOST + Precision F-Test.

ARCHITECTURAL ROLE (Step 2 Two-Way Engine — pure NumPy/SciPy/Pandas, no Streamlit):
- Implements `MethodTransferEvaluator` for `transfer_type == "two_way"`.
- Exports shared helpers `_clean_evaluation_df`, `_build_indicator_matrix`, and `_compute_site_summaries`
  that are reused by `bayesian_lmm.py` (do NOT duplicate data-cleaning logic in `bayesian_lmm.py`).

WHY CUSTOM REML INSTEAD OF `statsmodels.MixedLM`:
1. `statsmodels.MixedLM` uses asymptotic Wald z-tests (infinite df), which are anti-conservative
   for small method transfers; here we compute exact REML Fisher-information Satterthwaite df
   matching SAS `PROC MIXED DDFM=SATTERTH` and R's `lmerTest` (Fai & Cornelius, 1996).
2. `statsmodels.MixedLM` lacks heteroscedastic per-site residual variances (`rep_sd_A != rep_sd_B`)
   and struggles with crossed random effects (`Item x Run`) on small datasets.

KEY NUMERICAL INVARIANTS:
- Exact paired-t fast path handles the 1-obs-per-item paired case without numerical optimization.
- `active_idx` excludes variance components stuck at the 0 boundary before pseudo-inverting
  the REML Fisher information matrix `I_reml`, preventing singular Satterthwaite df explosions.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.data_ingestion import (
    estimate_uncertainty_from_dataframe,
    extract_orthogonal_ip_ms_terms,
    log_sd_to_cv,
)
from src.evaluation.interface import (
    ComparisonOutcome,
    EvaluationResult,
    MethodTransferEvaluator,
)
from src.models import TransferPlan
from src.power_analysis import compute_mls_precision_test


def _clean_evaluation_df(
    plan: TransferPlan,
    data: pd.DataFrame,
    expected_sites: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Standardize and filter observed run-sheet DataFrame for evaluation."""
    warnings: list[str] = []
    df = data.copy()
    df["site"] = df["site"].astype(str).str.strip()
    df["item_id"] = df["item_id"].astype(str).str.strip()
    df["run_id"] = df["run_id"].astype(str).str.strip()
    df["observed_value"] = pd.to_numeric(df["observed_value"], errors="coerce")

    n_missing = int(df["observed_value"].isna().sum())
    if n_missing > 0:
        warnings.append(f"Excluded {n_missing} row(s) with missing or non-numeric `observed_value`.")
        df = df.dropna(subset=["observed_value"]).reset_index(drop=True)

    # Match sites (case-insensitive mapping to canonical plan site names)
    canon_map = {s.strip().lower(): s for s in expected_sites}
    df["_site_lc"] = df["site"].str.lower()
    unknown_sites = sorted(set(df.loc[~df["_site_lc"].isin(canon_map), "site"].tolist()))
    if unknown_sites:
        warnings.append(
            f"Ignored rows from sites not in this plan: {', '.join(unknown_sites)}."
        )
    df = df.loc[df["_site_lc"].isin(canon_map)].copy()
    df["site"] = df["_site_lc"].map(canon_map)
    df = df.drop(columns=["_site_lc"]).reset_index(drop=True)

    if plan.criteria.scale == "relative_log":
        if (df["observed_value"] <= 0).any():
            raise ValueError("Relative / log scale requires all observed values to be strictly > 0.")
        df["_y"] = np.log(df["observed_value"].to_numpy(dtype=float))
    else:
        df["_y"] = df["observed_value"].to_numpy(dtype=float)

    return df, warnings


def _build_indicator_matrix(labels: np.ndarray) -> np.ndarray:
    """Build N x G 0/1 design matrix for a grouping factor."""
    _, inv = np.unique(labels, return_inverse=True)
    n = len(labels)
    g = int(inv.max()) + 1 if n > 0 else 0
    z = np.zeros((n, g), dtype=float)
    if n > 0:
        z[np.arange(n), inv] = 1.0
    return z


def _fit_two_way_reml_lmm(
    df: pd.DataFrame,
    site_ref: str,
    site_rec: str,
    pooled_residual_variance: bool = False,
    planned_run_sds: dict[str, float] | None = None,
    planned_si_sd: float = 0.0,
) -> dict[str, Any]:
    """Fit exact REML Linear Mixed Model for a balanced paired 2-way transfer with Satterthwaite df.

    Model:
        y = mu_A + delta_B * I(site == B) + u_item + w_site_item + v_run(site) + eps(site)

    Identifiable random effects are determined automatically from the observed data structure.
    In the pure paired-differences case (1 obs per item per site), reduces exactly to the
    paired t-test.
    """
    y = df["_y"].to_numpy(dtype=float)
    n = len(y)
    is_rec = (df["site"].to_numpy() == site_rec).astype(float)
    is_ref = 1.0 - is_rec
    X = np.column_stack([np.ones(n, dtype=float), is_rec])  # beta = [mu_A, delta_B]
    c_vec = np.array([0.0, 1.0], dtype=float)

    # Check exact closed-form special case 1: Paired with 1 observation per item per site
    counts_per_si = df.groupby(["site", "item_id"]).size()
    shared_items = sorted(
        set(df.loc[df["site"] == site_ref, "item_id"]) & set(df.loc[df["site"] == site_rec, "item_id"])
    )
    all_items = sorted(set(df["item_id"]))
    n_runs_ref = df.loc[df["site"] == site_ref, "run_id"].nunique()
    n_runs_rec = df.loc[df["site"] == site_rec, "run_id"].nunique()

    n_ref_rows = int((df["site"] == site_ref).sum())
    n_rec_rows = int((df["site"] == site_rec).sum())

    if (
        len(shared_items) == len(all_items)
        and len(shared_items) >= 2
        and (counts_per_si == 1).all()
        and (n_runs_ref <= 1 or n_runs_ref == n_ref_rows)
        and (n_runs_rec <= 1 or n_runs_rec == n_rec_rows)
    ):
        piv = df.pivot(index="item_id", columns="site", values="_y").loc[shared_items]
        diffs = (piv[site_rec] - piv[site_ref]).to_numpy(dtype=float)
        est = float(np.mean(diffs))
        sd_diff = float(np.std(diffs, ddof=1))
        se = sd_diff / math.sqrt(len(diffs))
        df_satt = float(len(diffs) - 1)
        # Fitted values and residuals under paired additive model
        item_means = piv.mean(axis=1)
        grand_half_diff = 0.5 * est
        fitted = np.array(
            [
                float(item_means[row.item_id]) + (grand_half_diff if row.site == site_rec else -grand_half_diff)
                for row in df.itertuples(index=False)
            ]
        )
        resid = y - fitted
        # Unbiased across-item SD: Var((y_A + y_B)/2) = sigma_item^2 + 0.25 * Var(y_B - y_A)
        var_item_net = max(float(np.var(item_means.to_numpy(), ddof=1)) - 0.25 * (sd_diff ** 2), 0.0) if len(shared_items) > 1 else 0.0
        sd_item = math.sqrt(var_item_net)
        sd_rep = sd_diff / math.sqrt(2.0)
        paired_notes = ["Exact paired t-test reduction (1 observation per item per site)."]
        mean_identifiable = True
        if planned_run_sds:
            for s_name, n_r_s in [(site_ref, n_runs_ref), (site_rec, n_runs_rec)]:
                if n_r_s == 1 and planned_run_sds.get(s_name, 0.0) > 0:
                    mean_identifiable = False
                    paired_notes.append(
                        f"CRITICAL ({s_name}): Planned Between-Run SD > 0 but only 1 distinct run_id was "
                        "observed. Any single-run shift is confounded with fixed site bias (not residual error), "
                        "so standalone frequentist TOST is unidentifiable and cannot control Type I error."
                    )
        if len(all_items) == 1 and planned_si_sd > 0:
            mean_identifiable = False
            paired_notes.append(
                f"CRITICAL: Only 1 item observed while planned Site×Item SD = {planned_si_sd:.4g} > 0. "
                "Item-specific matrix bias is confounded with fixed site bias (unidentifiable)."
            )
        return {
            "estimate": est,
            "se": se if mean_identifiable else float("nan"),
            "df": df_satt if mean_identifiable else float("nan"),
            "beta": np.array([float(piv[site_ref].mean()), est]),
            "variance_components": {
                "item_sd": sd_item,
                "site_by_item_sd": 0.0,
                f"run_sd ({site_ref})": 0.0,
                f"run_sd ({site_rec})": 0.0,
                f"rep_sd ({site_ref})": sd_rep,
                f"rep_sd ({site_rec})": sd_rep,
            },
            "site_ip_sds": {site_ref: sd_rep, site_rec: sd_rep},
            "site_ip_dfs": {site_ref: df_satt, site_rec: df_satt},
            "site_mls_terms": None,
            "mean_identifiable": mean_identifiable,
            "precision_identifiable": False,
            "fitted": fitted,
            "residuals": resid,
            "reml_converged": True,
            "model_notes": paired_notes,
        }

    # Determine identifiable random-effect covariance basis matrices G_k = Z_k Z_k^T
    # Residual matrices per site: R_ref = diag(is_ref), R_rec = diag(is_rec)
    comp_names: list[str] = []
    basis_mats: list[np.ndarray] = []
    model_notes: list[str] = []

    # 1. Across-item random effect (identifiable if >= 2 unique items and average obs/item > 1)
    n_items_total = df["item_id"].nunique()
    if n_items_total >= 2 and n > n_items_total + 1:
        z_item = _build_indicator_matrix(df["item_id"].to_numpy())
        comp_names.append("item_var")
        basis_mats.append(z_item @ z_item.T)

    # 2. Site × Item interaction (identifiable if paired, >= 2 shared items, and not collinear
    #    with per-site residuals or 1-run-per-item nested runs: G_si = G_run_ref + G_run_rec).
    n_si_cells = df.groupby(["site", "item_id"]).ngroups
    n_si_ref = int(df.loc[is_ref > 0.5, "item_id"].nunique())
    n_si_rec = int(df.loc[is_rec > 0.5, "item_id"].nunique())
    n_si_run_cells = df.groupby(["site", "item_id", "run_id"]).ngroups
    runs_collinear_with_si = (
        n_si_run_cells == n_si_cells
        and n_runs_ref == n_si_ref
        and n_runs_rec == n_si_rec
        and n_runs_ref >= 2
        and n_runs_rec >= 2
    )
    single_obs_per_cell_site = (not pooled_residual_variance) and (
        n_ref_rows <= n_si_ref or n_rec_rows <= n_si_rec
    )
    if len(shared_items) >= 2 and n > n_si_cells + 1:
        if runs_collinear_with_si:
            model_notes.append(
                "Each (site, item) cell has a single unique run_id (nested R=1); site×item interaction "
                "is collinear with per-site run effects and is absorbed into run_sd to keep REML identifiable."
            )
        elif single_obs_per_cell_site:
            model_notes.append(
                "At least one site has only 1 observation per (site, item) cell; site×item interaction "
                "is collinear with heteroscedastic residual variance and is omitted to keep REML identifiable."
            )
        else:
            si_labels = (df["site"] + "__" + df["item_id"]).to_numpy()
            z_si = _build_indicator_matrix(si_labels)
            comp_names.append("si_var")
            basis_mats.append(z_si @ z_si.T)

    # 3. Between-run random effects per site (identifiable if >= 2 distinct runs at that site & obs > runs)
    mean_identifiable = True
    single_run_unid = False
    if n_items_total == 1 and planned_si_sd > 0:
        mean_identifiable = False
        model_notes.append(
            f"CRITICAL: Only 1 item observed while planned Site×Item SD = {planned_si_sd:.4g} > 0. "
            "Item-specific matrix bias is confounded with fixed site bias, so standalone frequentist TOST is unidentifiable."
        )
    for s_tag, s_name, mask in [("ref", site_ref, is_ref), ("rec", site_rec, is_rec)]:
        sub_mask = mask > 0.5
        n_s = int(sub_mask.sum())
        runs_s = df.loc[sub_mask, "run_id"].to_numpy()
        n_runs_s = len(np.unique(runs_s))
        if n_runs_s >= 2 and n_s > n_runs_s:
            z_run_full = np.zeros((n, n_runs_s), dtype=float)
            z_run_full[sub_mask, :] = _build_indicator_matrix(runs_s)
            comp_names.append(f"run_var_{s_tag}")
            basis_mats.append(z_run_full @ z_run_full.T)
        elif n_runs_s == 1:
            if planned_run_sds and planned_run_sds.get(s_name, 0.0) > 0:
                mean_identifiable = False
                single_run_unid = True
                model_notes.append(
                    f"CRITICAL ({s_name}): Planned Between-Run SD > 0, but only 1 distinct run_id was observed. "
                    "A single run's shift is confounded with fixed site bias (NOT within-site residual noise); "
                    "standalone frequentist TOST is unidentifiable and cannot control Type I error without >= 2 runs."
                )
            else:
                model_notes.append(
                    f"{s_name} has only 1 distinct run_id; any unmodeled between-run shift is confounded "
                    "with fixed site bias rather than residual error."
                )

    nested_r1_unid_prec = bool(
        runs_collinear_with_si
        and (
            planned_run_sds is None
            or any(planned_run_sds.get(sn, 0.0) > 0 for sn in (site_ref, site_rec))
        )
    )
    precision_identifiable = not (single_run_unid or nested_r1_unid_prec)
    if nested_r1_unid_prec:
        model_notes.append(
            "Precision comparability unidentifiable: each (site, item) cell has 1 unique run (nested R=1) "
            "with planned Between-Run SD > 0, so per-site run variance cannot be separated from item / site×item variance."
        )

    # 4. Within-run / residual variance (pooled homoscedastic OR per-site heteroscedastic)
    if pooled_residual_variance:
        comp_names.append("rep_var_pooled")
        basis_mats.append(np.eye(n, dtype=float))
        resid_indices = (comp_names.index("rep_var_pooled"),)
        model_notes.append("Fitted with pooled (homoscedastic) residual variance across sites.")
    else:
        comp_names.append("rep_var_ref")
        basis_mats.append(np.diag(is_ref))
        comp_names.append("rep_var_rec")
        basis_mats.append(np.diag(is_rec))
        resid_indices = (comp_names.index("rep_var_ref"), comp_names.index("rep_var_rec"))

    k_total = len(comp_names)

    y_var_scale = max(float(np.var(y, ddof=1)), 1e-18)
    y_mean = float(np.mean(y))
    if n > n_si_cells and n_si_cells >= 2:
        si_m_row = df.groupby(["site", "item_id"])["_y"].transform("mean").to_numpy(dtype=float)
        w_raw = float(np.sum((y - si_m_row) ** 2) / float(n - n_si_cells))
    elif n_items_total >= 2 and n > n_items_total + 1:
        site_m_row = df.groupby("site")["_y"].transform("mean").to_numpy(dtype=float)
        item_m_row = df.groupby("item_id")["_y"].transform("mean").to_numpy(dtype=float)
        w_raw = float(np.sum((y - site_m_row - item_m_row + y_mean) ** 2) / float(max(n - n_items_total - 1, 1)))
    else:
        s_m_row = df.groupby("site")["_y"].transform("mean").to_numpy(dtype=float)
        w_raw = float(np.sum((y - s_m_row) ** 2) / float(max(n - 2, 1)))
    within_var_scale = max(w_raw, 1e-12 * max(y_var_scale, 1.0), 1e-18)
    min_resid_var = within_var_scale * 1e-6

    comp_scales = np.array(
        [
            max(y_var_scale - within_var_scale, within_var_scale) if cname == "item_var" else within_var_scale
            for cname in comp_names
        ],
        dtype=float,
    )

    def build_v(theta: np.ndarray) -> np.ndarray:
        V = np.zeros((n, n), dtype=float)
        for val, mat in zip(theta, basis_mats):
            if val > 0:
                V += val * mat
        return V

    eye_n = np.eye(n, dtype=float)

    def reml_nll_and_grad(theta_tilde: np.ndarray) -> tuple[float, np.ndarray]:
        theta = np.maximum(theta_tilde * comp_scales, 0.0)
        V = build_v(theta)
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(k_total, dtype=float)
        logdet_V = 2.0 * float(np.sum(np.log(np.diag(L))))
        L_inv = np.linalg.solve(L, eye_n)
        UX = L_inv @ X
        uy = L_inv @ y
        XtVinvX = UX.T @ UX
        try:
            Lx = np.linalg.cholesky(XtVinvX)
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(k_total, dtype=float)
        logdet_X = 2.0 * float(np.sum(np.log(np.diag(Lx))))
        beta = np.linalg.solve(XtVinvX, UX.T @ uy)
        resid_u = uy - UX @ beta
        quad = float(resid_u @ resid_u)
        nll = 0.5 * (logdet_V + logdet_X + quad)

        V_inv = L_inv.T @ L_inv
        C_beta = np.linalg.inv(XtVinvX)
        V_inv_X = V_inv @ X
        P = V_inv - V_inv_X @ C_beta @ V_inv_X.T
        py = L_inv.T @ resid_u
        grad = np.empty(k_total, dtype=float)
        for idx, G_a in enumerate(basis_mats):
            tr_PG = float(np.sum(P * G_a))
            py_G_py = float(py @ (G_a @ py))
            grad[idx] = 0.5 * (tr_PG - py_G_py) * comp_scales[idx]
        return nll, grad

    init_tilde = np.empty(k_total, dtype=float)
    bounds_tilde: list[tuple[float, float]] = []
    for idx, cname in enumerate(comp_names):
        hi_bound = max(1000.0, (20.0 * y_var_scale) / comp_scales[idx])
        if idx in resid_indices:
            init_tilde[idx] = 0.5
            bounds_tilde.append((1e-6, hi_bound))
        elif cname == "item_var":
            init_tilde[idx] = 1.0
            bounds_tilde.append((0.0, hi_bound))
        else:
            init_tilde[idx] = 0.25
            bounds_tilde.append((0.0, hi_bound))

    opt = optimize.minimize(
        reml_nll_and_grad,
        x0=init_tilde,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds_tilde,
        options={"ftol": 1e-9, "gtol": 1e-7, "maxiter": 400},
    )
    theta_hat = np.maximum(opt.x * comp_scales, 0.0)
    for r_i in resid_indices:
        theta_hat[r_i] = max(theta_hat[r_i], min_resid_var)

    # Exact GLS estimates at REML optimum
    V_hat = build_v(theta_hat)
    V_inv = np.linalg.inv(V_hat)
    XtVinvX = X.T @ V_inv @ X
    cov_beta = np.linalg.inv(XtVinvX)
    beta_hat = cov_beta @ (X.T @ V_inv @ y)
    est = float(c_vec @ beta_hat)
    var_est = float(c_vec @ cov_beta @ c_vec)
    se = math.sqrt(max(var_est, 1e-18))

    # Exact REML Satterthwaite df (Fai & Cornelius, 1996; Kuznetsova et al., 2017 / lmerTest):
    #   Let P = V^-1 - V^-1 X C_beta X^T V^-1 (REML residual projection matrix).
    #   1. Expected REML Fisher information of variance components theta:
    #        I_REML[a, b] = 0.5 * tr(P G_a P G_b) = 0.5 * sum_{i,j} (P G_a)_{ij} * (P G_b)_{ji}
    #      so asymptotic Cov(theta_hat) ≈ I_REML^-1 (restricted to interior active_idx components).
    #   2. Gradient of contrast variance f(theta) = c^T (X^T V(theta)^-1 X)^-1 c via d(V^-1)/dtheta_a = -V^-1 G_a V^-1:
    #        g_a = df/dtheta_a = (c^T C_beta X^T V^-1) G_a (V^-1 X C_beta c)
    #   3. Delta-method variance Var(f(theta_hat)) ≈ g^T I_REML^-1 g matched to scaled chi2 gives:
    #        nu_Satt = 2 * f(theta_hat)^2 / (g^T I_REML^-1 g).
    active_idx = [
        i
        for i in range(k_total)
        if (i in resid_indices or theta_hat[i] > comp_scales[i] * 1e-7)
    ]
    boundary_zero_names = [
        comp_names[i]
        for i in range(k_total)
        if i not in resid_indices and theta_hat[i] <= comp_scales[i] * 1e-7
    ]
    if boundary_zero_names:
        model_notes.append(
            f"REML boundary estimate (= 0) for: {', '.join(boundary_zero_names)}. "
            "Satterthwaite df reflects interior active components."
        )
    P = V_inv - V_inv @ X @ cov_beta @ X.T @ V_inv
    v_inv_x_cov_c = V_inv @ X @ cov_beta @ c_vec  # N-vector

    k_act = len(active_idx)
    I_reml = np.zeros((k_act, k_act), dtype=float)
    grad_c = np.zeros(k_act, dtype=float)
    PG_list = [P @ basis_mats[i] for i in active_idx]

    for a in range(k_act):
        G_a = basis_mats[active_idx[a]]
        grad_c[a] = float(v_inv_x_cov_c @ (G_a @ v_inv_x_cov_c))
        for b in range(a, k_act):
            val = 0.5 * float(np.sum(PG_list[a] * PG_list[b].T))
            I_reml[a, b] = val
            I_reml[b, a] = val

    max_possible_df = float(max(n - 2, 1))
    cov_theta: np.ndarray | None = None
    try:
        cov_theta = np.linalg.pinv(I_reml, rcond=1e-8)
        denom_satt = float(grad_c @ cov_theta @ grad_c)
        if denom_satt > 1e-18:
            df_satt = (2.0 * (var_est ** 2)) / denom_satt
        else:
            df_satt = max_possible_df
    except np.linalg.LinAlgError:
        df_satt = max_possible_df
    df_satt = float(np.clip(df_satt, 1.0, max_possible_df))

    # Henderson's Mixed-Model BLUP identity for total random effect u_total = Z u:
    #   Since Cov(y, u_total) = V - R = Z_cov, E[u_total | y] = (V - R) V^-1 (y - X beta_hat).
    #   Conditional residuals e_hat = y - (X beta_hat + u_hat) check within-cell normality/outliers.
    R_hat = sum(theta_hat[r_i] * basis_mats[r_i] for r_i in resid_indices)
    Z_cov = V_hat - R_hat
    marg_resid = y - X @ beta_hat
    blup_re = Z_cov @ (V_inv @ marg_resid)
    fitted = X @ beta_hat + blup_re
    cond_resid = y - fitted

    # Extract variance components cleanly
    vc_map = {name: float(theta_hat[i]) for i, name in enumerate(comp_names)}
    v_item = vc_map.get("item_var", 0.0)
    v_si = vc_map.get("si_var", 0.0)
    v_run_ref = vc_map.get("run_var_ref", 0.0)
    v_run_rec = vc_map.get("run_var_rec", 0.0)
    if pooled_residual_variance:
        v_rep_ref = vc_map["rep_var_pooled"]
        v_rep_rec = vc_map["rep_var_pooled"]
    else:
        v_rep_ref = vc_map["rep_var_ref"]
        v_rep_rec = vc_map["rep_var_rec"]

    ip_var_ref = v_run_ref + v_rep_ref
    ip_var_rec = v_run_rec + v_rep_rec

    # Per-site IP Satterthwaite df on the analysis scale (`_y`):
    # 1. Exact REML Fisher-information Satterthwaite df for v_IP,s = v_run,s + v_rep,s
    #    using cov_theta = pinv(I_reml) (naturally respects pooled_residual_variance).
    # 2. Cross-checked against independent-MS ANOVA df on `_y` when run_var hits the 0 boundary
    #    so a boundary-dropped run component never overstates precision F-test df.
    active_name_to_pos = {comp_names[idx]: pos for pos, idx in enumerate(active_idx)}
    site_ip_dfs: dict[str, float] = {}
    for s_tag, s_name, ip_var_s in [
        ("ref", site_ref, ip_var_ref),
        ("rec", site_rec, ip_var_rec),
    ]:
        sub_s = df.loc[df["site"] == s_name]
        rep_key = "rep_var_pooled" if pooled_residual_variance else f"rep_var_{s_tag}"
        run_key = f"run_var_{s_tag}"

        df_reml_ip: float | None = None
        if cov_theta is not None and ip_var_s > 0:
            e_ip = np.zeros(k_act, dtype=float)
            if rep_key in active_name_to_pos:
                e_ip[active_name_to_pos[rep_key]] = 1.0
            if run_key in active_name_to_pos:
                e_ip[active_name_to_pos[run_key]] = 1.0
            var_ip_est = float(e_ip @ cov_theta @ e_ip)
            if var_ip_est > 1e-18:
                df_reml_ip = float(np.clip((2.0 * (ip_var_s ** 2)) / var_ip_est, 1.0, max_possible_df))

        # Independent-MS ANOVA df strictly on analysis-scale `_y` (NOT raw observed_value)
        try:
            est_s = estimate_uncertainty_from_dataframe(
                df=sub_s,
                val_col="_y",
                scale="absolute",
                site_col="site",
                item_col="item_id" if sub_s["item_id"].nunique() >= 2 else None,
                run_col="run_id" if sub_s["run_id"].nunique() >= 2 else None,
                default_site_name=s_name,
            )
            df_anova_ip = float(max(est_s.sites[s_name].intermediate_precision_df, 1.0))
        except Exception:
            df_anova_ip = float(max(len(sub_s) - 1, 1))

        run_was_in_model = run_key in comp_names
        run_is_active = run_key in active_name_to_pos
        if df_reml_ip is not None:
            if run_was_in_model and not run_is_active and not pooled_residual_variance:
                # Run component hit 0 boundary: guard against inflated residual-only df
                site_ip_dfs[s_name] = float(min(df_reml_ip, df_anova_ip))
            else:
                site_ip_dfs[s_name] = df_reml_ip
        else:
            site_ip_dfs[s_name] = df_anova_ip

    # Extract orthogonal ANOVA MS terms on `_y` per site for Burdick-Graybill MLS precision check.
    # Always uses unconstrained per-site MS terms (even when mean TOST uses pooled residuals)
    # so numerator and denominator remain statistically independent.
    site_mls_terms: dict[str, list[tuple[float, float]]] = {}
    for s_name, ip_var_s in [(site_ref, ip_var_ref), (site_rec, ip_var_rec)]:
        sub_s = df.loc[df["site"] == s_name]
        df_s_ip = site_ip_dfs[s_name]
        if pooled_residual_variance and int(sub_s["run_id"].nunique()) < 2:
            try:
                est_unpooled = estimate_uncertainty_from_dataframe(
                    df=sub_s,
                    val_col="_y",
                    scale="absolute",
                    site_col="site",
                    item_col="item_id" if sub_s["item_id"].nunique() >= 2 else None,
                    run_col=None,
                    default_site_name=s_name,
                )
                su_u = est_unpooled.sites[s_name]
                site_mls_terms[s_name] = [
                    (max(su_u.rep_sd.sd ** 2, 1e-30), max(su_u.rep_sd.df, 1.0))
                ]
            except Exception:
                site_mls_terms[s_name] = [(max(ip_var_s, 1e-30), max(df_s_ip, 1.0))]
        else:
            site_mls_terms[s_name] = _extract_site_mls_ms_terms(
                sub_s=sub_s,
                ip_var_reml=ip_var_s,
                df_reml_ip=df_s_ip,
                site_name=s_name,
                notes_out=model_notes,
            )

    return {
        "estimate": est,
        "se": se if mean_identifiable else float("nan"),
        "df": df_satt if mean_identifiable else float("nan"),
        "beta": beta_hat,
        "variance_components": {
            "item_sd": math.sqrt(max(v_item, 0.0)),
            "site_by_item_sd": math.sqrt(max(v_si, 0.0)),
            f"run_sd ({site_ref})": math.sqrt(max(v_run_ref, 0.0)),
            f"run_sd ({site_rec})": math.sqrt(max(v_run_rec, 0.0)),
            f"rep_sd ({site_ref})": math.sqrt(max(v_rep_ref, 0.0)),
            f"rep_sd ({site_rec})": math.sqrt(max(v_rep_rec, 0.0)),
        },
        "site_ip_sds": {
            site_ref: math.sqrt(max(ip_var_ref, 0.0)),
            site_rec: math.sqrt(max(ip_var_rec, 0.0)),
        },
        "site_ip_dfs": site_ip_dfs,
        "site_mls_terms": site_mls_terms,
        "mean_identifiable": mean_identifiable,
        "precision_identifiable": precision_identifiable,
        "fitted": fitted,
        "residuals": cond_resid,
        "reml_converged": bool(opt.success),
        "model_notes": model_notes,
    }


def _extract_site_mls_ms_terms(
    sub_s: pd.DataFrame,
    ip_var_reml: float,
    df_reml_ip: float,
    site_name: str = "",
    notes_out: list[str] | None = None,
) -> list[tuple[float, float]]:
    """Extract orthogonal ANOVA (c_k * MS_k, df_k) terms on `_y` for MLS precision ratio tests."""
    n_runs_s = int(sub_s["run_id"].nunique())
    n_items_s = int(sub_s["item_id"].nunique())
    if n_runs_s < 2:
        return [(max(ip_var_reml, 1e-30), max(df_reml_ip, 1.0))]

    cell_sizes = sub_s.groupby(["item_id", "run_id"]).size()
    nk = int(cell_sizes.iloc[0])
    y_s = sub_s["_y"].to_numpy(dtype=float)

    # Balanced crossed design: every (item, run) cell has nk replicates
    if len(cell_sizes) == n_items_s * n_runs_s and bool((cell_sizes == nk).all()):
        df_run = float(n_runs_s - 1)
        df_rep = float(max(n_items_s * n_runs_s * nk - n_items_s - n_runs_s + 1, 0))
        m_run = float(n_items_s * nk)
        site_mean = float(np.mean(y_s))
        item_m_row = sub_s.groupby("item_id")["_y"].transform("mean").to_numpy(dtype=float)
        run_m_row = sub_s.groupby("run_id")["_y"].transform("mean").to_numpy(dtype=float)
        run_means = sub_s.groupby("run_id")["_y"].mean().to_numpy(dtype=float)
        ms_run = float(m_run * np.sum((run_means - site_mean) ** 2) / df_run)
        if df_rep > 0:
            ms_rep = float(np.sum((y_s - item_m_row - run_m_row + site_mean) ** 2) / df_rep)
            c1 = 1.0 / m_run
            c2 = 1.0 - c1
            return [(max(c1 * ms_run, 1e-30), df_run), (max(c2 * ms_rep, 1e-30), df_rep)]
        return [(max(ms_run, 1e-30), df_run)]

    # Balanced nested design with R >= 2 runs per item
    runs_per_item = sub_s.groupby("item_id")["run_id"].nunique()
    nr_nested = int(runs_per_item.iloc[0]) if len(runs_per_item) > 0 else 0
    if (
        bool((cell_sizes == nk).all())
        and len(cell_sizes) == n_runs_s
        and bool((runs_per_item == nr_nested).all())
        and nr_nested >= 2
    ):
        df_run = float(n_items_s * (nr_nested - 1))
        df_rep = float(n_items_s * nr_nested * (nk - 1))
        cell_m_row = sub_s.groupby(["item_id", "run_id"])["_y"].transform("mean").to_numpy(dtype=float)
        item_means_idx = sub_s.groupby("item_id")["_y"].mean()
        cell_means_idx = sub_s.groupby(["item_id", "run_id"])["_y"].mean()
        item_for_cell = cell_means_idx.index.get_level_values(0).map(item_means_idx).to_numpy(dtype=float)
        ms_run = float(nk * np.sum((cell_means_idx.to_numpy(dtype=float) - item_for_cell) ** 2) / df_run)
        if nk >= 2 and df_rep > 0:
            ms_rep = float(np.sum((y_s - cell_m_row) ** 2) / df_rep)
            c1 = 1.0 / float(nk)
            c2 = 1.0 - c1
            return [(max(c1 * ms_run, 1e-30), df_run), (max(c2 * ms_rep, 1e-30), df_rep)]
        return [(max(ms_run, 1e-30), df_run)]

    # Unbalanced crossed (Henderson III) or unbalanced nested ANOVA orthogonal MS decomposition
    unbal_terms = extract_orthogonal_ip_ms_terms(
        sub_df=sub_s, val_col="_y", item_col="item_id", run_col="run_id"
    )
    if unbal_terms is not None:
        return unbal_terms

    # Fallback only for degenerate layouts lacking multi-df run/residual separation
    if notes_out is not None:
        tag = f" ({site_name})" if site_name else ""
        notes_out.append(
            f"Precision MLS{tag}: layout could not be decomposed into orthogonal run/repeatability MS terms; "
            "using single-term Satterthwaite IP approximation."
        )
    return [(max(ip_var_reml, 1e-30), max(df_reml_ip, 1.0))]


def _compute_site_summaries(df: pd.DataFrame, site_names: list[str], scale: str) -> list[dict[str, Any]]:
    rows = []
    for s in site_names:
        sub = df.loc[df["site"] == s]
        raw = sub["observed_value"].to_numpy(dtype=float)
        y = sub["_y"].to_numpy(dtype=float)
        row: dict[str, Any] = {
            "Site": s,
            "N": int(len(raw)),
            "Items": int(sub["item_id"].nunique()),
            "Runs": int(sub["run_id"].nunique()),
            "Mean": float(np.mean(raw)) if len(raw) else float("nan"),
            "SD": float(np.std(raw, ddof=1)) if len(raw) > 1 else 0.0,
            "Min": float(np.min(raw)) if len(raw) else float("nan"),
            "Max": float(np.max(raw)) if len(raw) else float("nan"),
        }
        if scale == "relative_log" and len(y) > 0:
            row["Geom Mean"] = float(math.exp(float(np.mean(y))))
            row["%CV (log)"] = float(log_sd_to_cv(float(np.std(y, ddof=1))) * 100.0) if len(y) > 1 else 0.0
        rows.append(row)
    return rows


class TwoWayTOSTEvaluator(MethodTransferEvaluator):
    """Evaluates a completed two-way method transfer using hierarchical REML TOST + optional precision check."""

    REQUIRED_COLUMNS = ("site", "item_id", "run_id", "replicate", "observed_value")

    def __init__(self, pooled_residual_variance: bool = False) -> None:
        self.pooled_residual_variance = pooled_residual_variance

    def validate_data(self, plan: TransferPlan, data: pd.DataFrame) -> list[str]:
        errors: list[str] = []
        missing = [c for c in self.REQUIRED_COLUMNS if c not in data.columns]
        if missing:
            errors.append(f"Missing required columns: {', '.join(missing)}")
            return errors
        if plan.transfer_type != "two_way":
            errors.append("TwoWayTOSTEvaluator requires a 'two_way' TransferPlan.")
            return errors

        site_names = list(plan.sites.keys())[:2]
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

        site_names = list(plan.sites.keys())[:2]
        site_ref, site_rec = site_names[0], site_names[1]
        df, warnings = _clean_evaluation_df(plan, data, site_names)

        planned_run_sds = {
            site_ref: plan.sites[site_ref].run_sd.sd,
            site_rec: plan.sites[site_rec].run_sd.sd,
        }
        fit = _fit_two_way_reml_lmm(
            df=df,
            site_ref=site_ref,
            site_rec=site_rec,
            pooled_residual_variance=self.pooled_residual_variance,
            planned_run_sds=planned_run_sds,
            planned_si_sd=plan.shared_uncertainty.site_by_item_sd.sd,
        )
        warnings.extend(fit["model_notes"])
        if self.pooled_residual_variance and plan.criteria.include_precision_check:
            warnings.append(
                "Note: Pooled residual variance was used for mean TOST, while precision comparability "
                "was evaluated on unconstrained per-site orthogonal MS terms to preserve test independence."
            )
        if not fit["reml_converged"]:
            warnings.append("REML optimizer did not report full convergence; verify data structure and variance estimates.")

        c = plan.criteria
        est = fit["estimate"]
        se = fit["se"]
        df_satt = fit["df"]

        if not fit.get("mean_identifiable", True):
            ci_lo = float("nan")
            ci_hi = float("nan")
            t_lower = float("nan")
            t_upper = float("nan")
            p_lower = 1.0
            p_upper = 1.0
            p_tost = 1.0
            passed_mean = False
        else:
            # TOST (Schuirmann, 1987):
            #   H01: delta <= L  vs  H11: delta > L   ->  t_L = (est - L)/SE,  p_L = P(T_df > t_L)
            #   H02: delta >= U  vs  H12: delta < U   ->  t_U = (U - est)/SE,  p_U = P(T_df > t_U)
            #   Equivalence holds iff max(p_L, p_U) < alpha  <=>  100(1 - 2*alpha)% CI strictly inside (L, U).
            t_crit = float(stats.t.ppf(1.0 - c.alpha, df_satt))
            ci_lo = est - t_crit * se
            ci_hi = est + t_crit * se

            t_lower = (est - c.lower_margin) / se
            t_upper = (c.upper_margin - est) / se
            p_lower = float(1.0 - stats.t.cdf(t_lower, df_satt))
            p_upper = float(1.0 - stats.t.cdf(t_upper, df_satt))
            p_tost = max(p_lower, p_upper)
            passed_mean = bool((p_tost < c.alpha) and (ci_lo > c.lower_margin) and (ci_hi < c.upper_margin))

        # Optional Precision / SD Ratio MLS Test (Burdick-Graybill / Ting et al., 1990) for H0: sigma_rec / sigma_ref >= R_max
        sd_ratio_est: float | None = None
        sd_ratio_ucb: float | None = None
        p_prec: float | None = None
        passed_prec: bool | None = None
        if c.include_precision_check:
            if not fit.get("precision_identifiable", True):
                warnings.append(
                    "Precision comparability check failed (unidentifiable): per-site intermediate precision SDs "
                    "cannot be separated with the observed run/item structure."
                )
                sd_ratio_est = float("nan")
                sd_ratio_ucb = float("nan")
                p_prec = 1.0
                passed_prec = False
            else:
                mls_terms = fit.get("site_mls_terms")
                if mls_terms and site_ref in mls_terms and site_rec in mls_terms:
                    sd_ratio_est, sd_ratio_ucb, p_prec, passed_prec = compute_mls_precision_test(
                        num_terms=mls_terms[site_rec],
                        den_terms=mls_terms[site_ref],
                        max_sd_ratio=c.max_sd_ratio,
                        alpha=c.precision_alpha,
                    )
                else:
                    sd_ref = fit["site_ip_sds"][site_ref]
                    sd_rec = fit["site_ip_sds"][site_rec]
                    df_ref = fit["site_ip_dfs"][site_ref]
                    df_rec = fit["site_ip_dfs"][site_rec]
                    sd_ratio_est, sd_ratio_ucb, p_prec, passed_prec = compute_mls_precision_test(
                        num_terms=[(sd_rec ** 2, df_rec)],
                        den_terms=[(sd_ref ** 2, df_ref)],
                        max_sd_ratio=c.max_sd_ratio,
                        alpha=c.precision_alpha,
                    )

        comp = ComparisonOutcome(
            comparison=f"{site_rec} vs {site_ref}",
            estimate=est,
            se_or_sd=se,
            df=df_satt,
            lower_bound=ci_lo,
            upper_bound=ci_hi,
            equivalence_lower=c.lower_margin,
            equivalence_upper=c.upper_margin,
            passed_mean=passed_mean,
            p_value_or_rope_prob=p_tost,
            metric_label="TOST max p-value",
            threshold=c.alpha,
            t_lower=t_lower,
            t_upper=t_upper,
            p_lower=p_lower,
            p_upper=p_upper,
            sd_ratio_estimate=sd_ratio_est,
            sd_ratio_upper_bound=sd_ratio_ucb,
            precision_metric=p_prec,
            max_sd_ratio=c.max_sd_ratio if c.include_precision_check else None,
            passed_precision=passed_prec,
        )

        overall_pass = passed_mean and (passed_prec if passed_prec is not None else True)

        return EvaluationResult(
            plan_id=plan.plan_id,
            method="Two-Way Hierarchical TOST",
            scale=c.scale,
            overall_pass=overall_pass,
            passed_mean_all=passed_mean,
            passed_precision_all=passed_prec,
            comparisons=[comp],
            site_summaries=_compute_site_summaries(df, site_names, c.scale),
            variance_components=fit["variance_components"],
            diagnostics={
                "reml_converged": fit["reml_converged"],
                "residual_variance_model": (
                    "Pooled (homoscedastic)" if self.pooled_residual_variance else "Per-site (heteroscedastic)"
                ),
                "n_observations": int(len(df)),
                "confidence_level": f"{100.0 * (1.0 - 2.0 * c.alpha):.0f}%",
                "satterthwaite_df": df_satt,
                "site_ip_sds": fit["site_ip_sds"],
                "site_ip_dfs": fit["site_ip_dfs"],
            },
            residuals=[float(v) for v in fit["residuals"]],
            fitted_values=[float(v) for v in fit["fitted"]],
            warnings=warnings,
        )
