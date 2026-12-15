"""Data ingestion, scale conversions, ANOVA variance component estimation, and df-weighted pooling.

ARCHITECTURAL ROLE (Core Statistical Utilities — no Streamlit/UI imports):
- Single Source of Truth (SSOT) for:
  1. Scale transforms: `cv_to_log_sd`, `log_sd_to_cv`, `pct_margin_to_log_bounds`
     (do NOT reimplement log/CV math in `app.py`, `plotting.py`, or `evaluation/`).
  2. Tabular file ingestion (CSV/TSV/Excel, long & wide formats) and heuristic column detection.
  3. Unbalanced-safe ANOVA method-of-moments variance decomposition with Satterthwaite df.
  4. df-weighted pooling (`pool_variance_components`) for mixing uploaded data with manual inputs.

DEPENDENCY RULE:
- Depends only on `src.models`, `numpy`, `pandas`, and stdlib.
- Consumed by `app.py`, `src/plotting.py`, `src/doe_generator.py`, and `src/evaluation/`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import math
from typing import Iterable

import numpy as np
import pandas as pd

from src.models import (
    ScaleType,
    SharedUncertainty,
    SiteUncertainty,
    VarianceComponent,
)


def cv_to_log_sd(cv_fraction: float) -> float:
    """Convert coefficient of variation (e.g. 0.05 for 5%) to natural-log SD.

    Math: If ln(Y) ~ N(mu, sigma_ln^2), then E[Y] = exp(mu + sigma_ln^2 / 2) and
    Var(Y) = (exp(sigma_ln^2) - 1) * E[Y]^2, so CV^2 = exp(sigma_ln^2) - 1
    => sigma_ln = sqrt(ln(1 + CV^2)).
    """
    if cv_fraction < 0:
        raise ValueError("CV must be non-negative.")
    return float(math.sqrt(math.log1p(cv_fraction ** 2)))


def log_sd_to_cv(log_sd: float) -> float:
    """Convert natural-log SD back to coefficient of variation: CV = sqrt(exp(sigma_ln^2) - 1)."""
    if log_sd < 0:
        raise ValueError("log_sd must be non-negative.")
    return float(math.sqrt(math.expm1(log_sd ** 2)))


def pct_margin_to_log_bounds(
    lower_pct: float,
    upper_pct: float,
    use_reciprocal_upper: bool = False,
) -> tuple[float, float]:
    """Convert percent equivalence bounds (e.g. -5%, +5%) to log-scale margins.

    Args:
        lower_pct: Lower percent difference (e.g., -5.0 means ratio 0.95).
        upper_pct: Upper percent difference (e.g., +5.0 means ratio 1.05).
        use_reciprocal_upper: If True, sets upper ratio = 1 / lower_ratio
            (e.g., 0.95 to 1/0.95 = 1.0526, standard symmetric log-scale bounds).
    """
    lower_ratio = 1.0 + lower_pct / 100.0
    if lower_ratio <= 0:
        raise ValueError(f"Lower percent margin ({lower_pct}%) yields non-positive ratio.")
    if use_reciprocal_upper:
        upper_ratio = 1.0 / lower_ratio
    else:
        upper_ratio = 1.0 + upper_pct / 100.0
        if upper_ratio <= lower_ratio:
            raise ValueError("Upper margin must exceed lower margin.")
    return float(math.log(lower_ratio)), float(math.log(upper_ratio))


def pool_variance_components(
    components: Iterable[VarianceComponent],
    source_label: str = "pooled",
) -> VarianceComponent:
    """Pool multiple variance estimates using df-weighted sums of squares."""
    valid = [c for c in components if c.df > 0]
    if not valid:
        return VarianceComponent(sd=0.0, df=1.0, source="manual")
    total_df = sum(c.df for c in valid)
    weighted_ss = sum(c.df * (c.sd ** 2) for c in valid)
    pooled_sd = math.sqrt(max(weighted_ss / total_df, 0.0))
    notes = "; ".join(c.notes for c in valid if c.notes)
    return VarianceComponent(
        sd=float(pooled_sd),
        df=float(total_df),
        source=source_label,  # type: ignore[arg-type]
        notes=notes,
    )


def load_tabular_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load CSV or Excel bytes into a pandas DataFrame."""
    lower = filename.lower()
    buf = io.BytesIO(file_bytes)
    if lower.endswith((".xlsx", ".xls")):
        return pd.read_excel(buf)
    if lower.endswith(".tsv"):
        return pd.read_csv(buf, sep="\t")
    # Default CSV with delimiter sniffing fallback
    try:
        df = pd.read_csv(buf)
        if df.shape[1] == 1:
            buf.seek(0)
            df_semi = pd.read_csv(buf, sep=";")
            if df_semi.shape[1] > 1:
                return df_semi
        return df
    except Exception:
        buf.seek(0)
        return pd.read_csv(buf, sep=None, engine="python")


def melt_wide_to_long(
    df: pd.DataFrame,
    site_columns: list[str],
    item_col: str | None = None,
    run_col: str | None = None,
) -> pd.DataFrame:
    """Convert wide-format measurement table (one column per site) to long format."""
    id_vars = [c for c in (item_col, run_col) if c and c in df.columns]
    melted = df.melt(
        id_vars=id_vars,
        value_vars=site_columns,
        var_name="site",
        value_name="value",
    )
    melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
    melted = melted.dropna(subset=["value"]).reset_index(drop=True)
    return melted


def auto_detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Heuristically detect likely column names for site, item, run, and value."""
    cols = list(df.columns)
    lower_map = {str(c).strip().lower(): c for c in cols}

    def match_any(candidates: list[str]) -> str | None:
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for cand in candidates:
            for lc, orig in lower_map.items():
                if cand in lc:
                    return orig
        return None

    site_col = match_any(["site", "lab", "location", "facility"])
    item_col = match_any(["item", "lot", "batch", "sample", "material", "specimen"])
    run_col = match_any(["run", "day", "analyst", "assay", "session", "sequence"])
    val_col = match_any(["value", "result", "measurement", "response", "assay_value", "potency", "conc", "y"])

    if val_col is None:
        numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
        if numeric_cols:
            val_col = numeric_cols[-1]

    return {
        "site": site_col,
        "item": item_col,
        "run": run_col,
        "value": val_col,
    }


def _one_way_random_effects_anova(
    values: np.ndarray,
    groups: np.ndarray,
) -> tuple[float, float, float, float]:
    """One-way random-effects ANOVA (handles unbalanced groups via Satterthwaite).

    Returns:
        (between_sd, between_df, within_sd, within_df)
    """
    n_total = len(values)
    unique_groups, inv = np.unique(groups, return_inverse=True)
    g = len(unique_groups)
    if g < 2 or n_total <= g:
        # Cannot separate between-group from within-group variance
        overall_sd = float(np.std(values, ddof=1)) if n_total > 1 else 0.0
        overall_df = float(max(n_total - 1, 1))
        return 0.0, 1.0, overall_sd, overall_df

    grand_mean = float(np.mean(values))
    counts = np.bincount(inv).astype(float)
    group_sums = np.bincount(inv, weights=values)
    group_means = group_sums / counts

    ss_between = float(np.sum(counts * (group_means - grand_mean) ** 2))
    ss_within = float(np.sum((values - group_means[inv]) ** 2))

    df_between = float(g - 1)
    df_within = float(n_total - g)
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within if df_within > 0 else 0.0

    # Unbalanced one-way random-effects ANOVA Expected Mean Squares (Searle et al., 1992):
    #   E[MS_within]  = sigma_w^2
    #   E[MS_between] = sigma_w^2 + k0 * sigma_b^2,   k0 = (N - sum(n_j^2)/N) / (g - 1)
    # Solving for sigma_b^2 and truncating at 0 yields the Method-of-Moments estimator.
    k0 = (n_total - float(np.sum(counts ** 2)) / n_total) / df_between
    var_between = max((ms_between - ms_within) / k0, 0.0) if k0 > 0 else 0.0
    var_within = max(ms_within, 0.0)

    # Satterthwaite (1946) effective df for a linear combination of two independent MS terms
    # (here MS_between - MS_within):
    #   nu_hat = (MS_b - MS_w)^2 / (MS_b^2 / df_b + MS_w^2 / df_w)
    if var_between > 0 and ms_between > ms_within:
        denom = (ms_between ** 2) / df_between
        if df_within > 0 and ms_within > 0:
            denom += (ms_within ** 2) / df_within
        df_var_between = ((ms_between - ms_within) ** 2) / denom if denom > 0 else df_between
        df_var_between = max(min(df_var_between, df_between * 2.0), 1.0)
    else:
        df_var_between = max(df_between, 1.0)

    return (
        float(math.sqrt(var_between)),
        float(df_var_between),
        float(math.sqrt(var_within)),
        float(max(df_within, 1.0)),
    )


def _estimate_single_site_components(
    sub_df: pd.DataFrame,
    val_col: str,
    item_col: str | None,
    run_col: str | None,
    scale: ScaleType,
) -> tuple[float, VarianceComponent, VarianceComponent, VarianceComponent | None, list[str]]:
    """Estimate mean, run_sd, rep_sd, and optional within-site item_sd from a site subset."""
    notes: list[str] = []
    raw_vals = pd.to_numeric(sub_df[val_col], errors="coerce").dropna().to_numpy(dtype=float)
    valid_mask = pd.to_numeric(sub_df[val_col], errors="coerce").notna()
    clean_df = sub_df.loc[valid_mask].copy()

    if len(raw_vals) == 0:
        raise ValueError("No valid numeric observations found.")

    native_mean = float(np.mean(raw_vals))
    if scale == "relative_log":
        if np.any(raw_vals <= 0):
            raise ValueError(
                "Relative/log scale requires strictly positive measurements (found <= 0)."
            )
        y = np.log(raw_vals)
    else:
        y = raw_vals

    has_item = bool(item_col and item_col in clean_df.columns and clean_df[item_col].nunique(dropna=True) >= 2)
    has_run = bool(run_col and run_col in clean_df.columns and clean_df[run_col].nunique(dropna=True) >= 2)

    item_vc: VarianceComponent | None = None

    if has_item and has_run:
        items = clean_df[item_col].astype(str).to_numpy()
        runs = clean_df[run_col].astype(str).to_numpy()
        # Check if runs are crossed with items or nested within items:
        # If the same run label appears across multiple items, treat as crossed; else nested.
        run_item_counts = clean_df.groupby(run_col)[item_col].nunique()
        is_crossed = bool((run_item_counts > 1).any())

        # Within (item, run) cell residuals give pure repeatability
        cell_keys = (clean_df[item_col].astype(str) + "__" + clean_df[run_col].astype(str)).to_numpy()
        unique_cells, cell_inv = np.unique(cell_keys, return_inverse=True)
        n_cells = len(unique_cells)
        cell_counts = np.bincount(cell_inv).astype(float)
        cell_means = np.bincount(cell_inv, weights=y) / cell_counts

        if len(y) > n_cells:
            ss_rep = float(np.sum((y - cell_means[cell_inv]) ** 2))
            df_rep = float(len(y) - n_cells)
            ms_rep = ss_rep / df_rep
        else:
            ms_rep = 0.0
            df_rep = 1.0

        # Estimate item SD via one-way ANOVA on item means / observations
        item_sd_est, item_df_est, within_item_sd, within_item_df = _one_way_random_effects_anova(y, items)
        item_vc = VarianceComponent(
            sd=item_sd_est,
            df=item_df_est,
            source="data",
            notes=f"Across-item SD from {clean_df[item_col].nunique()} items",
        )

        if is_crossed:
            # Remove item fixed effects first, then decompose between-run vs residual
            item_means_map = clean_df.assign(_y=y).groupby(item_col)["_y"].transform("mean").to_numpy()
            y_item_centered = y - item_means_map
            run_sd_est, run_df_est, resid_sd_est, resid_df_est = _one_way_random_effects_anova(
                y_item_centered, runs
            )
            # Adjust residual df for item degrees of freedom removed
            n_items_u = clean_df[item_col].nunique()
            n_runs_u = clean_df[run_col].nunique()
            if len(y) > n_cells and ms_rep > 0:
                rep_sd_est = math.sqrt(ms_rep)
                rep_df_est = df_rep
            else:
                adj_df = max(float(len(y) - n_items_u - n_runs_u + 1), 1.0)
                ss_resid = (resid_sd_est ** 2) * resid_df_est
                rep_sd_est = math.sqrt(max(ss_resid / adj_df, 0.0))
                rep_df_est = adj_df
            notes.append(
                f"Detected crossed item×run structure ({n_items_u} items, {n_runs_u} runs)."
            )
        else:
            # Runs nested within items: center within item, then ANOVA on (item, run) cells
            item_means_map = clean_df.assign(_y=y).groupby(item_col)["_y"].transform("mean").to_numpy()
            y_item_centered = y - item_means_map
            run_sd_est, run_df_est, rep_sd_est, rep_df_est = _one_way_random_effects_anova(
                y_item_centered, cell_keys
            )
            # Nested run df = n_cells - n_items
            nested_df = max(float(n_cells - clean_df[item_col].nunique()), 1.0)
            run_df_est = min(run_df_est, nested_df)
            notes.append(
                f"Detected nested run-within-item structure ({clean_df[item_col].nunique()} items, {n_cells} item-runs)."
            )

        run_vc = VarianceComponent(
            sd=float(run_sd_est),
            df=float(run_df_est),
            source="data",
            notes="Estimated between-run SD from data",
        )
        rep_vc = VarianceComponent(
            sd=float(rep_sd_est),
            df=float(rep_df_est),
            source="data",
            notes="Estimated within-run repeatability SD from data",
        )
    elif has_run:
        runs = clean_df[run_col].astype(str).to_numpy()
        run_sd_est, run_df_est, rep_sd_est, rep_df_est = _one_way_random_effects_anova(y, runs)
        run_vc = VarianceComponent(
            sd=run_sd_est,
            df=run_df_est,
            source="data",
            notes=f"Between-run SD across {clean_df[run_col].nunique()} runs",
        )
        rep_vc = VarianceComponent(
            sd=rep_sd_est,
            df=rep_df_est,
            source="data",
            notes="Within-run repeatability SD",
        )
        notes.append("No item column with >=2 levels; across-item SD not estimated from this file.")
    elif has_item:
        items = clean_df[item_col].astype(str).to_numpy()
        item_sd_est, item_df_est, within_sd_est, within_df_est = _one_way_random_effects_anova(y, items)
        item_vc = VarianceComponent(
            sd=item_sd_est,
            df=item_df_est,
            source="data",
            notes=f"Across-item SD from {clean_df[item_col].nunique()} items",
        )
        run_vc = VarianceComponent(
            sd=0.0,
            df=1.0,
            source="data",
            notes="No run column; within-item variability assigned to repeatability",
        )
        rep_vc = VarianceComponent(
            sd=within_sd_est,
            df=within_df_est,
            source="data",
            notes="Within-item intermediate precision / repeatability SD",
        )
        notes.append("No run column detected; within-item variance captured in repeatability SD.")
    else:
        overall_sd = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
        overall_df = float(max(len(y) - 1, 1))
        run_vc = VarianceComponent(
            sd=0.0,
            df=1.0,
            source="data",
            notes="Single-level data; total SD placed in repeatability",
        )
        rep_vc = VarianceComponent(
            sd=overall_sd,
            df=overall_df,
            source="data",
            notes=f"Overall SD from {len(y)} observations",
        )
        notes.append("Single-level data (no item or run grouping); estimated total SD.")

    return native_mean, run_vc, rep_vc, item_vc, notes


@dataclass
class DataEstimationSummary:
    """Result of analyzing uploaded historical/pilot dataset(s)."""

    sites: dict[str, SiteUncertainty]
    shared: SharedUncertainty
    n_rows_used: int
    detected_sites: list[str]
    notes: list[str] = field(default_factory=list)


def estimate_uncertainty_from_dataframe(
    df: pd.DataFrame,
    val_col: str,
    scale: ScaleType = "absolute",
    site_col: str | None = None,
    item_col: str | None = None,
    run_col: str | None = None,
    default_site_name: str = "Site A",
) -> DataEstimationSummary:
    """Estimate per-site reproducibility/repeatability and across-item SDs with df.

    When multiple sites share common items, also estimates site-by-item interaction SD.
    """
    if val_col not in df.columns:
        raise ValueError(f"Value column '{val_col}' not found in uploaded data.")

    work = df.copy()
    work[val_col] = pd.to_numeric(work[val_col], errors="coerce")
    work = work.dropna(subset=[val_col]).reset_index(drop=True)
    if work.empty:
        raise ValueError("Uploaded dataset contains no valid numeric values.")

    if scale == "relative_log" and (work[val_col] <= 0).any():
        raise ValueError("Log/relative scale requires all measurements to be strictly > 0.")

    if site_col and site_col in work.columns:
        work["_site"] = work[site_col].astype(str).str.strip()
    else:
        work["_site"] = default_site_name

    site_results: dict[str, SiteUncertainty] = {}
    item_components: list[VarianceComponent] = []
    all_notes: list[str] = []

    detected_sites = list(dict.fromkeys(work["_site"].tolist()))
    for site_name in detected_sites:
        sub = work.loc[work["_site"] == site_name]
        mean_val, run_vc, rep_vc, item_vc, notes = _estimate_single_site_components(
            sub_df=sub,
            val_col=val_col,
            item_col=item_col,
            run_col=run_col,
            scale=scale,
        )
        site_results[site_name] = SiteUncertainty(
            site_name=site_name,
            mean=mean_val,
            run_sd=run_vc,
            rep_sd=rep_vc,
            source="data",
            n_observations=len(sub),
        )
        if item_vc is not None:
            item_components.append(item_vc)
        for n in notes:
            all_notes.append(f"[{site_name}] {n}")

    # Pool across-item SD across sites (or compute directly after removing site means)
    site_by_item_vc = VarianceComponent(sd=0.0, df=30.0, source="manual", notes="Default 0")
    if item_col and item_col in work.columns and work[item_col].nunique(dropna=True) >= 2:
        y_all = np.log(work[val_col].to_numpy(dtype=float)) if scale == "relative_log" else work[val_col].to_numpy(dtype=float)
        # Center by site mean first so site bias does not inflate item SD
        site_means = work.assign(_y=y_all).groupby("_site")["_y"].transform("mean").to_numpy()
        y_centered = y_all - site_means
        items_all = work[item_col].astype(str).to_numpy()

        if len(detected_sites) >= 2:
            # Check for shared items across >=2 sites to estimate site-by-item interaction
            item_site_counts = work.groupby(item_col)["_site"].nunique()
            shared_items = item_site_counts[item_site_counts >= 2].index.tolist()
            if len(shared_items) >= 2:
                shared_df = work.loc[work[item_col].isin(shared_items)].copy()
                shared_df["_y"] = (
                    np.log(shared_df[val_col].to_numpy(dtype=float))
                    if scale == "relative_log"
                    else shared_df[val_col].to_numpy(dtype=float)
                )
                # Cell means by (site, item)
                cell_stats = shared_df.groupby(["_site", item_col])["_y"].agg(["mean", "count"]).reset_index()
                piv = cell_stats.pivot(index=item_col, columns="_site", values="mean")
                piv_complete = piv.dropna()
                if piv_complete.shape[0] >= 2 and piv_complete.shape[1] >= 2:
                    mat = piv_complete.to_numpy(dtype=float)
                    row_means = mat.mean(axis=1, keepdims=True)
                    col_means = mat.mean(axis=0, keepdims=True)
                    grand = mat.mean()
                    resid_mat = mat - row_means - col_means + grand
                    df_int = float((mat.shape[0] - 1) * (mat.shape[1] - 1))
                    ms_int = float(np.sum(resid_mat ** 2)) / df_int
                    # Subtract average within-cell variance contribution
                    avg_n = float(cell_stats["count"].mean())
                    avg_ip_var = float(
                        np.mean([s.intermediate_precision_sd ** 2 for s in site_results.values()])
                    )
                    var_si = max(ms_int - avg_ip_var / max(avg_n, 1.0), 0.0)
                    site_by_item_vc = VarianceComponent(
                        sd=float(math.sqrt(var_si)),
                        df=df_int,
                        source="data",
                        notes=f"Estimated from {mat.shape[0]} shared items across {mat.shape[1]} sites",
                    )
                    all_notes.append(
                        f"Estimated site×item interaction SD from {mat.shape[0]} shared items (df={df_int:.0f})."
                    )

        if item_components:
            pooled_item_vc = pool_variance_components(item_components, source_label="data")
            # INVARIANT (avoid df double-counting): When multiple sites measure the SAME lots,
            # summing per-site item dfs would falsely multiply the effective lot count by n_sites.
            # Cap df at (unique lots - 1) to stay statistically honest for Assurance Power.
            n_unique_items = float(work[item_col].nunique(dropna=True))
            pooled_item_vc.df = min(pooled_item_vc.df, max(n_unique_items - 1.0, 1.0))
        else:
            item_sd_all, item_df_all, _, _ = _one_way_random_effects_anova(y_centered, items_all)
            pooled_item_vc = VarianceComponent(
                sd=item_sd_all,
                df=item_df_all,
                source="data",
                notes=f"Across-item SD from {work[item_col].nunique()} items",
            )
    else:
        pooled_item_vc = VarianceComponent(
            sd=0.0,
            df=10.0,
            source="manual",
            notes="No item column in data; set manually if needed",
        )

    return DataEstimationSummary(
        sites=site_results,
        shared=SharedUncertainty(item_sd=pooled_item_vc, site_by_item_sd=site_by_item_vc),
        n_rows_used=len(work),
        detected_sites=detected_sites,
        notes=all_notes,
    )
