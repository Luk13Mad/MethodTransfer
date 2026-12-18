"""Data ingestion, scale conversions, ANOVA variance component estimation, and df-weighted pooling.

ARCHITECTURAL ROLE (Core Statistical Utilities — no Streamlit/UI imports):
- Single Source of Truth (SSOT) for:
  1. Scale transforms: `cv_to_log_sd`, `log_sd_to_cv`, `pct_margin_to_log_bounds`
     (do NOT reimplement log/CV math in `app.py`, `plotting.py`, or `evaluation/`).
  2. Tabular file ingestion (CSV/TSV/Excel, long & wide formats) and heuristic column detection.
  3. Unbalanced-safe ANOVA method-of-moments variance decomposition with Satterthwaite df.
  4. Data-to-data df-weighted pooling (`pool_variance_components`) across uploaded site datasets.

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
    source_label: str = "data",
) -> VarianceComponent:
    """Pool multiple independent variance estimates using df-weighted sums of squares.

    Excludes uninformative zero-variance placeholders (e.g., missing run column or single-level data)
    whenever at least one substantive estimate is present, and rejects synthetic df splits.
    """
    comp_list = list(components)
    if any(c.df_is_synthetic for c in comp_list):
        raise ValueError(
            "Cannot pool variance components with synthetic df (e.g., derived from a Combined IP split)."
        )
    all_valid = [c for c in comp_list if c.df > 0]
    if not all_valid:
        return VarianceComponent(sd=0.0, df=1.0, source="manual")
    _placeholder_prefixes = (
        "No run column",
        "Single-level data",
    )
    substantive = [
        c for c in all_valid
        if not (c.sd == 0.0 and c.notes.startswith(_placeholder_prefixes))
    ]
    valid = substantive if substantive else all_valid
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


def _satterthwaite_linear_combo_df(
    terms: list[tuple[float, float, float]],
    fallback_df: float = 1.0,
) -> float:
    """Satterthwaite (1946) effective df for a linear combination sum_k c_k * MS_k.

    Args:
        terms: list of (coefficient c_k, mean square MS_k, df_k) for independent MS terms.
    """
    est = sum(c * ms for c, ms, _ in terms)
    denom = sum(((c * ms) ** 2) / df for c, ms, df in terms if df > 0 and ms > 0 and c != 0)
    if est > 0 and denom > 0:
        return float(max((est ** 2) / denom, 1.0))
    return float(max(fallback_df, 1.0))


def _one_way_random_effects_anova(
    values: np.ndarray,
    groups: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """One-way random-effects ANOVA (handles unbalanced groups via Satterthwaite).

    Returns:
        (between_sd, between_df, within_sd, within_df, ip_df)
    """
    n_total = len(values)
    unique_groups, inv = np.unique(groups, return_inverse=True)
    g = len(unique_groups)
    if g < 2 or n_total <= g:
        # Cannot separate between-group from within-group variance
        overall_sd = float(np.std(values, ddof=1)) if n_total > 1 else 0.0
        overall_df = float(max(n_total - 1, 1))
        return 0.0, 1.0, overall_sd, overall_df, overall_df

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

    # Satterthwaite (1946) effective df for MS_between - MS_within
    if var_between > 0 and ms_between > ms_within:
        df_var_between = _satterthwaite_linear_combo_df(
            [(1.0, ms_between, df_between), (-1.0, ms_within, df_within)],
            fallback_df=df_between,
        )
        df_var_between = max(min(df_var_between, df_between), 1.0)
    else:
        df_var_between = max(df_between, 1.0)

    # Exact independent-MS Satterthwaite df for total within-site variance (var_b + var_w):
    #   sigma_total^2 = (1/k0) * MS_between + (1 - 1/k0) * MS_within
    if k0 > 1.0 and ms_between > ms_within:
        c1 = 1.0 / k0
        c2 = 1.0 - c1
        df_total = _satterthwaite_linear_combo_df(
            [(c1, ms_between, df_between), (c2, ms_within, df_within)],
            fallback_df=df_within,
        )
    elif k0 > 0:
        # When var_between truncated at 0, still reflect uncertainty of linear MS combination
        c1 = min(1.0 / k0, 1.0)
        c2 = max(1.0 - c1, 0.0)
        df_total = _satterthwaite_linear_combo_df(
            [(c1, ms_between, df_between), (c2, ms_within, df_within)],
            fallback_df=df_within,
        )
    else:
        df_total = max(df_within, 1.0)

    return (
        float(math.sqrt(var_between)),
        float(df_var_between),
        float(math.sqrt(var_within)),
        float(max(df_within, 1.0)),
        float(max(df_total, 1.0)),
    )


def _two_way_crossed_henderson_ms_stats(
    y: np.ndarray,
    items: np.ndarray,
    runs: np.ndarray,
) -> dict[str, Any]:
    """Compute Henderson Method III orthogonal sums of squares and expected MS coefficients."""
    n = len(y)
    _, item_inv = np.unique(items, return_inverse=True)
    _, run_inv = np.unique(runs, return_inverse=True)
    n_items = int(item_inv.max()) + 1
    n_runs = int(run_inv.max()) + 1

    z_item = np.zeros((n, n_items), dtype=float)
    z_item[np.arange(n), item_inv] = 1.0
    z_run = np.zeros((n, n_runs), dtype=float)
    z_run[np.arange(n), run_inv] = 1.0

    # Orthogonal projections via QR / least squares
    z_both = np.hstack([z_item, z_run])
    coef_both, _, rank_both, _ = np.linalg.lstsq(z_both, y, rcond=None)
    yhat_both = z_both @ coef_both

    # Projection onto items alone and runs alone
    item_counts = np.bincount(item_inv).astype(float)
    item_means = np.bincount(item_inv, weights=y) / item_counts
    yhat_item = item_means[item_inv]

    run_counts = np.bincount(run_inv).astype(float)
    run_means = np.bincount(run_inv, weights=y) / run_counts
    yhat_run = run_means[run_inv]

    # Exact orthogonal sums of squares:
    #   SS_e            = ||y - P_{I+R} y||^2,        df_e    = N - rank([Z_I, Z_R])
    #   SS_{run|item}   = ||P_{I+R} y - P_I y||^2,    df_run  = rank([Z_I, Z_R]) - I
    #   SS_{item|run}   = ||P_{I+R} y - P_R y||^2,    df_item = rank([Z_I, Z_R]) - R
    ss_e = float(np.sum((y - yhat_both) ** 2))
    df_e = float(n - rank_both)
    ss_run_adj = float(np.sum((yhat_both - yhat_item) ** 2))
    df_run = float(rank_both - n_items)
    ss_item_adj = float(np.sum((yhat_both - yhat_run) ** 2))
    df_item = float(rank_both - n_runs)

    # Cell count matrix n_{ij} for exact Henderson III trace coefficients:
    #   E[SS_{run|item}]  = df_run  * sigma_rep^2 + (N - sum_i sum_j n_{ij}^2 / n_{i.}) * sigma_run^2
    #   E[SS_{item|run}]  = df_item * sigma_rep^2 + (N - sum_j sum_i n_{ij}^2 / n_{.j}) * sigma_item^2
    cell_mat = np.zeros((n_items, n_runs), dtype=float)
    np.add.at(cell_mat, (item_inv, run_inv), 1.0)
    k_run = (
        (float(n) - float(np.sum(np.sum(cell_mat ** 2, axis=1) / item_counts))) / df_run
        if df_run > 0
        else 0.0
    )
    k_item = (
        (float(n) - float(np.sum(np.sum(cell_mat ** 2, axis=0) / run_counts))) / df_item
        if df_item > 0
        else 0.0
    )

    ms_e = ss_e / df_e if df_e > 0 else 0.0
    ms_run = ss_run_adj / df_run if df_run > 0 else 0.0
    ms_item = ss_item_adj / df_item if df_item > 0 else 0.0

    mls_terms: list[tuple[float, float]] | None = None
    if df_run > 0 and df_e > 0 and k_run > 0:
        c1 = min(1.0 / k_run, 1.0)
        c2 = max(1.0 - c1, 0.0)
        if c2 > 1e-12:
            mls_terms = [(max(c1 * ms_run, 1e-30), df_run), (max(c2 * ms_e, 1e-30), df_e)]
        else:
            mls_terms = [(max(c1 * ms_run, 1e-30), df_run)]
    elif df_run > 0 and k_run > 0 and df_e <= 0:
        mls_terms = [(max(ms_run / max(k_run, 1.0), 1e-30), df_run)]

    return {
        "ms_e": ms_e,
        "df_e": df_e,
        "ms_run": ms_run,
        "df_run": df_run,
        "k_run": k_run,
        "ms_item": ms_item,
        "df_item": df_item,
        "k_item": k_item,
        "mls_terms": mls_terms,
    }


def _two_way_crossed_henderson_anova(
    y: np.ndarray,
    items: np.ndarray,
    runs: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    """Exact Henderson Method III (fitting constants) ANOVA for crossed item x run layouts.

    Handles both balanced and unbalanced layouts (including K = 1 replicate per cell) without
    confounding run variance into item_sd or using unadjusted residual df.

    Returns:
        (item_sd, item_df, run_sd, run_df, rep_sd, rep_df, ip_df)
    """
    st = _two_way_crossed_henderson_ms_stats(y, items, runs)
    ms_e, df_e = st["ms_e"], st["df_e"]
    ms_run, df_run, k_run = st["ms_run"], st["df_run"], st["k_run"]
    ms_item, df_item, k_item = st["ms_item"], st["df_item"], st["k_item"]

    var_rep = max(ms_e, 0.0)
    var_run = max((ms_run - ms_e) / k_run, 0.0) if (k_run > 0 and df_run > 0) else 0.0
    var_item = max((ms_item - ms_e) / k_item, 0.0) if (k_item > 0 and df_item > 0) else 0.0

    if var_run > 0 and df_run > 0 and df_e > 0:
        df_var_run = min(
            _satterthwaite_linear_combo_df(
                [(1.0, ms_run, df_run), (-1.0, ms_e, df_e)], fallback_df=df_run
            ),
            df_run,
        )
    else:
        df_var_run = max(df_run, 1.0)

    if var_item > 0 and df_item > 0 and df_e > 0:
        df_var_item = min(
            _satterthwaite_linear_combo_df(
                [(1.0, ms_item, df_item), (-1.0, ms_e, df_e)], fallback_df=df_item
            ),
            df_item,
        )
    else:
        df_var_item = max(df_item, 1.0)

    # Exact independent-MS Satterthwaite df for site intermediate precision:
    #   sigma_IP^2 = (1 / k_run) * MS_{run|item} + (1 - 1 / k_run) * MS_e
    if df_run > 0 and df_e > 0 and k_run > 0:
        c1 = min(1.0 / k_run, 1.0)
        c2 = max(1.0 - c1, 0.0)
        df_ip = _satterthwaite_linear_combo_df(
            [(c1, ms_run, df_run), (c2, ms_e, df_e)], fallback_df=max(df_e, df_run)
        )
    elif df_e > 0:
        df_ip = df_e
    else:
        df_ip = max(df_run, 1.0)

    return (
        float(math.sqrt(var_item)),
        float(max(df_var_item, 1.0)),
        float(math.sqrt(var_run)),
        float(max(df_var_run, 1.0)),
        float(math.sqrt(var_rep)),
        float(max(df_e, 1.0)),
        float(max(df_ip, 1.0)),
    )


def _two_way_nested_anova_ms_stats(
    y: np.ndarray,
    items: np.ndarray,
    runs: np.ndarray,
) -> dict[str, Any]:
    """Compute exact unbalanced two-stage nested ANOVA orthogonal MS statistics."""
    n = len(y)
    _, item_inv = np.unique(items, return_inverse=True)
    cell_keys = np.array([f"{it}__{rn}" for it, rn in zip(items, runs)], dtype=object)
    _, cell_inv = np.unique(cell_keys, return_inverse=True)

    n_items = int(item_inv.max()) + 1
    n_cells = int(cell_inv.max()) + 1

    grand_mean = float(np.mean(y))
    item_counts = np.bincount(item_inv).astype(float)
    item_means = np.bincount(item_inv, weights=y) / item_counts

    cell_counts = np.bincount(cell_inv).astype(float)
    cell_means = np.bincount(cell_inv, weights=y) / cell_counts
    # Map each cell back to its parent item
    cell_parent_item = np.zeros(n_cells, dtype=int)
    cell_parent_item[cell_inv] = item_inv

    ss_item = float(np.sum(item_counts * (item_means - grand_mean) ** 2))
    ss_run = float(np.sum(cell_counts * (cell_means - item_means[cell_parent_item]) ** 2))
    ss_rep = float(np.sum((y - cell_means[cell_inv]) ** 2))

    df_item = float(n_items - 1)
    df_run = float(n_cells - n_items)
    df_rep = float(n - n_cells)

    ms_item = ss_item / df_item if df_item > 0 else 0.0
    ms_run = ss_run / df_run if df_run > 0 else 0.0
    ms_rep = ss_rep / df_rep if df_rep > 0 else 0.0

    # Exact unbalanced Expected Mean Square coefficients (Searle et al., 1992):
    #   E[MS_rep]  = sigma_rep^2
    #   E[MS_run]  = sigma_rep^2 + k1 * sigma_run^2
    #   E[MS_item] = sigma_rep^2 + k2 * sigma_run^2 + k3 * sigma_item^2
    sum_nij_sq_by_item = np.bincount(cell_parent_item, weights=cell_counts ** 2, minlength=n_items)
    term_within_item = float(np.sum(sum_nij_sq_by_item / item_counts))
    k1 = (float(n) - term_within_item) / df_run if df_run > 0 else 0.0
    k2 = (term_within_item - float(np.sum(cell_counts ** 2)) / float(n)) / df_item if df_item > 0 else 0.0
    k3 = (float(n) - float(np.sum(item_counts ** 2)) / float(n)) / df_item if df_item > 0 else 0.0

    mls_terms: list[tuple[float, float]] | None = None
    if df_run > 0 and df_rep > 0 and k1 > 0:
        c1 = min(1.0 / k1, 1.0)
        c2 = max(1.0 - c1, 0.0)
        if c2 > 1e-12:
            mls_terms = [(max(c1 * ms_run, 1e-30), df_run), (max(c2 * ms_rep, 1e-30), df_rep)]
        else:
            mls_terms = [(max(c1 * ms_run, 1e-30), df_run)]
    elif df_run > 0 and df_rep <= 0:
        mls_terms = [(max(ms_run, 1e-30), df_run)]

    return {
        "ms_item": ms_item,
        "df_item": df_item,
        "ms_run": ms_run,
        "df_run": df_run,
        "ms_rep": ms_rep,
        "df_rep": df_rep,
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "mls_terms": mls_terms,
    }


def _two_way_nested_anova(
    y: np.ndarray,
    items: np.ndarray,
    runs: np.ndarray,
) -> tuple[float, float, float, float, float, float, float, bool, dict[str, Any]]:
    """Exact unbalanced two-stage nested ANOVA for runs nested within items (Searle et al., 1992).

    Model: y_{ijk} = mu + u_i + v_{ij} + eps_{ijk}, with C = sum_i R_i distinct (item, run) cells.

    Returns:
        (item_sd, item_df, run_sd, run_df, rep_sd, rep_df, ip_df, run_rep_confounded, ms_stats)
    """
    st = _two_way_nested_anova_ms_stats(y, items, runs)
    ms_item, df_item = st["ms_item"], st["df_item"]
    ms_run, df_run = st["ms_run"], st["df_run"]
    ms_rep, df_rep = st["ms_rep"], st["df_rep"]
    k1, k2, k3 = st["k1"], st["k2"], st["k3"]

    if df_rep <= 0:
        # K = 1 per nested run: run and repeatability are confounded into total IP variance = MS_run
        var_ip = max(ms_run, 0.0)
        var_item = max((ms_item - ms_run) / k3, 0.0) if (k3 > 0 and df_item > 0) else 0.0
        df_var_item = (
            min(
                _satterthwaite_linear_combo_df(
                    [(1.0, ms_item, df_item), (-1.0, ms_run, df_run)], fallback_df=df_item
                ),
                df_item,
            )
            if (var_item > 0 and df_item > 0 and df_run > 0)
            else max(df_item, 1.0)
        )
        return (
            float(math.sqrt(var_item)),
            float(max(df_var_item, 1.0)),
            0.0,
            max(df_run, 1.0),
            float(math.sqrt(var_ip)),
            float(max(df_run, 1.0)),
            float(max(df_run, 1.0)),
            True,
            st,
        )

    var_rep = max(ms_rep, 0.0)
    var_run = max((ms_run - ms_rep) / k1, 0.0) if (k1 > 0 and df_run > 0) else 0.0

    # Unbiased item variance estimator:
    #   L_item = MS_item - (k2/k1)*MS_run - (1 - k2/k1)*MS_rep   =>   E[L_item] = k3 * sigma_item^2
    a_ratio = (k2 / k1) if k1 > 0 else 0.0
    l_item = ms_item - a_ratio * ms_run - (1.0 - a_ratio) * ms_rep
    var_item = max(l_item / k3, 0.0) if (k3 > 0 and df_item > 0) else 0.0

    if var_run > 0 and df_run > 0:
        df_var_run = min(
            _satterthwaite_linear_combo_df(
                [(1.0, ms_run, df_run), (-1.0, ms_rep, df_rep)], fallback_df=df_run
            ),
            df_run,
        )
    else:
        df_var_run = max(df_run, 1.0)

    if var_item > 0 and df_item > 0:
        df_var_item = min(
            _satterthwaite_linear_combo_df(
                [(1.0, ms_item, df_item), (-a_ratio, ms_run, df_run), (-(1.0 - a_ratio), ms_rep, df_rep)],
                fallback_df=df_item,
            ),
            df_item,
        )
    else:
        df_var_item = max(df_item, 1.0)

    # Exact independent-MS Satterthwaite df for intermediate precision:
    #   sigma_IP^2 = (1/k1) * MS_run + (1 - 1/k1) * MS_rep
    if df_run > 0 and k1 > 0:
        c1 = min(1.0 / k1, 1.0)
        c2 = max(1.0 - c1, 0.0)
        df_ip = _satterthwaite_linear_combo_df(
            [(c1, ms_run, df_run), (c2, ms_rep, df_rep)], fallback_df=df_rep
        )
    else:
        df_ip = max(df_rep, 1.0)

    return (
        float(math.sqrt(var_item)),
        float(max(df_var_item, 1.0)),
        float(math.sqrt(var_run)),
        float(max(df_var_run, 1.0)),
        float(math.sqrt(var_rep)),
        float(max(df_rep, 1.0)),
        float(max(df_ip, 1.0)),
        False,
        st,
    )


def extract_orthogonal_ip_ms_terms(
    sub_df: pd.DataFrame,
    val_col: str = "_y",
    item_col: str = "item_id",
    run_col: str = "run_id",
) -> list[tuple[float, float]] | None:
    """Extract orthogonal (c_k * MS_k, df_k) terms for intermediate precision on unbalanced site data."""
    y = pd.to_numeric(sub_df[val_col], errors="coerce").dropna().to_numpy(dtype=float)
    valid_mask = pd.to_numeric(sub_df[val_col], errors="coerce").notna()
    clean_df = sub_df.loc[valid_mask]
    if len(y) < 2 or run_col not in clean_df.columns or clean_df[run_col].nunique(dropna=True) < 2:
        return None
    runs = clean_df[run_col].astype(str).to_numpy()
    has_item = item_col in clean_df.columns and clean_df[item_col].nunique(dropna=True) >= 2
    if has_item:
        items = clean_df[item_col].astype(str).to_numpy()
        is_crossed = bool((clean_df.groupby(run_col)[item_col].nunique() > 1).any())
        if is_crossed:
            return _two_way_crossed_henderson_ms_stats(y, items, runs)["mls_terms"]
        return _two_way_nested_anova_ms_stats(y, items, runs)["mls_terms"]

    # 1-way random-effects ANOVA on runs
    _, inv = np.unique(runs, return_inverse=True)
    g = int(inv.max()) + 1
    n_total = len(y)
    if g < 2 or n_total <= g:
        return None
    counts = np.bincount(inv).astype(float)
    group_means = np.bincount(inv, weights=y) / counts
    grand_mean = float(np.mean(y))
    df_b = float(g - 1)
    df_w = float(n_total - g)
    ms_b = float(np.sum(counts * (group_means - grand_mean) ** 2)) / df_b
    ms_w = float(np.sum((y - group_means[inv]) ** 2)) / df_w
    k0 = (n_total - float(np.sum(counts ** 2)) / n_total) / df_b
    if k0 <= 0:
        return None
    c1 = min(1.0 / k0, 1.0)
    c2 = max(1.0 - c1, 0.0)
    if c2 > 1e-12:
        return [(max(c1 * ms_b, 1e-30), df_b), (max(c2 * ms_w, 1e-30), df_w)]
    return [(max(c1 * ms_b, 1e-30), df_b)]


def _estimate_single_site_components(
    sub_df: pd.DataFrame,
    val_col: str,
    item_col: str | None,
    run_col: str | None,
    scale: ScaleType,
) -> tuple[
    float,
    VarianceComponent,
    VarianceComponent,
    VarianceComponent | None,
    float,
    bool,
    bool,
    dict[str, float] | None,
    list[str],
]:
    """Estimate mean, run_sd, rep_sd, optional within-site item_sd, IP df, crossed flag, confounded flag, nested MS, and notes."""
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
    is_crossed_site = True
    confounded_flag = False
    nested_ms_stats: dict[str, float] | None = None

    if has_item and has_run:
        items = clean_df[item_col].astype(str).to_numpy()
        runs = clean_df[run_col].astype(str).to_numpy()
        # If any run label appears across multiple items, treat as crossed; else nested within item.
        run_item_counts = clean_df.groupby(run_col)[item_col].nunique()
        is_crossed_site = bool((run_item_counts > 1).any())

        n_items_u = int(clean_df[item_col].nunique())
        n_runs_u = int(clean_df[run_col].nunique())

        if is_crossed_site:
            (
                item_sd_est,
                item_df_est,
                run_sd_est,
                run_df_est,
                rep_sd_est,
                rep_df_est,
                ip_df_est,
            ) = _two_way_crossed_henderson_anova(y, items, runs)
            notes.append(
                f"Detected crossed item×run structure ({n_items_u} items, {n_runs_u} runs); "
                "estimated via exact Henderson Method III ANOVA."
            )
        else:
            (
                item_sd_est,
                item_df_est,
                run_sd_est,
                run_df_est,
                rep_sd_est,
                rep_df_est,
                ip_df_est,
                confounded,
                nested_ms_stats,
            ) = _two_way_nested_anova(y, items, runs)
            confounded_flag = bool(confounded)
            n_cells = int(clean_df.groupby([item_col, run_col]).ngroups)
            notes.append(
                f"Detected nested run-within-item structure ({n_items_u} items, {n_cells} item-runs); "
                "estimated via exact two-stage nested ANOVA."
            )
            if confounded:
                notes.append(
                    "Only 1 replicate per nested item-run; between-run and repeatability variance "
                    "are confounded into total Intermediate Precision SD."
                )

        if run_sd_est == 0.0 and not (not is_crossed_site and len(y) == clean_df.groupby([item_col, run_col]).ngroups):
            notes.append(
                f"Note: Empirical Between-Run variance truncated at 0 (df={run_df_est:.1f})."
            )

        item_vc = VarianceComponent(
            sd=item_sd_est,
            df=item_df_est,
            source="data",
            notes=f"Across-item SD from {n_items_u} items",
        )
        run_vc = VarianceComponent(
            sd=run_sd_est,
            df=run_df_est,
            source="data",
            notes="Estimated between-run SD from data",
        )
        rep_vc = VarianceComponent(
            sd=rep_sd_est,
            df=rep_df_est,
            source="data",
            notes="Estimated within-run repeatability SD from data",
        )
    elif has_run:
        runs = clean_df[run_col].astype(str).to_numpy()
        run_sd_est, run_df_est, rep_sd_est, rep_df_est, ip_df_est = _one_way_random_effects_anova(y, runs)
        if run_sd_est == 0.0:
            notes.append(
                f"Note: Empirical Between-Run variance truncated at 0 (df={run_df_est:.1f})."
            )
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
        item_sd_est, item_df_est, within_sd_est, within_df_est, _ = _one_way_random_effects_anova(y, items)
        ip_df_est = within_df_est
        item_vc = VarianceComponent(
            sd=item_sd_est,
            df=item_df_est,
            source="data",
            notes=f"Across-item SD from {clean_df[item_col].nunique()} items",
        )
        run_vc = VarianceComponent(
            sd=0.0,
            df=1.0,
            source="manual",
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
        ip_df_est = overall_df
        run_vc = VarianceComponent(
            sd=0.0,
            df=1.0,
            source="manual",
            notes="Single-level data; total SD placed in repeatability",
        )
        rep_vc = VarianceComponent(
            sd=overall_sd,
            df=overall_df,
            source="data",
            notes=f"Overall SD from {len(y)} observations",
        )
        notes.append("Single-level data (no item or run grouping); estimated total SD.")

    return (
        native_mean,
        run_vc,
        rep_vc,
        item_vc,
        float(max(ip_df_est, 1.0)),
        is_crossed_site,
        confounded_flag,
        nested_ms_stats,
        notes,
    )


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
    site_is_crossed: dict[str, bool] = {}
    site_nested_ms: dict[str, dict[str, float] | None] = {}
    item_components: list[VarianceComponent] = []
    all_notes: list[str] = []

    detected_sites = list(dict.fromkeys(work["_site"].tolist()))
    for site_name in detected_sites:
        sub = work.loc[work["_site"] == site_name]
        (
            mean_val,
            run_vc,
            rep_vc,
            item_vc,
            ip_df_val,
            is_crossed_s,
            confounded_s,
            nested_ms_s,
            notes,
        ) = _estimate_single_site_components(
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
            ip_df_override=ip_df_val,
            run_rep_confounded=confounded_s,
        )
        site_is_crossed[site_name] = is_crossed_s
        site_nested_ms[site_name] = nested_ms_s
        if item_vc is not None:
            item_components.append(item_vc)
        for n in notes:
            all_notes.append(f"[{site_name}] {n}")

    # Estimate across-item SD and (when multiple sites share items) site-by-item interaction SD
    site_by_item_vc = VarianceComponent(sd=0.0, df=30.0, source="manual", notes="Default 0")
    multi_site_item_vc: VarianceComponent | None = None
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
                # Cell means, observation counts, and distinct run counts per (site, item)
                if run_col and run_col in shared_df.columns:
                    cell_stats = (
                        shared_df.groupby(["_site", item_col])
                        .agg(
                            mean=("_y", "mean"),
                            count=("_y", "count"),
                            n_runs=(run_col, "nunique"),
                        )
                        .reset_index()
                    )
                else:
                    cell_stats = (
                        shared_df.groupby(["_site", item_col])
                        .agg(mean=("_y", "mean"), count=("_y", "count"))
                        .reset_index()
                    )
                    cell_stats["n_runs"] = 1

                piv = cell_stats.pivot(index=item_col, columns="_site", values="mean")
                piv_complete = piv.dropna()
                if piv_complete.shape[0] >= 2 and piv_complete.shape[1] >= 2:
                    comp_items = piv_complete.index
                    comp_sites = list(piv_complete.columns)
                    mat = piv_complete.to_numpy(dtype=float)  # (I_sh, S_sh)
                    n_i_sh, n_s_sh = mat.shape
                    row_means = mat.mean(axis=1, keepdims=True)
                    col_means = mat.mean(axis=0, keepdims=True)
                    grand = float(mat.mean())
                    resid_mat = mat - row_means - col_means + grand
                    df_int = float((n_i_sh - 1) * (n_s_sh - 1))
                    ms_int = float(np.sum(resid_mat ** 2)) / df_int

                    # Exact within-cell error contribution using per-cell harmonic weights:
                    # - Crossed runs at site s: run mean v_{s.} cancels across items in col_means,
                    #   so only sigma_rep,s^2 / n_{si} remains in resid_mat.
                    # - Nested runs at site s: each cell averages R_{si} independent runs and n_{si} reps,
                    #   so sigma_run,s^2 / R_{si} + sigma_rep,s^2 / n_{si} remains in resid_mat.
                    cnt_piv = cell_stats.pivot(index=item_col, columns="_site", values="count").loc[comp_items, comp_sites]
                    run_piv = cell_stats.pivot(index=item_col, columns="_site", values="n_runs").loc[comp_items, comp_sites]
                    cell_err_terms: list[tuple[float, float, float]] = []
                    v_cell_err = 0.0
                    for s_name in comp_sites:
                        su = site_results[s_name]
                        inv_n_avg = float(np.mean(1.0 / np.maximum(cnt_piv[s_name].to_numpy(dtype=float), 1.0)))
                        rep_contrib = (su.rep_sd.sd ** 2) * inv_n_avg / float(n_s_sh)
                        if (not site_is_crossed.get(s_name, True)) and su.run_sd.sd > 0:
                            inv_r_avg = float(np.mean(1.0 / np.maximum(run_piv[s_name].to_numpy(dtype=float), 1.0)))
                            run_contrib = (su.run_sd.sd ** 2) * inv_r_avg / float(n_s_sh)
                            v_cell_err += rep_contrib + run_contrib
                            nms = site_nested_ms.get(s_name)
                            if (
                                nms is not None
                                and nms["df_run"] > 0
                                and nms["df_rep"] > 0
                                and nms["k1"] > 0
                            ):
                                c_r = inv_r_avg / (nms["k1"] * float(n_s_sh))
                                c_e = (inv_n_avg - inv_r_avg / nms["k1"]) / float(n_s_sh)
                                if c_r > 1e-12 and nms["ms_run"] > 0:
                                    cell_err_terms.append((-c_r, nms["ms_run"], nms["df_run"]))
                                if abs(c_e) > 1e-12 and nms["ms_rep"] > 0:
                                    cell_err_terms.append((-c_e, nms["ms_rep"], nms["df_rep"]))
                            else:
                                if rep_contrib > 0:
                                    cell_err_terms.append((-1.0, rep_contrib, su.rep_sd.df))
                                if run_contrib > 0:
                                    cell_err_terms.append((-1.0, run_contrib, su.run_sd.df))
                        else:
                            v_cell_err += rep_contrib
                            if rep_contrib > 0:
                                cell_err_terms.append((-1.0, rep_contrib, su.rep_sd.df))

                    var_si = max(ms_int - v_cell_err, 0.0)
                    if var_si > 0:
                        df_si_est = min(
                            _satterthwaite_linear_combo_df(
                                [(1.0, ms_int, df_int)] + cell_err_terms,
                                fallback_df=df_int,
                            ),
                            df_int,
                        )
                    else:
                        df_si_est = df_int

                    site_by_item_vc = VarianceComponent(
                        sd=float(math.sqrt(var_si)),
                        df=float(max(df_si_est, 1.0)),
                        source="data",
                        notes=f"Estimated from {n_i_sh} shared items across {n_s_sh} sites",
                    )
                    all_notes.append(
                        f"Estimated site×item interaction SD from {n_i_sh} shared items (df={df_si_est:.1f})."
                    )

                    # Exact multi-site across-item variance without double-counting sigma_si^2:
                    #   E[MS_item_multi] = S * sigma_item^2 + sigma_si^2 + v_cell_err = S * sigma_item^2 + E[MS_int]
                    df_item_sh = float(n_i_sh - 1)
                    ms_item_multi = float(n_s_sh) * float(np.sum((row_means[:, 0] - grand) ** 2)) / df_item_sh
                    var_item_multi = max((ms_item_multi - ms_int) / float(n_s_sh), 0.0)
                    if var_item_multi > 0:
                        df_item_multi = min(
                            _satterthwaite_linear_combo_df(
                                [(1.0, ms_item_multi, df_item_sh), (-1.0, ms_int, df_int)],
                                fallback_df=df_item_sh,
                            ),
                            df_item_sh,
                        )
                    else:
                        df_item_multi = df_item_sh
                    multi_site_item_vc = VarianceComponent(
                        sd=float(math.sqrt(var_item_multi)),
                        df=float(max(df_item_multi, 1.0)),
                        source="data",
                        notes=f"Across-item SD from {n_i_sh} shared items across {n_s_sh} sites (net of site×item)",
                    )

        if multi_site_item_vc is not None:
            pooled_item_vc = multi_site_item_vc
        elif item_components:
            pooled_item_vc = pool_variance_components(item_components, source_label="data")
            # Cap df at (unique lots - 1) to reflect unique-lot sample size.
            n_unique_items = float(work[item_col].nunique(dropna=True))
            pooled_item_vc.df = min(pooled_item_vc.df, max(n_unique_items - 1.0, 1.0))
        else:
            item_sd_all, item_df_all, _, _, _ = _one_way_random_effects_anova(y_centered, items_all)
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
