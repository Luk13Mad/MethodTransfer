"""Unit tests for data ingestion, variance estimation, and pooling."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.data_ingestion import (
    auto_detect_columns,
    cv_to_log_sd,
    estimate_uncertainty_from_dataframe,
    log_sd_to_cv,
    melt_wide_to_long,
    pct_margin_to_log_bounds,
    pool_variance_components,
)
from src.models import VarianceComponent


def test_cv_log_sd_roundtrip():
    for cv in [0.0, 0.01, 0.05, 0.20]:
        s = cv_to_log_sd(cv)
        assert math.isclose(log_sd_to_cv(s), cv, rel_tol=1e-9, abs_tol=1e-12)


def test_pct_margin_to_log_bounds():
    lo, hi = pct_margin_to_log_bounds(-5.0, 5.0, use_reciprocal_upper=True)
    assert math.isclose(lo, math.log(0.95), rel_tol=1e-9)
    assert math.isclose(hi, -lo, rel_tol=1e-9)

    lo2, hi2 = pct_margin_to_log_bounds(-5.0, 5.0, use_reciprocal_upper=False)
    assert math.isclose(lo2, math.log(0.95), rel_tol=1e-9)
    assert math.isclose(hi2, math.log(1.05), rel_tol=1e-9)


def test_pool_variance_components():
    c1 = VarianceComponent(sd=1.0, df=10.0)
    c2 = VarianceComponent(sd=2.0, df=30.0)
    pooled = pool_variance_components([c1, c2])
    expected_sd = math.sqrt((10.0 * 1.0 + 30.0 * 4.0) / 40.0)
    assert math.isclose(pooled.sd, expected_sd, rel_tol=1e-9)
    assert math.isclose(pooled.df, 40.0)
    assert pooled.source == "data"

    # Missing run-column placeholder (sd=0, df=1) must not dilute a substantive data estimate
    placeholder = VarianceComponent(sd=0.0, df=1.0, source="manual", notes="No run column; within-item variability assigned to repeatability")
    manual = VarianceComponent(sd=1.0, df=4.0, source="manual", notes="Manual between-run estimate")
    pooled_clean = pool_variance_components([placeholder, manual])
    assert math.isclose(pooled_clean.sd, 1.0, rel_tol=1e-9)
    assert math.isclose(pooled_clean.df, 4.0, rel_tol=1e-9)

    # Synthetic df splits (from Combined IP) must be rejected by pool_variance_components
    synth = VarianceComponent(sd=0.5, df=7.5, source="manual", df_is_synthetic=True)
    with pytest.raises(ValueError, match="synthetic df"):
        pool_variance_components([c1, synth])


def test_variance_component_recovery_single_site():
    rng = np.random.default_rng(123)
    true_item_sd = 3.0
    true_run_sd = 1.0
    true_rep_sd = 0.5
    rows = []
    n_items, n_runs, n_reps = 20, 10, 4
    item_eff = rng.normal(0, true_item_sd, size=n_items)
    run_eff = rng.normal(0, true_run_sd, size=n_runs)
    for i in range(n_items):
        for r in range(n_runs):
            for k in range(n_reps):
                val = 100.0 + item_eff[i] + run_eff[r] + rng.normal(0, true_rep_sd)
                rows.append({"site": "Site A", "lot": f"L{i}", "run": f"R{r}", "val": val})
    df = pd.DataFrame(rows)
    summary = estimate_uncertainty_from_dataframe(
        df, val_col="val", scale="absolute", site_col="site", item_col="lot", run_col="run"
    )
    sa = summary.sites["Site A"]
    assert 0.35 < sa.rep_sd.sd < 0.65
    assert 0.5 < sa.run_sd.sd < 1.6
    assert 1.8 < summary.shared.item_sd.sd < 4.5
    assert sa.rep_sd.df > 500


def test_wide_to_long_and_relative_scale_rejects_nonpositive():
    df_wide = pd.DataFrame(
        {
            "lot": ["L1", "L2", "L3"],
            "Site_A": [100.0, 102.0, 98.0],
            "Site_B": [100.5, 101.8, 98.4],
        }
    )
    long_df = melt_wide_to_long(df_wide, site_columns=["Site_A", "Site_B"], item_col="lot")
    assert len(long_df) == 6
    detected = auto_detect_columns(long_df)
    assert detected["site"] == "site"
    assert detected["item"] == "lot"
    assert detected["value"] == "value"

    summary = estimate_uncertainty_from_dataframe(
        long_df, val_col="value", scale="relative_log", site_col="site", item_col="lot"
    )
    assert set(summary.sites.keys()) == {"Site_A", "Site_B"}

    bad_df = pd.DataFrame({"val": [10.0, 0.0, 12.0]})
    with pytest.raises(ValueError, match="strictly > 0"):
        estimate_uncertainty_from_dataframe(bad_df, val_col="val", scale="relative_log")


def test_unbiased_nested_crossed_and_multisite_variance_recovery():
    """Verify Henderson III crossed ANOVA, two-stage nested ANOVA, and multi-site SI/Item estimators."""
    rng = np.random.default_rng(2026)

    # 1. Nested single-site I=6, R=2, K=2, true var = 1.0 each (previously biased to 0.362 / 1.396)
    run_vars, rep_vars, item_vars = [], [], []
    for _ in range(300):
        I, R, K = 6, 2, 2
        y = 100.0 + rng.normal(0, 1.0, (I, 1, 1)) + rng.normal(0, 1.0, (I, R, 1)) + rng.normal(0, 1.0, (I, R, K))
        rows = [
            {"lot": f"L{i}", "run": f"L{i}_R{r}", "val": y[i, r, k]}
            for i in range(I)
            for r in range(R)
            for k in range(K)
        ]
        res = estimate_uncertainty_from_dataframe(pd.DataFrame(rows), val_col="val", item_col="lot", run_col="run")
        sa = res.sites["Site A"]
        run_vars.append(sa.run_sd.sd ** 2)
        rep_vars.append(sa.rep_sd.sd ** 2)
        item_vars.append(res.shared.item_sd.sd ** 2)
    assert 0.80 < float(np.mean(run_vars)) < 1.30
    assert 0.85 < float(np.mean(rep_vars)) < 1.15
    assert 0.75 < float(np.mean(item_vars)) < 1.35

    # 2. Crossed single-site I=5, R=4, K=2 with large run_sd=2.0, item_sd=1.0, rep_sd=0.5
    item_vars_c = []
    for _ in range(300):
        I, R, K = 5, 4, 2
        y = 100.0 + rng.normal(0, 1.0, (I, 1, 1)) + rng.normal(0, 2.0, (1, R, 1)) + rng.normal(0, 0.5, (I, R, K))
        rows = [
            {"lot": f"L{i}", "run": f"R{r}", "val": y[i, r, k]}
            for i in range(I)
            for r in range(R)
            for k in range(K)
        ]
        res = estimate_uncertainty_from_dataframe(pd.DataFrame(rows), val_col="val", item_col="lot", run_col="run")
        item_vars_c.append(res.shared.item_sd.sd ** 2)
    assert 0.80 < float(np.mean(item_vars_c)) < 1.25

    # 3. Multi-site nested pilot with true si=0, run=1.5 -> must NOT manufacture phantom SI
    #    and multi-site shared items with true item=1.0, si=1.0 -> must NOT double-count SI into item_var
    si_nested, item_ms = [], []
    for _ in range(150):
        S, I, R, K = 3, 5, 2, 3
        u = rng.normal(0, 1.0, (1, I, 1, 1))
        v = rng.normal(0, 1.5, (S, I, R, 1))
        e = rng.normal(0, 0.5, (S, I, R, K))
        y1 = 100.0 + u + v + e
        rows1 = [
            {"site": f"S{s}", "lot": f"L{i}", "run": f"S{s}_L{i}_R{r}", "val": y1[s, i, r, k]}
            for s in range(S)
            for i in range(I)
            for r in range(R)
            for k in range(K)
        ]
        r1 = estimate_uncertainty_from_dataframe(
            pd.DataFrame(rows1), val_col="val", site_col="site", item_col="lot", run_col="run"
        )
        si_nested.append(r1.shared.site_by_item_sd.sd ** 2)

        w = rng.normal(0, 1.0, (S, I, 1, 1))
        y2 = 100.0 + u + w + rng.normal(0, 0.2, (S, I, 1, K))
        rows2 = [
            {"site": f"S{s}", "lot": f"L{i}", "val": y2[s, i, 0, k]}
            for s in range(S)
            for i in range(I)
            for k in range(K)
        ]
        r2 = estimate_uncertainty_from_dataframe(
            pd.DataFrame(rows2), val_col="val", site_col="site", item_col="lot"
        )
        item_ms.append(r2.shared.item_sd.sd ** 2)
    # Positive-part truncation of zero-mean noise has median == 0 and small positive mean (vs old 0.934 phantom SI!)
    assert float(np.median(si_nested)) < 0.10
    assert float(np.mean(si_nested)) < 0.45
    assert 0.70 < float(np.mean(item_ms)) < 1.35


def test_nested_k1_confounded_flag_and_multisite_nested_si_df():
    """Verify nested K=1 flags run_rep_confounded and multi-site nested SI uses orthogonal MS df."""
    rng = np.random.default_rng(314)
    # 1. Nested K=1 single site flags run_rep_confounded=True
    rows_k1 = [
        {"lot": f"L{i}", "run": f"L{i}_R{r}", "val": 100.0 + rng.normal(0, 1.0)}
        for i in range(4)
        for r in range(3)
    ]
    sum_k1 = estimate_uncertainty_from_dataframe(pd.DataFrame(rows_k1), val_col="val", item_col="lot", run_col="run")
    assert sum_k1.sites["Site A"].run_rep_confounded is True

    # 2. Multi-site nested with true SI > 0 produces finite orthogonal Satterthwaite df <= (I-1)*(S-1)
    S, I, R, K = 2, 5, 3, 2
    u = rng.normal(0, 2.0, (1, I, 1, 1))
    w = rng.normal(0, 1.5, (S, I, 1, 1))
    v = rng.normal(0, 0.4, (S, I, R, 1))
    e = rng.normal(0, 0.3, (S, I, R, K))
    y = 100.0 + u + w + v + e
    rows_ms = [
        {"site": f"S{s}", "lot": f"L{i}", "run": f"S{s}_L{i}_R{r}", "val": y[s, i, r, k]}
        for s in range(S)
        for i in range(I)
        for r in range(R)
        for k in range(K)
    ]
    sum_ms = estimate_uncertainty_from_dataframe(
        pd.DataFrame(rows_ms), val_col="val", site_col="site", item_col="lot", run_col="run"
    )
    assert sum_ms.shared.site_by_item_sd.sd > 0.5
    assert 1.0 <= sum_ms.shared.site_by_item_sd.df <= float((I - 1) * (S - 1))
