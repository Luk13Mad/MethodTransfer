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
