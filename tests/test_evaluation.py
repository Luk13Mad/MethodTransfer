"""Comprehensive unit & integration tests for Step 2 Evaluation (2-way TOST & 3-way Bayesian LMM)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from src.doe_generator import export_doe_to_excel_bytes
from src.evaluation.bayesian_lmm import (
    ThreeWayBayesianLMMEvaluator,
    run_prior_sensitivity_analysis,
)
from src.evaluation.reporting import (
    generate_evaluation_report_markdown,
    load_completed_run_sheet,
    simulate_completed_experiment,
)
from src.evaluation.tost import TwoWayTOSTEvaluator
from src.models import (
    DesignSpec,
    EquivalenceCriteria,
    SharedUncertainty,
    SiteDesignSpec,
    SiteUncertainty,
    TransferPlan,
    VarianceComponent,
)


def _make_plan(
    transfer_type: str = "two_way",
    scale: str = "absolute",
    pairing: str = "paired",
    unbalanced: bool = False,
    include_precision: bool = False,
    three_way_mode: str = "vs_reference",
) -> TransferPlan:
    names = ["Site A", "Site B"] if transfer_type == "two_way" else ["Site A", "Site B", "Site C"]
    if scale == "relative_log":
        sites = {
            n: SiteUncertainty(
                site_name=n,
                mean=100.0,
                run_sd=VarianceComponent(sd=0.006, df=20.0),
                rep_sd=VarianceComponent(sd=0.005, df=30.0),
            )
            for n in names
        }
        shared = SharedUncertainty(item_sd=VarianceComponent(sd=0.02, df=15.0))
        lo, hi = math.log(0.95), math.log(1.0 / 0.95)
    else:
        sites = {
            n: SiteUncertainty(
                site_name=n,
                mean=100.0,
                run_sd=VarianceComponent(sd=0.35, df=20.0),
                rep_sd=VarianceComponent(sd=0.30, df=30.0),
            )
            for n in names
        }
        shared = SharedUncertainty(item_sd=VarianceComponent(sd=1.8, df=15.0))
        lo, hi = -2.0, 2.0

    criteria = EquivalenceCriteria(
        transfer_type=transfer_type,  # type: ignore[arg-type]
        scale=scale,  # type: ignore[arg-type]
        lower_margin=lo,
        upper_margin=hi,
        alpha=0.05,
        three_way_mode=three_way_mode,  # type: ignore[arg-type]
        rope_prob_threshold=0.95,
        include_precision_check=include_precision,
        max_sd_ratio=1.6,
        precision_alpha=0.05,
        random_seed=42,
    )
    if unbalanced:
        sd_map = {
            "Site A": SiteDesignSpec(n_items=5, n_runs=4, n_reps=2),
            "Site B": SiteDesignSpec(n_items=4, n_runs=3, n_reps=2),
        }
        if transfer_type == "three_way":
            sd_map["Site C"] = SiteDesignSpec(n_items=4, n_runs=3, n_reps=2)
        design = DesignSpec(
            n_items=5,
            n_runs=4,
            n_reps=2,
            pairing=pairing,  # type: ignore[arg-type]
            run_structure="crossed",
            unbalanced=True,
            site_designs=sd_map,
        )
    else:
        design = DesignSpec(
            n_items=4,
            n_runs=4,
            n_reps=2,
            pairing=pairing,  # type: ignore[arg-type]
            run_structure="crossed",
        )

    return TransferPlan.create(
        title="Eval Test Plan",
        method_name="HPLC Assay",
        analyte_unit="% LC",
        transfer_type=transfer_type,  # type: ignore[arg-type]
        sites=sites,
        shared_uncertainty=shared,
        criteria=criteria,
        design=design,
    )


def test_two_way_tost_exact_paired_t_reduction():
    plan = _make_plan("two_way", scale="absolute", pairing="paired")
    plan.design = DesignSpec(n_items=8, n_runs=1, n_reps=1, pairing="paired")

    rng = np.random.default_rng(7)
    lot_vals = 100.0 + rng.normal(0, 3.0, size=8)
    diffs_true = rng.normal(0.25, 0.4, size=8)
    rows = []
    for i in range(8):
        rows.append({"site": "Site A", "item_id": f"Lot-{i + 1:02d}", "run_id": "R1", "replicate": 1, "observed_value": lot_vals[i]})
        rows.append({"site": "Site B", "item_id": f"Lot-{i + 1:02d}", "run_id": "R1", "replicate": 1, "observed_value": lot_vals[i] + diffs_true[i]})
    df = pd.DataFrame(rows)

    ev = TwoWayTOSTEvaluator()
    res = ev.evaluate(plan, df)
    comp = res.comparisons[0]

    # Compare against textbook paired t-test
    mean_d = float(np.mean(diffs_true))
    se_d = float(np.std(diffs_true, ddof=1) / math.sqrt(8))
    t_crit = float(stats.t.ppf(0.95, 7))
    assert math.isclose(comp.estimate, mean_d, rel_tol=1e-9)
    assert math.isclose(comp.se_or_sd, se_d, rel_tol=1e-9)
    assert comp.df == 7.0
    assert math.isclose(comp.lower_bound, mean_d - t_crit * se_d, rel_tol=1e-9)
    assert math.isclose(comp.upper_bound, mean_d + t_crit * se_d, rel_tol=1e-9)
    assert res.overall_pass is True


def test_two_way_reml_tost_pass_fail_precision_and_log_scale():
    # Pass case (unbalanced hierarchical + precision check)
    plan = _make_plan("two_way", scale="absolute", unbalanced=True, include_precision=True)
    df_pass = simulate_completed_experiment(plan, true_bias_b=0.1, sd_multiplier_b=1.0, seed=101)
    ev = TwoWayTOSTEvaluator()
    res_pass = ev.evaluate(plan, df_pass)
    assert res_pass.passed_mean_all is True
    assert res_pass.passed_precision_all is True
    assert res_pass.overall_pass is True
    assert len(res_pass.residuals) == len(df_pass)

    # Fail mean equivalence (large bias)
    df_fail_bias = simulate_completed_experiment(plan, true_bias_b=2.6, sd_multiplier_b=1.0, seed=102)
    res_fail_bias = ev.evaluate(plan, df_fail_bias)
    assert res_fail_bias.passed_mean_all is False
    assert res_fail_bias.overall_pass is False

    # Fail precision comparability (Site B has 4x higher SD)
    df_fail_prec = simulate_completed_experiment(plan, true_bias_b=0.0, sd_multiplier_b=4.0, seed=103)
    res_fail_prec = ev.evaluate(plan, df_fail_prec)
    assert res_fail_prec.passed_precision_all is False
    assert res_fail_prec.overall_pass is False

    # Relative / log scale pass
    plan_log = _make_plan("two_way", scale="relative_log", include_precision=False)
    df_log = simulate_completed_experiment(plan_log, true_bias_b=math.log(1.005), seed=104)
    res_log = ev.evaluate(plan_log, df_log)
    assert res_log.overall_pass is True
    assert "TOST" in generate_evaluation_report_markdown(plan_log, res_log)


def test_three_way_bayesian_lmm_convergence_pass_fail_and_unbalanced():
    # 1. Unbalanced 3-way all-pairwise PASS + precision PASS via PyMC NUTS + ArviZ
    plan_3 = _make_plan(
        "three_way",
        scale="absolute",
        unbalanced=True,
        include_precision=True,
        three_way_mode="all_pairwise",
    )
    plan_3.design.site_designs = {
        "Site A": SiteDesignSpec(n_items=5, n_runs=8, n_reps=2),
        "Site B": SiteDesignSpec(n_items=4, n_runs=7, n_reps=2),
        "Site C": SiteDesignSpec(n_items=4, n_runs=7, n_reps=2),
    }
    plan_3.criteria.max_sd_ratio = 2.5
    df_pass = simulate_completed_experiment(
        plan_3, true_bias_b=0.1, true_bias_c=-0.1, sd_multiplier_b=1.0, sd_multiplier_c=1.0, seed=201
    )
    ev = ThreeWayBayesianLMMEvaluator(n_chains=2, n_warmup=400, n_draws=500, target_accept=0.92)
    res_pass = ev.evaluate(plan_3, df_pass)

    assert "PyMC" in res_pass.method
    assert "ArviZ" in res_pass.diagnostics["backend"]
    assert len(res_pass.diagnostics["arviz_summary"]) >= 3
    assert len(res_pass.comparisons) == 3
    assert res_pass.diagnostics["max_r_hat"] < 1.05
    assert res_pass.diagnostics["min_ess"] > 200
    assert res_pass.passed_mean_all is True
    assert res_pass.passed_precision_all is True
    assert res_pass.overall_pass is True
    assert len(res_pass.posterior_draws) == 3

    # 1b. Precision FAIL when Site C has 4x higher SD
    df_fail_prec = simulate_completed_experiment(
        plan_3, true_bias_b=0.0, true_bias_c=0.0, sd_multiplier_b=1.0, sd_multiplier_c=4.0, seed=203
    )
    res_fail_prec = ev.evaluate(plan_3, df_fail_prec)
    assert res_fail_prec.passed_precision_all is False
    assert res_fail_prec.overall_pass is False

    # 2. Biased Site B -> FAIL (also exercise robust Student-t likelihood)
    ev_robust = ThreeWayBayesianLMMEvaluator(
        n_chains=2, n_warmup=300, n_draws=400, target_accept=0.92, robust_likelihood=True
    )
    df_fail = simulate_completed_experiment(
        plan_3, true_bias_b=2.8, true_bias_c=0.0, sd_multiplier_b=1.0, sd_multiplier_c=1.0, seed=202
    )
    res_fail = ev_robust.evaluate(plan_3, df_fail)
    assert res_fail.diagnostics["likelihood"] == "Student-t (robust)"
    assert res_fail.passed_mean_all is False
    assert res_fail.overall_pass is False
    ba_comp = res_fail.comparisons[0]
    assert ba_comp.passed_mean is False
    assert ba_comp.estimate > 1.8

    # 3. Report & JSON export + Excel Master_Run_Sheet roundtrip + PPC summary
    assert res_pass.diagnostics["ppc"] is not None
    assert 0.0 <= res_pass.diagnostics["ppc"]["coverage_90"] <= 1.0
    assert len(res_pass.diagnostics["ppc"]["site_stats"]) == 3

    md = generate_evaluation_report_markdown(plan_3, res_pass)
    assert "PyMC" in md
    assert "ArviZ" in md
    assert "Posterior Predictive Check" in md
    assert "PASS" in md
    summary_json = res_pass.to_summary_json()
    assert plan_3.plan_id in summary_json
    assert "y_rep_sample_draws" not in summary_json

    xlsx_bytes = export_doe_to_excel_bytes(plan_3, df_pass)
    reloaded = load_completed_run_sheet(xlsx_bytes, "transfer.xlsx")
    assert len(reloaded) == len(df_pass)
    assert ev.validate_data(plan_3, reloaded) == []


def test_pooled_residuals_and_prior_sensitivity():
    # 1. Two-Way TOST with pooled homoscedastic residuals
    plan_2 = _make_plan("two_way", scale="absolute", include_precision=True)
    df_2 = simulate_completed_experiment(plan_2, true_bias_b=0.05, seed=301)
    ev_2_pool = TwoWayTOSTEvaluator(pooled_residual_variance=True)
    res_2_pool = ev_2_pool.evaluate(plan_2, df_2)
    assert res_2_pool.diagnostics["residual_variance_model"] == "Pooled (homoscedastic)"
    assert math.isclose(
        res_2_pool.variance_components["rep_sd (Site A)"],
        res_2_pool.variance_components["rep_sd (Site B)"],
        rel_tol=1e-9,
    )
    assert any("Pooled residual variance" in w for w in res_2_pool.warnings)

    # 2. Three-Way PyMC LMM with pooled residuals + Prior Sensitivity check
    plan_3 = _make_plan("three_way", scale="absolute", three_way_mode="vs_reference")
    df_3 = simulate_completed_experiment(plan_3, true_bias_b=0.1, true_bias_c=-0.1, seed=302)
    ev_3_pool = ThreeWayBayesianLMMEvaluator(
        n_chains=2,
        n_warmup=250,
        n_draws=300,
        pooled_residual_variance=True,
        run_ppc=True,
    )
    res_3_pool = ev_3_pool.evaluate(plan_3, df_3)
    assert res_3_pool.diagnostics["residual_variance_model"] == "Pooled (homoscedastic)"
    assert "rep_sd (pooled)" in res_3_pool.variance_components
    assert res_3_pool.diagnostics["ppc"] is not None

    sens_df = run_prior_sensitivity_analysis(plan_3, df_3, ev_3_pool)
    assert len(sens_df) == 6  # 3 prior regimes x 2 comparisons (vs_reference)
    assert sens_df["Prior Regime"].nunique() == 3
    assert res_3_pool.diagnostics.get("joint_rope_prob") is not None
    assert 0.0 <= float(res_3_pool.diagnostics["joint_rope_prob"]) <= 1.0


def test_tost_log_scale_ip_df_and_nested_paired_t_reduction():
    """Verify tost.py computes site_ip_dfs on analysis-scale _y (not raw scale) and handles nested R=1,K=1."""
    # 1. Multi-decade relative_log data: scaling all observations by 10x must leave site_ip_dfs identical
    rng = np.random.default_rng(77)
    rows = []
    for s in ("Site A", "Site B"):
        v_r = rng.normal(0, 0.05, size=4)
        for i_c, c_val in enumerate((10.0, 100.0, 1000.0)):
            for r_i in range(4):
                for k_i in range(3):
                    y_ln = math.log(c_val) + v_r[r_i] + rng.normal(0, 0.02)
                    rows.append(
                        {
                            "site": s,
                            "item_id": f"Conc-{i_c}",
                            "run_id": f"{s}-R{r_i}",
                            "replicate": k_i + 1,
                            "observed_value": math.exp(y_ln),
                        }
                    )
    df_log = pd.DataFrame(rows)
    plan_log = _make_plan("two_way", scale="relative_log", include_precision=True)
    ev = TwoWayTOSTEvaluator()
    res1 = ev.evaluate(plan_log, df_log)

    df_log_scaled = df_log.copy()
    df_log_scaled["observed_value"] = df_log_scaled["observed_value"] * 17.3
    res2 = ev.evaluate(plan_log, df_log_scaled)
    assert math.isclose(
        res1.diagnostics["site_ip_dfs"]["Site A"],
        res2.diagnostics["site_ip_dfs"]["Site A"],
        rel_tol=1e-4,
    )

    # 2. Nested R=1, K=1 (unique run_id per item) reduces cleanly to exact paired t-test
    plan_nested = _make_plan("two_way", scale="absolute", pairing="paired")
    plan_nested.design = DesignSpec(n_items=6, n_runs=1, n_reps=1, pairing="paired", run_structure="nested")
    df_nested = simulate_completed_experiment(plan_nested, true_bias_b=0.1, seed=88)
    res_nested = ev.evaluate(plan_nested, df_nested)
    assert res_nested.comparisons[0].df == 5.0

    # 3. Low-magnitude trace assay simulation does not round values to 0.0
    plan_trace = _make_plan("two_way", scale="relative_log")
    for su in plan_trace.sites.values():
        su.mean = 1e-5
    df_trace = simulate_completed_experiment(plan_trace, true_bias_b=0.0, seed=91)
    assert (df_trace["observed_value"] > 0).all()


def test_three_way_single_run_injects_historical_prior_shift():
    """Option (a): R=1 with planned run_sd > 0 must inject Student-t shift prior so H0 boundary is controlled."""
    plan_r1 = _make_plan("three_way", scale="absolute", three_way_mode="vs_reference")
    for su in plan_r1.sites.values():
        su.run_sd = VarianceComponent(sd=0.8, df=15.0)
        su.rep_sd = VarianceComponent(sd=0.25, df=20.0)
    plan_r1.design = DesignSpec(n_items=3, n_runs=1, n_reps=3, pairing="paired", run_structure="crossed")
    df_r1 = simulate_completed_experiment(plan_r1, true_bias_b=2.0, true_bias_c=0.0, seed=404)
    ev = ThreeWayBayesianLMMEvaluator(n_chains=2, n_warmup=300, n_draws=400, run_ppc=False)
    res = ev.evaluate(plan_r1, df_r1)
    assert any("Injected the plan's historical Between-Run SD prior" in w for w in res.warnings)
    # Posterior SD for B vs A must reflect the historical run_sd (~sqrt(2)*0.8 ≈ 1.13), NOT tiny rep_sd/3 (~0.12)!
    assert res.comparisons[0].se_or_sd > 0.75
