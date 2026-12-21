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
    SiteUncertainty,
    TransferPlan,
    VarianceComponent,
)


def _make_plan(
    transfer_type: str = "two_way",
    scale: str = "absolute",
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
    design = DesignSpec(
        n_items=4,
        n_runs=4,
        n_reps=2,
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
    plan = _make_plan("two_way", scale="absolute")
    for su in plan.sites.values():
        su.run_sd = VarianceComponent(sd=0.0, df=20.0)
    plan.design = DesignSpec(n_items=8, n_runs=1, n_reps=1)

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
    # Pass case (hierarchical + precision check, with missing observations to verify missing-cell resilience)
    plan = _make_plan("two_way", scale="absolute", include_precision=True)
    plan.design = DesignSpec(n_items=4, n_runs=6, n_reps=2, run_structure="crossed")
    df_pass = simulate_completed_experiment(plan, true_bias_b=0.1, sd_multiplier_b=1.0, seed=101)
    # Drop 2 rows at Site B to verify REML still handles missing observations cleanly
    drop_idx = df_pass.index[df_pass["site"] == "Site B"][:2]
    df_pass = df_pass.drop(index=drop_idx).reset_index(drop=True)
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


def test_three_way_bayesian_lmm_convergence_pass_fail_and_missing_cells():
    # 1. Balanced 3-way all-pairwise PASS + precision PASS (with missing rows) via PyMC NUTS + ArviZ
    plan_3 = _make_plan(
        "three_way",
        scale="absolute",
        include_precision=True,
        three_way_mode="all_pairwise",
    )
    plan_3.design = DesignSpec(n_items=4, n_runs=7, n_reps=2, run_structure="crossed")
    plan_3.criteria.max_sd_ratio = 2.5
    df_pass = simulate_completed_experiment(
        plan_3, true_bias_b=0.1, true_bias_c=-0.1, sd_multiplier_b=1.0, sd_multiplier_c=1.0, seed=201
    )
    # Drop a few rows at Site C to verify PyMC handles missing observations cleanly
    drop_idx = df_pass.index[df_pass["site"] == "Site C"][:3]
    df_pass = df_pass.drop(index=drop_idx).reset_index(drop=True)
    ev = ThreeWayBayesianLMMEvaluator(n_chains=2, n_warmup=500, n_draws=700, target_accept=0.92)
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
    plan_nested = _make_plan("two_way", scale="absolute")
    plan_nested.design = DesignSpec(n_items=6, n_runs=1, n_reps=1, run_structure="nested")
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
    """R=1 with run_sd > 0 hard-fails by default; when opted in, injects Student-t shift prior."""
    plan_r1 = _make_plan("three_way", scale="absolute", three_way_mode="vs_reference")
    for su in plan_r1.sites.values():
        su.run_sd = VarianceComponent(sd=0.8, df=15.0)
        su.rep_sd = VarianceComponent(sd=0.25, df=20.0)
    plan_r1.design = DesignSpec(n_items=3, n_runs=1, n_reps=3, run_structure="crossed")
    df_r1 = simulate_completed_experiment(plan_r1, true_bias_b=2.0, true_bias_c=0.0, seed=404)
    ev = ThreeWayBayesianLMMEvaluator(n_chains=2, n_warmup=300, n_draws=400, run_ppc=False)

    # Default weakly informative: hard unidentifiability block without MCMC
    res_blocked = ev.evaluate(plan_r1, df_r1)
    assert res_blocked.overall_pass is False
    assert res_blocked.passed_mean_all is False
    assert any("CRITICAL" in w for w in res_blocked.warnings)

    # Opted-in historical prior: injects Student-t shift
    for su in plan_r1.sites.values():
        su.use_informative_run_prior = True
    res = ev.evaluate(plan_r1, df_r1)
    assert any("Injected the opted-in historical Between-Run SD prior" in w for w in res.warnings)
    # Posterior SD for B vs A must reflect the historical run_sd (~sqrt(2)*0.8 ≈ 1.13), NOT tiny rep_sd/3 (~0.12)!
    assert res.comparisons[0].se_or_sd > 0.75


def test_tost_collinear_and_unidentifiable_precision_guards():
    """Verify REML omits collinear si_var on nested R=1 & missing-cell 1-obs/item, and blocks R=1,K=1 precision pass."""
    ev = TwoWayTOSTEvaluator()

    # 1. Exact paired-t (R=1, K=1) with precision check enabled must NOT fabricate sd_ratio = 1.0
    plan_p = _make_plan("two_way", scale="absolute", include_precision=True)
    plan_p.design = DesignSpec(n_items=10, n_runs=1, n_reps=1)
    rng = np.random.default_rng(1)
    lots = 100.0 + rng.normal(0, 3.0, size=10)
    rows = []
    for i in range(10):
        rows.append({"site": "Site A", "item_id": f"L{i}", "run_id": "R1", "replicate": 1, "observed_value": lots[i] + rng.normal(0, 0.1)})
        rows.append({"site": "Site B", "item_id": f"L{i}", "run_id": "R1", "replicate": 1, "observed_value": lots[i] + rng.normal(0, 1.0)})
    res_p = ev.evaluate(plan_p, pd.DataFrame(rows))
    assert res_p.passed_precision_all is False
    assert math.isnan(res_p.comparisons[0].sd_ratio_estimate or 0.0)
    assert any("unidentifiable" in w.lower() for w in res_p.warnings)

    # 2. Nested R=1, K=2: si_var is collinear with per-site run_var and must be omitted;
    #    precision comparability is also unidentifiable when planned run_sd > 0
    plan_n = _make_plan("two_way", scale="absolute", include_precision=True)
    plan_n.design = DesignSpec(n_items=4, n_runs=1, n_reps=2, run_structure="nested")
    df_n = simulate_completed_experiment(plan_n, seed=10)
    res_n = ev.evaluate(plan_n, df_n)
    assert res_n.variance_components["site_by_item_sd"] == 0.0
    assert res_n.passed_precision_all is False
    assert any("collinear" in w.lower() for w in res_n.warnings)

    # 3. Missing data leaves Site A with 1 obs/item while Site B has 2x2: si_var collinear with rep_var_ref
    plan_u = _make_plan("two_way", scale="absolute", include_precision=True)
    plan_u.design = DesignSpec(n_items=4, n_runs=2, n_reps=2)
    df_u = simulate_completed_experiment(plan_u, seed=11)
    # Keep only Run-01 replicate 1 at Site A so Site A has 1 obs per item
    mask_keep = (df_u["site"] != "Site A") | (
        (df_u["run_id"] == df_u.loc[df_u["site"] == "Site A", "run_id"].iloc[0])
        & (df_u["replicate"] == 1)
    )
    df_u_missing = df_u.loc[mask_keep].reset_index(drop=True)
    res_u = ev.evaluate(plan_u, df_u_missing)
    assert res_u.variance_components["site_by_item_sd"] == 0.0
    assert any("collinear" in w.lower() for w in res_u.warnings)


def test_reml_scaling_analytic_grad_unidentifiability_and_mls():
    """Verify REML scaling with huge item_sd, 2-way unidentifiability guards, and MLS precision duality."""
    ev = TwoWayTOSTEvaluator()

    # 1. REML stress test: item_sd=50, run_sd=0.01, rep_sd=0.01 (I=5, R=4, K=3)
    sites_s = {
        n: SiteUncertainty(n, 1000.0, VarianceComponent(0.01, 20.0), VarianceComponent(0.01, 20.0))
        for n in ("Site A", "Site B")
    }
    sh_s = SharedUncertainty(VarianceComponent(50.0, 20.0), VarianceComponent(0.0, 20.0))
    plan_s = TransferPlan.create(
        "Stress",
        "Assay",
        "u",
        "two_way",
        sites_s,
        sh_s,
        EquivalenceCriteria("two_way", lower_margin=-0.1, upper_margin=0.1),
        DesignSpec(5, 4, 3, "crossed"),
    )
    df_s = simulate_completed_experiment(plan_s, true_bias_b=0.005, seed=77)
    res_s = ev.evaluate(plan_s, df_s)
    assert res_s.diagnostics["reml_converged"] is True
    assert res_s.variance_components["item_sd"] > 20.0
    assert res_s.variance_components["rep_sd (Site A)"] < 0.03
    assert res_s.variance_components["rep_sd (Site B)"] < 0.03
    assert res_s.comparisons[0].se_or_sd < 0.05
    assert res_s.overall_pass is True

    # 2. Crossed R=1 with planned run_sd > 0 MUST FAIL standalone 2-way TOST
    plan_r1 = _make_plan("two_way", scale="absolute")
    plan_r1.design = DesignSpec(n_items=6, n_runs=1, n_reps=2, run_structure="crossed")
    df_r1 = simulate_completed_experiment(plan_r1, true_bias_b=0.0, seed=19)
    res_r1 = ev.evaluate(plan_r1, df_r1)
    assert res_r1.passed_mean_all is False
    assert res_r1.overall_pass is False
    assert math.isnan(res_r1.comparisons[0].se_or_sd)

    # 3. Single shared item (I=1) with planned site_by_item_sd > 0 MUST FAIL standalone 2-way TOST
    plan_i1 = _make_plan("two_way", scale="absolute")
    plan_i1.shared_uncertainty = SharedUncertainty(VarianceComponent(1.0, 20.0), VarianceComponent(0.3, 20.0))
    plan_i1.design = DesignSpec(n_items=1, n_runs=4, n_reps=2, run_structure="crossed")
    df_i1 = simulate_completed_experiment(plan_i1, true_bias_b=0.0, seed=23)
    res_i1 = ev.evaluate(plan_i1, df_i1)
    assert res_i1.passed_mean_all is False
    assert res_i1.overall_pass is False

    # 4. MLS precision check consistency: p_prec < alpha <=> sd_ratio_upper_bound < max_sd_ratio
    from src.power_analysis import compute_mls_precision_test

    est_m, ucb_m, p_m, pass_m = compute_mls_precision_test(
        num_terms=[(0.12, 3.0), (0.08, 12.0)],
        den_terms=[(0.10, 3.0), (0.09, 12.0)],
        max_sd_ratio=2.2,
        alpha=0.05,
    )
    assert pass_m == (ucb_m < 2.2) == (p_m < 0.05)

    # Single-MS MLS reduces identically to single-F test
    est_1, ucb_1, p_1, pass_1 = compute_mls_precision_test(
        num_terms=[(0.25, 10.0)],
        den_terms=[(0.20, 12.0)],
        max_sd_ratio=2.0,
        alpha=0.05,
    )
    expected_ucb_1 = math.sqrt(0.25 / 0.20) * math.sqrt(float(stats.f.ppf(0.95, 12.0, 10.0)))
    assert math.isclose(ucb_1, expected_ucb_1, rel_tol=1e-9)
    assert pass_1 == (ucb_1 < 2.0) == (p_1 < 0.05)


def test_three_way_pymc_r1_precision_block_ig_prior_and_robust():
    """Verify 3-way crossed R=1 precision block, opted-in run_var InverseGamma prior, and robust Student-t."""
    plan_3 = _make_plan("three_way", scale="absolute", include_precision=True, three_way_mode="vs_reference")
    for su in plan_3.sites.values():
        su.use_informative_run_prior = True
    plan_3.design = DesignSpec(n_items=3, n_runs=1, n_reps=2, run_structure="crossed")
    df_r1 = simulate_completed_experiment(plan_3, true_bias_b=0.0, true_bias_c=0.0, seed=61)
    ev_fast = ThreeWayBayesianLMMEvaluator(n_chains=2, n_warmup=250, n_draws=300, run_ppc=False)
    res_r1 = ev_fast.evaluate(plan_3, df_r1)
    assert res_r1.passed_precision_all is False
    assert res_r1.overall_pass is False
    assert math.isnan(res_r1.comparisons[0].sd_ratio_estimate or 0.0)
    assert any("unidentifiable" in w.lower() for w in res_r1.warnings)

    # R=2 uses opted-in informative InverseGamma prior on run_var and blocks prior-dominated receiving-site precision
    plan_3.design = DesignSpec(n_items=3, n_runs=2, n_reps=2, run_structure="crossed")
    df_r2 = simulate_completed_experiment(plan_3, true_bias_b=0.0, true_bias_c=0.0, seed=62)
    ev_r2 = ThreeWayBayesianLMMEvaluator(n_chains=2, n_warmup=500, n_draws=400, target_accept=0.95, run_ppc=False)
    res_r2 = ev_r2.evaluate(plan_3, df_r2)
    assert any("InverseGamma" in w for w in res_r2.warnings)
    assert res_r2.passed_precision_all is False  # Receiving site df=20 > exp_run_df=1 -> prior-dominated block
    assert res_r2.diagnostics["max_r_hat"] < 1.05
    assert res_r2.diagnostics["min_ess"] > 200

    # Robust likelihood samples nu_obs > 2 and scales ip_sd properly
    ev_rob = ThreeWayBayesianLMMEvaluator(
        n_chains=2, n_warmup=300, n_draws=300, target_accept=0.93, robust_likelihood=True, run_ppc=False
    )
    res_rob = ev_rob.evaluate(plan_3, df_r2)
    nu_row = [r for r in res_rob.diagnostics["arviz_summary"] if r.get("index") == "nu_obs"][0]
    assert float(nu_row["mean"]) > 2.0
    assert any("nu_obs > 2" in w for w in res_rob.warnings)


def test_new_evaluation_statistical_guards_and_unbalanced_mls():
    """Regression tests for 3-way I=1 block, prior sensitivity with IG, unbalanced MLS, and nested R=1 precision block."""
    # 1. 3-way I=1 with site_by_item_sd > 0 hard-fails without MCMC
    plan_i1 = _make_plan("three_way", scale="absolute")
    plan_i1.shared_uncertainty = SharedUncertainty(VarianceComponent(1.0, 20.0), VarianceComponent(0.5, 20.0))
    plan_i1.design = DesignSpec(n_items=1, n_runs=4, n_reps=2)
    df_i1 = simulate_completed_experiment(plan_i1, seed=12)
    ev_3 = ThreeWayBayesianLMMEvaluator(n_chains=2, n_warmup=200, n_draws=250, run_ppc=False)
    res_i1 = ev_3.evaluate(plan_i1, df_i1)
    assert res_i1.overall_pass is False
    assert res_i1.diagnostics.get("unidentifiable") is True

    # 2. 3-way nested R=1 precision check blocked
    plan_nest = _make_plan("three_way", scale="absolute", include_precision=True)
    plan_nest.design = DesignSpec(n_items=4, n_runs=1, n_reps=2, run_structure="nested")
    df_nest = simulate_completed_experiment(plan_nest, seed=13)
    res_nest = ev_3.evaluate(plan_nest, df_nest)
    assert res_nest.passed_precision_all is False
    assert any("nested r=1" in w.lower() for w in res_nest.warnings)

    # 3. Prior sensitivity actually perturbs opted-in InverseGamma run priors
    plan_ig = _make_plan("three_way", scale="absolute")
    plan_ig.design = DesignSpec(n_items=3, n_runs=2, n_reps=2)
    for su in plan_ig.sites.values():
        su.run_sd = VarianceComponent(sd=0.05, df=30.0)
        su.use_informative_run_prior = True
    # Generate data with much larger true run_sd (0.8) so IG(0.05, df=30) strongly conflicts with data
    plan_dgp = _make_plan("three_way", scale="absolute")
    plan_dgp.design = DesignSpec(n_items=3, n_runs=2, n_reps=2)
    for su in plan_dgp.sites.values():
        su.run_sd = VarianceComponent(sd=0.8, df=30.0)
    df_conf = simulate_completed_experiment(plan_dgp, true_bias_b=0.5, true_bias_c=0.0, seed=14)
    sens = run_prior_sensitivity_analysis(plan_ig, df_conf, ev_3)
    p_base = float(sens.loc[sens["Prior Regime"].str.startswith("Baseline"), "P(δ ∈ ROPE)"].iloc[0])
    p_wide = float(sens.loc[sens["Prior Regime"].str.startswith("Wider"), "P(δ ∈ ROPE)"].iloc[0])
    assert abs(p_base - p_wide) > 0.05

    # 4. Unbalanced missing-row 2-way evaluation preserves 2-term orthogonal MLS (not 1-term fallback)
    from src.evaluation.tost import _extract_site_mls_ms_terms

    plan_2 = _make_plan("two_way", scale="absolute", include_precision=True)
    plan_2.design = DesignSpec(n_items=4, n_runs=5, n_reps=2)
    df_2 = simulate_completed_experiment(plan_2, seed=15)
    sub_b = df_2.loc[df_2["site"] == "Site B"].iloc[1:].copy()
    sub_b["_y"] = sub_b["observed_value"]
    terms = _extract_site_mls_ms_terms(sub_b, ip_var_reml=0.2, df_reml_ip=10.0)
    assert len(terms) == 2

    # 5. 3-way I=1, R=4, K=1 evaluates cleanly (aligned single-IP model)
    plan_k1 = _make_plan("three_way", scale="absolute", include_precision=True)
    plan_k1.design = DesignSpec(n_items=1, n_runs=4, n_reps=1)
    df_k1 = simulate_completed_experiment(plan_k1, seed=16)
    res_k1 = ev_3.evaluate(plan_k1, df_k1)
    assert res_k1.passed_precision_all is not None


def test_three_way_r1_k1_with_si_sd_blocks_precision():
    """Verify 3-way R=1, K=1 with run_sd=0 and planned site_by_item_sd>0 blocks precision comparability."""
    plan = _make_plan("three_way", scale="absolute", include_precision=True)
    for su in plan.sites.values():
        su.run_sd = VarianceComponent(sd=0.0, df=20.0)
        su.rep_sd = VarianceComponent(sd=0.25, df=20.0)
    plan.shared_uncertainty = SharedUncertainty(VarianceComponent(1.0, 20.0), VarianceComponent(0.5, 20.0))
    plan.design = DesignSpec(n_items=4, n_runs=1, n_reps=1, run_structure="crossed")
    df_sim = simulate_completed_experiment(plan, seed=21)
    ev_fast = ThreeWayBayesianLMMEvaluator(n_chains=2, n_warmup=150, n_draws=150, run_ppc=False)
    res = ev_fast.evaluate(plan, df_sim)
    assert res.passed_precision_all is False
    assert any("1 observation per (site, item)" in w for w in res.warnings)


def test_three_way_pymc_physical_prior_and_equivalence_rules():
    """Verify Tab 4 PyMC anchors within_prior_scale to 2.5*max_phys_sd (independent of Delta) and supports both rules."""
    from src.models import compute_within_prior_scale

    plan_tos = _make_plan("three_way", scale="absolute", include_precision=False)
    plan_tos.criteria.lower_margin = -10.0
    plan_tos.criteria.upper_margin = 10.0
    plan_tos.criteria.bayesian_equivalence_rule = "two_one_sided"
    df_sim = simulate_completed_experiment(plan_tos, seed=31)

    expected_scale = compute_within_prior_scale(
        plan_tos.sites.values(), plan_tos.shared_uncertainty, 10.0
    )
    assert expected_scale < 2.0  # Physical scale (~1.15), NOT margin half-width (10.0)!

    ev_fast = ThreeWayBayesianLMMEvaluator(n_chains=2, n_warmup=150, n_draws=150, hdi_prob=0.90, run_ppc=False)
    res_tos = ev_fast.evaluate(plan_tos, df_sim)
    assert math.isclose(res_tos.diagnostics["within_prior_scale"], expected_scale, rel_tol=1e-9)
    assert res_tos.diagnostics["bayesian_equivalence_rule"] == "two_one_sided"
    assert res_tos.diagnostics["decision_interval"] == "90% ETI"
    assert res_tos.comparisons[0].metric_label == "min(P(δ > L), P(δ < U))"
    c0 = res_tos.comparisons[0]
    draws_0 = np.asarray(res_tos.posterior_draws[c0.comparison], dtype=float)
    q_lo, q_hi = np.quantile(draws_0, [0.05, 0.95])
    assert math.isclose(c0.lower_bound, float(q_lo), rel_tol=1e-9)
    assert math.isclose(c0.upper_bound, float(q_hi), rel_tol=1e-9)
    assert c0.passed_mean == bool(c0.lower_bound >= c0.equivalence_lower and c0.upper_bound <= c0.equivalence_upper)

    plan_rope = TransferPlan.from_json(plan_tos.to_json())
    plan_rope.criteria.bayesian_equivalence_rule = "joint_rope"
    res_rope = ev_fast.evaluate(plan_rope, df_sim)
    assert res_rope.diagnostics["bayesian_equivalence_rule"] == "joint_rope"
    assert res_rope.diagnostics["decision_interval"] == "90% HDI"
    assert res_rope.comparisons[0].metric_label == "P(δ in ROPE | data)"
    assert res_tos.comparisons[0].p_value_or_rope_prob >= res_rope.comparisons[0].p_value_or_rope_prob - 1e-12


def test_three_way_pooled_residuals_overridden_for_precision_check():
    """When precision check is enabled, pooled residuals are overridden to heteroscedastic per-site SDs."""
    plan_3p = _make_plan("three_way", scale="absolute", include_precision=True)
    df_3p = simulate_completed_experiment(plan_3p, true_bias_b=0.0, true_bias_c=0.0, seed=404)
    ev = ThreeWayBayesianLMMEvaluator(
        n_chains=2,
        n_warmup=150,
        n_draws=150,
        pooled_residual_variance=True,
        run_ppc=False,
    )
    res = ev.evaluate(plan_3p, df_3p)
    assert res.diagnostics["residual_variance_model"] == "Per-site (heteroscedastic)"
    assert "rep_sd (pooled)" not in res.variance_components
    assert "rep_sd (Site A)" in res.variance_components
    assert "rep_sd (Site B)" in res.variance_components
    assert "rep_sd (Site C)" in res.variance_components
    assert any("overridden to per-site (heteroscedastic)" in w for w in res.warnings)
