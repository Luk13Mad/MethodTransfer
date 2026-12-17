"""Unit tests for 2-way TOST and 3-way Bayesian LMM power analysis."""

from __future__ import annotations

import math

import pytest

from src.models import (
    DesignSpec,
    EquivalenceCriteria,
    SharedUncertainty,
    SiteUncertainty,
    VarianceComponent,
)
from src.power_analysis import (
    analyze_power,
    compute_contrast_variance_budget,
    compute_pairwise_se_and_df,
    exact_tost_power,
    precision_ratio_power,
    search_candidate_designs,
)


def _make_sites(n_sites: int = 3, run_sd: float = 0.5, rep_sd: float = 0.4, df: float = 20.0):
    names = ["Site A", "Site B", "Site C"][:n_sites]
    return {
        name: SiteUncertainty(
            site_name=name,
            mean=100.0,
            run_sd=VarianceComponent(sd=run_sd, df=df),
            rep_sd=VarianceComponent(sd=rep_sd, df=df),
        )
        for name in names
    }


def test_exact_tost_boundary_type_i_error_and_symmetry():
    # At boundary delta == upper_margin, TOST rejection rate must be <= alpha (approaches alpha for small SE)
    rate_boundary = exact_tost_power(
        delta=2.0, lower_margin=-2.0, upper_margin=2.0, se=0.3, df=20.0, alpha=0.05
    )
    assert math.isclose(rate_boundary, 0.05, abs_tol=1e-3)

    # Symmetry around 0
    p_pos = exact_tost_power(delta=0.5, lower_margin=-2.0, upper_margin=2.0, se=0.5, df=15.0, alpha=0.05)
    p_neg = exact_tost_power(delta=-0.5, lower_margin=-2.0, upper_margin=2.0, se=0.5, df=15.0, alpha=0.05)
    assert math.isclose(p_pos, p_neg, abs_tol=1e-7)

    # Monotonicity in SE (smaller SE -> higher power at delta = 0)
    p_small_se = exact_tost_power(delta=0.0, lower_margin=-2.0, upper_margin=2.0, se=0.3, df=15.0, alpha=0.05)
    p_large_se = exact_tost_power(delta=0.0, lower_margin=-2.0, upper_margin=2.0, se=0.8, df=15.0, alpha=0.05)
    assert p_small_se > p_large_se


def test_paired_cancels_item_sd():
    sites = _make_sites(2, run_sd=0.0, rep_sd=0.5)
    shared_small = SharedUncertainty(item_sd=VarianceComponent(sd=0.5, df=20.0))
    shared_huge = SharedUncertainty(item_sd=VarianceComponent(sd=50.0, df=20.0))

    d_paired = DesignSpec(n_items=4, n_runs=2, n_reps=2)

    se_small, _, _ = compute_pairwise_se_and_df(sites["Site A"], sites["Site B"], shared_small, d_paired)
    se_huge, _, _ = compute_pairwise_se_and_df(sites["Site A"], sites["Site B"], shared_huge, d_paired)

    # Paired SE must cancel item_sd identically and depend only on rep_sd (0.5): sqrt(2 * 0.25 / 16) = 0.1768
    expected = math.sqrt(2.0 * 0.25 / 16.0)
    assert math.isclose(se_small, expected, rel_tol=1e-6)
    assert math.isclose(se_huge, expected, rel_tol=1e-6)


def test_precision_ratio_power_exact_boundary():
    # At true ratio == max_sd_ratio, power must equal alpha exactly!
    p_null = precision_ratio_power(sd_ref=1.0, sd_rec=1.5, df_ref=20.0, df_rec=20.0, max_sd_ratio=1.5, alpha=0.05)
    assert math.isclose(p_null, 0.05, abs_tol=1e-9)

    # When true ratio == 1.0 < 1.5, power increases with df
    p_low_df = precision_ratio_power(sd_ref=1.0, sd_rec=1.0, df_ref=10.0, df_rec=10.0, max_sd_ratio=1.5, alpha=0.05)
    p_hi_df = precision_ratio_power(sd_ref=1.0, sd_rec=1.0, df_ref=60.0, df_rec=60.0, max_sd_ratio=1.5, alpha=0.05)
    assert p_hi_df > p_low_df > 0.05


def test_two_way_assurance_power_reflects_small_df():
    sites_small_df = _make_sites(2, run_sd=0.5, rep_sd=0.4, df=3.0)
    sites_large_df = _make_sites(2, run_sd=0.5, rep_sd=0.4, df=500.0)
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=1.5, df=10.0))
    criteria = EquivalenceCriteria(
        transfer_type="two_way",
        lower_margin=-1.5,
        upper_margin=1.5,
        use_assurance_power=True,
    )
    design = DesignSpec(n_items=4, n_runs=4, n_reps=2)

    res_small = analyze_power(sites_small_df, shared, criteria, design)
    res_large = analyze_power(sites_large_df, shared, criteria, design)

    # Conditional power is identical, but assurance power with df=3 should be lower due to heavy upper variance tail
    assert math.isclose(res_small.conditional_power, res_large.conditional_power, abs_tol=1e-6)
    assert res_small.assurance_power < res_large.assurance_power


def test_three_way_bayesian_lmm_power_properties():
    sites = _make_sites(3, run_sd=0.4, rep_sd=0.35, df=30.0)
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=2.0, df=20.0))

    crit_ref = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-1.5,
        upper_margin=1.5,
        three_way_mode="vs_reference",
        rope_prob_threshold=0.95,
        use_assurance_power=False,
        n_mc_sims=1200,
    )
    crit_all = EquivalenceCriteria(**{**crit_ref.__dict__, "three_way_mode": "all_pairwise"})

    d_small = DesignSpec(n_items=3, n_runs=2, n_reps=2)
    d_large = DesignSpec(n_items=5, n_runs=5, n_reps=2)

    res_small = analyze_power(sites, shared, crit_ref, d_small)
    res_large_ref = analyze_power(sites, shared, crit_ref, d_large)
    res_large_all = analyze_power(sites, shared, crit_all, d_large)

    # Larger design gives higher power
    assert res_large_ref.conditional_power > res_small.conditional_power
    # All-pairwise is stricter (or equal) than vs-reference only
    assert res_large_all.conditional_power <= res_large_ref.conditional_power + 0.02
    assert len(res_large_ref.power_by_comparison) == 2
    assert len(res_large_all.power_by_comparison) == 3
    # Boundary false equivalence rate should stay reasonably controlled
    assert res_large_ref.boundary_false_equiv_rate is not None
    assert res_large_ref.boundary_false_equiv_rate < 0.12


def test_grid_search_finds_passing_design():
    sites = _make_sites(2, run_sd=0.4, rep_sd=0.35, df=30.0)
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=1.5, df=20.0))
    criteria = EquivalenceCriteria(
        transfer_type="two_way",
        lower_margin=-1.5,
        upper_margin=1.5,
        target_power=0.80,
        use_assurance_power=False,
    )
    base = DesignSpec(run_structure="crossed")
    df = search_candidate_designs(
        sites=sites,
        shared=shared,
        criteria=criteria,
        base_design=base,
        item_range=[2, 4],
        run_range=[2, 4, 6],
        rep_range=[1, 2],
    )
    assert len(df) == 12
    assert df["meets_target"].any()
    # First row must meet target and have minimal total_obs among passing designs
    passing = df.loc[df["meets_target"]]
    assert df.iloc[0]["meets_target"]
    assert df.iloc[0]["total_obs"] == passing["total_obs"].min()


def test_variance_budget_shares_exact_and_sum_to_100():
    sites = _make_sites(2, run_sd=0.6, rep_sd=0.4, df=20.0)
    shared = SharedUncertainty(
        item_sd=VarianceComponent(sd=2.0, df=15.0),
        site_by_item_sd=VarianceComponent(sd=0.3, df=15.0),
    )
    criteria = EquivalenceCriteria(transfer_type="two_way", lower_margin=-2.0, upper_margin=2.0)

    # Balanced paired: Between-Run + Repeatability + Site x Item sum to 100% (Across-Item cancels)
    d_paired = DesignSpec(n_items=4, n_runs=2, n_reps=2, run_structure="crossed")
    b_paired = compute_contrast_variance_budget(sites, shared, criteria, d_paired)
    row = b_paired.iloc[0]
    assert "Across-Item (%)" not in b_paired.columns
    total_pct = row["Between-Run (%)"] + row["Repeatability (%)"] + row["Site × Item (%)"]
    assert math.isclose(total_pct, 100.0, abs_tol=1e-4)
    # Between-Run variance = 2 * 0.36 / 2 = 0.36; Site x Item = 2 * 0.09 / 4 = 0.045; Rep = 2 * 0.16 / 16 = 0.02
    assert math.isclose(row["Total Var"], 0.36 + 0.045 + 0.02, rel_tol=1e-5)

    # Nested runs: Between-Run variance = 2 * 0.36 / (4 * 2) = 0.09
    d_nested = DesignSpec(n_items=4, n_runs=2, n_reps=2, run_structure="nested")
    b_nested = compute_contrast_variance_budget(sites, shared, criteria, d_nested)
    rn = b_nested.iloc[0]
    total_pct_n = rn["Between-Run (%)"] + rn["Repeatability (%)"] + rn["Site × Item (%)"]
    assert math.isclose(total_pct_n, 100.0, abs_tol=1e-4)
    assert math.isclose(rn["Total Var"], 0.09 + 0.045 + 0.02, rel_tol=1e-5)


def test_unidentifiable_single_obs_and_single_run_calibration():
    sites = _make_sites(3, run_sd=0.6, rep_sd=0.4, df=20.0)
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=1.5, df=15.0))
    d_111 = DesignSpec(n_items=1, n_runs=1, n_reps=1)

    # 1 observation per site -> 0 df -> unidentifiable -> power must be 0.0
    res2 = analyze_power(
        sites, shared, EquivalenceCriteria(transfer_type="two_way", lower_margin=-2.0, upper_margin=2.0), d_111
    )
    res3 = analyze_power(
        sites, shared, EquivalenceCriteria(transfer_type="three_way", lower_margin=-2.0, upper_margin=2.0), d_111
    )
    assert res2.joint_power == 0.0
    assert res3.joint_power == 0.0
    assert any("Unidentifiable" in n for n in res3.notes)

    # Single run (R=1) with run_sd > 0 must NOT inflate false equivalence rate;
    # standalone multi-run designs (R=2 -> R=3) must be monotonically increasing in power.
    d_r1 = DesignSpec(n_items=3, n_runs=1, n_reps=3)
    d_r2 = DesignSpec(n_items=3, n_runs=2, n_reps=3)
    d_r3 = DesignSpec(n_items=3, n_runs=3, n_reps=3)
    crit_3 = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-3.0,
        upper_margin=3.0,
        use_assurance_power=False,
        n_mc_sims=1000,
    )
    res_r1 = analyze_power(sites, shared, crit_3, d_r1)
    res_r2 = analyze_power(sites, shared, crit_3, d_r2)
    res_r3 = analyze_power(sites, shared, crit_3, d_r3)
    assert res_r1.boundary_false_equiv_rate is not None
    assert res_r1.boundary_false_equiv_rate < 0.08
    assert res_r3.joint_power >= res_r2.joint_power

    # Standalone 2-way frequentist TOST is unidentifiable when R=1 and run_sd > 0
    res2_r1 = analyze_power(
        {"Site A": sites["Site A"], "Site B": sites["Site B"]},
        shared,
        EquivalenceCriteria(transfer_type="two_way", lower_margin=-3.0, upper_margin=3.0),
        d_r1,
    )
    assert res2_r1.joint_power == 0.0
    assert any("Unidentifiable" in n for n in res2_r1.notes)


def test_w_space_quadrature_exact_at_small_df():
    """Verify 64-point Gauss-Legendre in w-space eliminates the df < 2 chi2 singularity error."""
    from scipy import integrate, stats

    for df in (1.0, 1.2, 1.5):
        se = 0.15
        gl_val = exact_tost_power(delta=0.0, lower_margin=-2.0, upper_margin=2.0, se=se, df=df, alpha=0.05)
        t_crit = float(stats.t.ppf(0.95, df))
        w_max = 4.0 / (2.0 * t_crit * se)

        def integrand(w: float) -> float:
            if w <= 0:
                return 0.0
            log_fw = (
                math.log(2.0)
                + 0.5 * df * math.log(0.5 * df)
                - math.lgamma(0.5 * df)
                + (df - 1.0) * math.log(w)
                - 0.5 * df * w * w
            )
            p = max(stats.norm.cdf(2.0 / se - t_crit * w) - stats.norm.cdf(-2.0 / se + t_crit * w), 0.0)
            return p * math.exp(log_fw)

        exact_val, _ = integrate.quad(integrand, 0.0, w_max, epsabs=1e-12, epsrel=1e-12)
        # df=1.0 is C^infinity in w-space (<1e-10 error); fractional df in (1, 2) has <2e-5 error (vs 6e-3 before)
        tol = 1e-8 if df == 1.0 else 1e-4
        assert math.isclose(gl_val, exact_val, abs_tol=tol)


def test_crossed_k1_precision_power_recovers_two_way_residual_df():
    """Crossed designs with K=1 and I>=2, R>=2 must use (I-1)*(R-1) residual df, not divide rep_var by I."""
    sites = {
        "Site A": SiteUncertainty("Site A", 100.0, VarianceComponent(0.1, 30.0), VarianceComponent(1.0, 30.0)),
        "Site B": SiteUncertainty("Site B", 100.0, VarianceComponent(0.45, 30.0), VarianceComponent(1.0, 30.0)),
        "Site C": SiteUncertainty("Site C", 100.0, VarianceComponent(0.1, 30.0), VarianceComponent(1.0, 30.0)),
    }
    shared = SharedUncertainty(item_sd=VarianceComponent(1.0, 20.0))
    d_k1 = DesignSpec(n_items=6, n_runs=6, n_reps=1, run_structure="crossed")

    # True IP_B / IP_A = sqrt(0.45^2 + 1) / sqrt(0.1^2 + 1) = 1.091 < 1.5 with 25 residual df!
    res2 = analyze_power(
        {"Site A": sites["Site A"], "Site B": sites["Site B"]},
        shared,
        EquivalenceCriteria(
            transfer_type="two_way",
            lower_margin=-5.0,
            upper_margin=5.0,
            include_precision_check=True,
            max_sd_ratio=1.5,
            use_assurance_power=False,
        ),
        d_k1,
    )
    res3 = analyze_power(
        sites,
        shared,
        EquivalenceCriteria(
            transfer_type="three_way",
            lower_margin=-5.0,
            upper_margin=5.0,
            include_precision_check=True,
            max_sd_ratio=1.5,
            use_assurance_power=False,
            n_mc_sims=1200,
        ),
        d_k1,
    )
    # Exact analytical F-test power at ratio=1.091, R_max=1.5, df_A=29.9, df_B=26.3 is ~0.50
    # (previously collapsed to 0.152 in 2-way and 0.027 in 3-way due to missing (I-1)(R-1) residual df)
    assert res2.precision_power is not None and res2.precision_power > 0.45
    assert res3.precision_power is not None and res3.precision_power > 0.35


def test_orthogonal_satterthwaite_df_for_site_by_item_interaction():
    """Paired design with run_sd=0 and si_sd>0 must yield df = I - 1 (exact item-difference MS)."""
    sites = _make_sites(2, run_sd=0.0, rep_sd=1.0, df=30.0)
    shared = SharedUncertainty(
        item_sd=VarianceComponent(2.0, 20.0),
        site_by_item_sd=VarianceComponent(0.1, 20.0),
    )
    des = DesignSpec(n_items=3, n_runs=1, n_reps=2, run_structure="crossed")
    _, df_eff, _ = compute_pairwise_se_and_df(sites["Site A"], sites["Site B"], shared, des)
    assert math.isclose(df_eff, 2.0, rel_tol=1e-6)


def test_df_fallback_and_three_way_continuity_and_combined_ip():
    """Regression tests for DF fallback, 3-way run_sd continuity, R=1 scale, and Combined IP."""
    # 1. Crossed paired I=4, R=3, K=1 with run_sd=0, si_sd=0 -> exact df_rep_A + df_rep_B = 6 + 6 = 12.0
    sites2 = _make_sites(2, run_sd=0.0, rep_sd=0.4, df=20.0)
    sh0 = SharedUncertainty(item_sd=VarianceComponent(2.0, 20.0), site_by_item_sd=VarianceComponent(0.0, 20.0))
    _, df_c, _ = compute_pairwise_se_and_df(
        sites2["Site A"], sites2["Site B"], sh0, DesignSpec(4, 3, 1, "crossed")
    )
    assert math.isclose(df_c, 12.0, rel_tol=1e-6)

    # 2. 3-way MC continuity at run_sd = 0.0 vs 0.001 (no discontinuous cliff!) & boundary <= 0.07
    s_zero = _make_sites(3, run_sd=0.0, rep_sd=1.0, df=20.0)
    s_tiny = _make_sites(3, run_sd=0.001, rep_sd=1.0, df=20.0)
    c_cont = EquivalenceCriteria(
        transfer_type="three_way", lower_margin=-2.5, upper_margin=2.5, use_assurance_power=False, n_mc_sims=1500
    )
    d_cont = DesignSpec(3, 2, 2, "crossed")
    r_zero = analyze_power(s_zero, sh0, c_cont, d_cont)
    r_tiny = analyze_power(s_tiny, sh0, c_cont, d_cont)
    assert abs(r_zero.conditional_power - r_tiny.conditional_power) < 0.05
    assert r_zero.boundary_false_equiv_rate is not None and r_zero.boundary_false_equiv_rate < 0.07

    # 3. 3-way single-run (R=1) with small prior df=3 must not double-count df/(df-2)
    s_r1 = _make_sites(3, run_sd=0.5, rep_sd=0.5, df=3.0)
    c_r1 = EquivalenceCriteria(
        transfer_type="three_way", lower_margin=-2.5, upper_margin=2.5, use_assurance_power=False, n_mc_sims=1200
    )
    r_r1 = analyze_power(s_r1, sh0, c_r1, DesignSpec(3, 1, 3, "crossed"))
    assert r_r1.conditional_power > 0.15

    # 4. Combined IP with ip_df=10 and 5% run share does not collapse Assurance Power via chi2_1
    frac = 0.05
    ip_sd, ip_df = 2.0, 10.0
    s_cip = {
        name: SiteUncertainty(
            site_name=name,
            mean=100.0,
            run_sd=VarianceComponent(ip_sd * math.sqrt(frac), max(ip_df * frac, 1.0), notes="Derived from IP (5% run share)"),
            rep_sd=VarianceComponent(ip_sd * math.sqrt(1 - frac), ip_df * (1 - frac), notes="Derived from IP (95% rep share)"),
            ip_df_override=ip_df,
        )
        for name in ["Site A", "Site B"]
    }
    r_cip = analyze_power(
        s_cip,
        sh0,
        EquivalenceCriteria(transfer_type="two_way", lower_margin=-3.0, upper_margin=3.0, use_assurance_power=True),
        DesignSpec(4, 3, 2, "crossed"),
    )
    assert r_cip.assurance_power > 0.80
