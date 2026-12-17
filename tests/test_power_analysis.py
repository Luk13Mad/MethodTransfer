"""Unit tests for 2-way TOST and 3-way Bayesian LMM power analysis."""

from __future__ import annotations

import math

import pytest

from src.models import (
    DesignSpec,
    EquivalenceCriteria,
    SharedUncertainty,
    SiteDesignSpec,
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


def test_paired_cancels_item_sd_whereas_unpaired_includes_it():
    sites = _make_sites(2, run_sd=0.0, rep_sd=0.5)
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=5.0, df=20.0))

    d_paired = DesignSpec(n_items=4, n_runs=2, n_reps=2, pairing="paired")
    d_unpaired = DesignSpec(n_items=4, n_runs=2, n_reps=2, pairing="unpaired")

    se_paired, _, _ = compute_pairwise_se_and_df(sites["Site A"], sites["Site B"], shared, d_paired)
    se_unpaired, _, _ = compute_pairwise_se_and_df(sites["Site A"], sites["Site B"], shared, d_unpaired)

    # Paired SE should depend only on rep_sd (0.5): sqrt(2 * 0.25 / 16) = 0.1768
    assert math.isclose(se_paired, math.sqrt(2.0 * 0.25 / 16.0), rel_tol=1e-6)
    # Unpaired SE includes 2 * 25 / 4 = 12.5 -> much larger!
    assert se_unpaired > 3.5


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
    design = DesignSpec(n_items=4, n_runs=4, n_reps=2, pairing="paired")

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

    d_small = DesignSpec(n_items=3, n_runs=2, n_reps=2, pairing="paired")
    d_large = DesignSpec(n_items=5, n_runs=5, n_reps=2, pairing="paired")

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
    base = DesignSpec(pairing="paired", run_structure="crossed")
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


def test_unbalanced_two_way_exact_gls_limits():
    sites = _make_sites(2, run_sd=0.0, rep_sd=1.0, df=30.0)
    # Site A: 6 items x 1 run x 2 reps (d_A = 0.5)
    # Site B: 3 items x 1 run x 1 rep  (d_B = 1.0)
    unbal = DesignSpec(
        pairing="paired",
        run_structure="crossed",
        unbalanced=True,
        site_designs={
            "Site A": SiteDesignSpec(n_items=6, n_runs=1, n_reps=2),
            "Site B": SiteDesignSpec(n_items=3, n_runs=1, n_reps=1),
        },
    )

    # Limit 1: item_sd = 0 -> exact independent variance d_A/6 + d_B/3 = 0.5/6 + 1.0/3
    sh_zero = SharedUncertainty(item_sd=VarianceComponent(sd=0.0, df=20.0))
    se_zero, _, _ = compute_pairwise_se_and_df(sites["Site A"], sites["Site B"], sh_zero, unbal)
    expected_zero = math.sqrt(0.5 / 6.0 + 1.0 / 3.0)
    assert math.isclose(se_zero, expected_zero, rel_tol=1e-6)

    # Limit 2: huge item_sd -> unpaired extra lots at Site A carry ~0 weight, approaches (d_A + d_B)/3
    sh_huge = SharedUncertainty(item_sd=VarianceComponent(sd=1000.0, df=20.0))
    se_huge, _, _ = compute_pairwise_se_and_df(sites["Site A"], sites["Site B"], sh_huge, unbal)
    expected_huge = math.sqrt((0.5 + 1.0) / 3.0)
    assert math.isclose(se_huge, expected_huge, rel_tol=1e-4)

    # Intermediate item_sd lies strictly between the two limits
    sh_mid = SharedUncertainty(item_sd=VarianceComponent(sd=1.0, df=20.0))
    se_mid, _, _ = compute_pairwise_se_and_df(sites["Site A"], sites["Site B"], sh_mid, unbal)
    assert se_zero < se_mid < se_huge


def test_unbalanced_three_way_partial_overlap_and_receiving_search():
    sites = _make_sites(3, run_sd=0.35, rep_sd=0.45, df=25.0)
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=1.5, df=20.0))
    criteria = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-1.5,
        upper_margin=1.5,
        three_way_mode="all_pairwise",
        use_assurance_power=True,
        include_precision_check=True,
        max_sd_ratio=1.6,
        n_mc_sims=1000,
    )
    # Site A: high capacity, Site B: medium capacity, Site C: lower capacity (fewer items & runs)
    design_unbal = DesignSpec(
        pairing="paired",
        run_structure="crossed",
        unbalanced=True,
        site_designs={
            "Site A": SiteDesignSpec(n_items=6, n_runs=5, n_reps=3),
            "Site B": SiteDesignSpec(n_items=5, n_runs=4, n_reps=2),
            "Site C": SiteDesignSpec(n_items=3, n_runs=2, n_reps=1),
        },
    )
    res = analyze_power(sites, shared, criteria, design_unbal)
    assert 0.0 <= res.joint_power <= 1.0
    assert res.precision_power is not None
    # Site B vs Site A (more items, runs, reps) should have smaller SE than Site C vs Site A
    assert res.se_by_comparison["Site B vs Site A"] < res.se_by_comparison["Site C vs Site A"]
    assert res.power_by_comparison["Site B vs Site A"] > res.power_by_comparison["Site C vs Site A"]

    # Receiving-only grid search fixes Site A at 6x5x3 = 90 obs
    grid = search_candidate_designs(
        sites=sites,
        shared=shared,
        criteria=EquivalenceCriteria(
            transfer_type="two_way",
            lower_margin=-1.5,
            upper_margin=1.5,
            target_power=0.80,
            use_assurance_power=False,
        ),
        base_design=design_unbal,
        item_range=[2, 4],
        run_range=[2, 4],
        rep_range=[1, 2],
        optimize_scope="receiving_only",
    )
    assert (grid["optimize_scope"] == "receiving_only").all()
    # total_obs must equal 90 (Site A fixed) + obs_per_site (Site B)
    assert (grid["total_obs"] == 90 + grid["obs_per_site"]).all()


def test_variance_budget_shares_exact_and_sum_to_100():
    sites = _make_sites(2, run_sd=0.6, rep_sd=0.4, df=20.0)
    shared = SharedUncertainty(
        item_sd=VarianceComponent(sd=2.0, df=15.0),
        site_by_item_sd=VarianceComponent(sd=0.3, df=15.0),
    )
    criteria = EquivalenceCriteria(transfer_type="two_way", lower_margin=-2.0, upper_margin=2.0)

    # 1. Fully paired: Across-Item share must be 0%, others sum to 100%
    d_paired = DesignSpec(n_items=4, n_runs=2, n_reps=2, pairing="paired", run_structure="crossed")
    b_paired = compute_contrast_variance_budget(sites, shared, criteria, d_paired)
    row = b_paired.iloc[0]
    assert math.isclose(row["Across-Item (%)"], 0.0, abs_tol=1e-4)
    total_pct = row["Between-Run (%)"] + row["Repeatability (%)"] + row["Site × Item (%)"] + row["Across-Item (%)"]
    assert math.isclose(total_pct, 100.0, abs_tol=1e-4)
    # Between-Run variance = 2 * 0.36 / 2 = 0.36; Site x Item = 2 * 0.09 / 4 = 0.045; Rep = 2 * 0.16 / 16 = 0.02
    assert math.isclose(row["Total Var"], 0.36 + 0.045 + 0.02, rel_tol=1e-5)

    # 2. Unpaired: Across-Item dominates
    d_unpaired = DesignSpec(n_items=4, n_runs=2, n_reps=2, pairing="unpaired", run_structure="crossed")
    b_unpaired = compute_contrast_variance_budget(sites, shared, criteria, d_unpaired)
    assert b_unpaired.iloc[0]["Across-Item (%)"] > 75.0

    # 3. Partially overlapping unbalanced paired: shares still sum to 100%
    d_partial = DesignSpec(
        pairing="paired",
        run_structure="crossed",
        unbalanced=True,
        site_designs={
            "Site A": SiteDesignSpec(n_items=6, n_runs=3, n_reps=2),
            "Site B": SiteDesignSpec(n_items=3, n_runs=2, n_reps=1),
        },
    )
    b_partial = compute_contrast_variance_budget(sites, shared, criteria, d_partial)
    rp = b_partial.iloc[0]
    assert math.isclose(
        rp["Between-Run (%)"] + rp["Repeatability (%)"] + rp["Site × Item (%)"] + rp["Across-Item (%)"],
        100.0,
        abs_tol=1e-4,
    )


def test_unidentifiable_single_obs_and_single_run_calibration():
    sites = _make_sites(3, run_sd=0.6, rep_sd=0.4, df=20.0)
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=1.5, df=15.0))
    d_111 = DesignSpec(n_items=1, n_runs=1, n_reps=1, pairing="paired")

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

    # Single run (R=1) with run_sd > 0 must NOT inflate false equivalence rate
    # and must NOT outperform R=2 (monotonicity in runs when run_sd > 0)
    d_r1 = DesignSpec(n_items=3, n_runs=1, n_reps=3, pairing="paired")
    d_r2 = DesignSpec(n_items=3, n_runs=2, n_reps=3, pairing="paired")
    crit_3 = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-3.0,
        upper_margin=3.0,
        use_assurance_power=False,
        n_mc_sims=1000,
    )
    res_r1 = analyze_power(sites, shared, crit_3, d_r1)
    res_r2 = analyze_power(sites, shared, crit_3, d_r2)
    assert res_r1.boundary_false_equiv_rate is not None
    assert res_r1.boundary_false_equiv_rate < 0.10
    assert res_r2.joint_power >= res_r1.joint_power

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
    d_k1 = DesignSpec(n_items=6, n_runs=6, n_reps=1, pairing="paired", run_structure="crossed")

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
    des = DesignSpec(n_items=3, n_runs=1, n_reps=2, pairing="paired", run_structure="crossed")
    _, df_eff, _ = compute_pairwise_se_and_df(sites["Site A"], sites["Site B"], shared, des)
    assert math.isclose(df_eff, 2.0, rel_tol=1e-6)
