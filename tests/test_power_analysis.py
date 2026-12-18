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


def test_three_way_bayesian_lmm_power_properties():
    sites = _make_sites(3, run_sd=0.4, rep_sd=0.35, df=30.0)
    shared = SharedUncertainty(item_sd=VarianceComponent(sd=2.0, df=20.0))

    crit_ref = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-1.5,
        upper_margin=1.5,
        three_way_mode="vs_reference",
        rope_prob_threshold=0.95,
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

    # Single run (R=1) with run_sd > 0 and default weakly informative prior is hard-blocked;
    # with opted-in historical prior it controls false equivalence rate; R=2 -> R=3 is monotonic.
    d_r1 = DesignSpec(n_items=3, n_runs=1, n_reps=3)
    d_r2 = DesignSpec(n_items=3, n_runs=2, n_reps=3)
    d_r3 = DesignSpec(n_items=3, n_runs=3, n_reps=3)
    crit_3 = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-3.0,
        upper_margin=3.0,
        n_mc_sims=1000,
    )
    res_r1_blocked = analyze_power(sites, shared, crit_3, d_r1)
    assert res_r1_blocked.joint_power == 0.0
    assert any("Unidentifiable" in n for n in res_r1_blocked.notes)

    sites_opt_r1 = {
        k: SiteUncertainty(
            site_name=v.site_name,
            mean=v.mean,
            run_sd=v.run_sd,
            rep_sd=v.rep_sd,
            use_informative_run_prior=True,
        )
        for k, v in sites.items()
    }
    res_r1 = analyze_power(sites_opt_r1, shared, crit_3, d_r1)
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
            n_mc_sims=1200,
        ),
        d_k1,
    )
    # Exact MLS power at ratio=1.091, R_max=1.5, df_run=5, df_rep=25 is ~0.37
    # (properly calibrated under MLS; old uncalibrated/buggy without residual df was 0.152)
    assert res2.precision_power is not None and res2.precision_power > 0.30
    # Under default weakly informative Half-t(4) priors (both B & C vs A simultaneously), precision_power > 0.15;
    # with opted-in df=30 priors, it exceeds 0.35.
    assert res3.precision_power is not None and res3.precision_power > 0.15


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

    # 2. 2-way continuity at run_sd = 0.0 vs 1e-6 (no discontinuous cliff!) & boundary <= 0.06
    s2_zero = _make_sites(2, run_sd=0.0, rep_sd=0.5, df=20.0)
    s2_tiny = _make_sites(2, run_sd=1e-6, rep_sd=0.5, df=20.0)
    c2_cont = EquivalenceCriteria(
        transfer_type="two_way", lower_margin=-0.6, upper_margin=0.6, n_mc_sims=2000
    )
    d2_cont = DesignSpec(3, 2, 2, "crossed")
    r2_zero = analyze_power(s2_zero, sh0, c2_cont, d2_cont)
    r2_tiny = analyze_power(s2_tiny, sh0, c2_cont, d2_cont)
    assert abs(r2_zero.conditional_power - r2_tiny.conditional_power) < 0.02
    assert r2_zero.boundary_false_equiv_rate is not None and r2_zero.boundary_false_equiv_rate < 0.065

    # 3. 3-way single-run (R=1) with opted-in prior df=3 and positive run_sd
    s_r1 = {
        name: SiteUncertainty(
            site_name=name,
            mean=100.0,
            run_sd=VarianceComponent(0.5, 3.0),
            rep_sd=VarianceComponent(0.5, 20.0),
            use_informative_run_prior=True,
        )
        for name in ["Site A", "Site B", "Site C"]
    }
    c_r1 = EquivalenceCriteria(
        transfer_type="three_way", lower_margin=-2.5, upper_margin=2.5, n_mc_sims=1200
    )
    r_r1 = analyze_power(s_r1, sh0, c_r1, DesignSpec(3, 1, 3, "crossed"))
    assert r_r1.conditional_power > 0.15

    # 4. Combined IP with ip_df=10 and 5% run share works cleanly in 2-way planning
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
        EquivalenceCriteria(transfer_type="two_way", lower_margin=-3.0, upper_margin=3.0),
        DesignSpec(4, 3, 2, "crossed"),
    )
    assert r_cip.conditional_power > 0.80


def test_three_way_monotonicity_symmetry_and_guards():
    """Verify coherent 3-way monotonicity in R and K, all_pairwise symmetry, and R=1 precision guard."""
    sites = _make_sites(3, run_sd=0.5, rep_sd=0.5, df=12.0)
    shared = SharedUncertainty(item_sd=VarianceComponent(2.0, 20.0))

    # Strict monotonicity in R (1 -> 2 -> 4)
    c_mono = EquivalenceCriteria(transfer_type="three_way", lower_margin=-2.5, upper_margin=2.5, n_mc_sims=1200)
    p_r1 = analyze_power(sites, shared, c_mono, DesignSpec(3, 1, 2, "crossed")).conditional_power
    p_r2 = analyze_power(sites, shared, c_mono, DesignSpec(3, 2, 2, "crossed")).conditional_power
    p_r4 = analyze_power(sites, shared, c_mono, DesignSpec(3, 4, 2, "crossed")).conditional_power
    assert p_r1 == 0.0
    assert p_r1 <= p_r2 < p_r4
    assert p_r4 > 0.85

    # Monotonicity in K at R=3 (K=1 <= K=2 <= K=4 <= K=6)
    p_k1 = analyze_power(sites, shared, c_mono, DesignSpec(3, 3, 1, "crossed")).conditional_power
    p_k2 = analyze_power(sites, shared, c_mono, DesignSpec(3, 3, 2, "crossed")).conditional_power
    p_k4 = analyze_power(sites, shared, c_mono, DesignSpec(3, 3, 4, "crossed")).conditional_power
    p_k6 = analyze_power(sites, shared, c_mono, DesignSpec(3, 3, 6, "crossed")).conditional_power
    assert p_k1 <= p_k2 + 0.02
    assert p_k2 <= p_k4 + 0.02
    assert p_k4 <= p_k6 + 0.02

    # All-pairwise symmetry under symmetric site variances
    c_all = EquivalenceCriteria(
        transfer_type="three_way",
        three_way_mode="all_pairwise",
        lower_margin=-1.5,
        upper_margin=1.5,
        n_mc_sims=1500,
    )
    r_sym = analyze_power(sites, shared, c_all, DesignSpec(3, 4, 2, "crossed"))
    probs = list(r_sym.power_by_comparison.values())
    assert len(probs) == 3
    assert max(probs) - min(probs) < 0.04

    # 3-way precision check unidentifiable at crossed R=1 with run_sd > 0 (even when opted into mean prior)
    sites_opt = {
        k: SiteUncertainty(
            site_name=v.site_name,
            mean=v.mean,
            run_sd=v.run_sd,
            rep_sd=v.rep_sd,
            use_informative_run_prior=True,
        )
        for k, v in sites.items()
    }
    c_p1 = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-2.5,
        upper_margin=2.5,
        include_precision_check=True,
        max_sd_ratio=2.0,
        n_mc_sims=800,
    )
    r_p1 = analyze_power(sites_opt, shared, c_p1, DesignSpec(3, 1, 2, "crossed"))
    assert r_p1.conditional_power > 0.30
    assert r_p1.precision_power == 0.0
    assert r_p1.joint_power == 0.0


def test_two_way_guards_mls_type_i_and_nested_r1():
    """Verify 2-way I=1 guard, MLS precision Type I error at R=2, and nested R=1 exact df & guard."""
    sites2 = _make_sites(2, run_sd=0.5, rep_sd=0.4, df=20.0)

    # 1. I=1 with site_by_item_sd > 0 is unidentifiable
    sh_si = SharedUncertainty(item_sd=VarianceComponent(2.0, 20.0), site_by_item_sd=VarianceComponent(0.3, 20.0))
    r_i1 = analyze_power(
        sites2,
        sh_si,
        EquivalenceCriteria(transfer_type="two_way", lower_margin=-2.0, upper_margin=2.0),
        DesignSpec(1, 4, 2, "crossed"),
    )
    assert r_i1.conditional_power == 0.0
    assert r_i1.joint_power == 0.0

    # 2. MLS precision Type I error at R=2 under H0: sigma_B / sigma_A == max_sd_ratio
    sh0 = SharedUncertainty(item_sd=VarianceComponent(2.0, 20.0), site_by_item_sd=VarianceComponent(0.0, 20.0))
    sites_h0 = {
        "Site A": SiteUncertainty("Site A", 100.0, VarianceComponent(0.5, 20.0), VarianceComponent(0.5, 20.0)),
        "Site B": SiteUncertainty("Site B", 100.0, VarianceComponent(1.0, 20.0), VarianceComponent(1.0, 20.0)),
    }
    r_h0 = analyze_power(
        sites_h0,
        sh0,
        EquivalenceCriteria(
            transfer_type="two_way",
            lower_margin=-5.0,
            upper_margin=5.0,
            include_precision_check=True,
            max_sd_ratio=2.0,
            precision_alpha=0.05,
            n_mc_sims=3000,
        ),
        DesignSpec(3, 2, 2, "crossed"),
    )
    assert r_h0.precision_power is not None and r_h0.precision_power <= 0.06

    # 3. Nested R=1, I=6, K=2: contrast df == 5.0 (I - 1) and precision unidentifiable when run_sd > 0
    r_nest = analyze_power(
        sites2,
        sh0,
        EquivalenceCriteria(
            transfer_type="two_way",
            lower_margin=-2.0,
            upper_margin=2.0,
            include_precision_check=True,
            max_sd_ratio=1.5,
            n_mc_sims=1000,
        ),
        DesignSpec(6, 1, 2, "nested"),
    )
    assert math.isclose(r_nest.df_by_comparison["Site B vs Site A"], 5.0, rel_tol=1e-6)
    assert r_nest.precision_power == 0.0
    assert r_nest.conditional_power > 0.80


def test_nested_r1_boundary_type_i_and_three_way_hard_guards_and_snis_ess():
    """Verify nested R=1 2-way boundary Type I error, 3-way run_sd continuity, I=1/nested-R1 blocks, SNIS ESS, and MLS cap."""
    from src.power_analysis import (
        _simulate_three_way_bayesian_lmm_trials,
        compute_mls_precision_test,
        compute_mls_variance_ratio_ucb_sq,
    )

    # 1. Nested R=1, K=3 with run_sd=0: boundary false equivalence rate must be <= 0.055
    s_nest0 = _make_sites(2, run_sd=0.0, rep_sd=1.0, df=20.0)
    sh0 = SharedUncertainty(VarianceComponent(1.0, 20.0), VarianceComponent(0.0, 20.0))
    r_n0 = analyze_power(
        s_nest0,
        sh0,
        EquivalenceCriteria(transfer_type="two_way", lower_margin=-2.0, upper_margin=2.0, n_mc_sims=4000),
        DesignSpec(4, 1, 3, "nested"),
    )
    assert r_n0.boundary_false_equiv_rate is not None and r_n0.boundary_false_equiv_rate <= 0.055

    # 2. 3-way run_sd continuity & monotonicity (0.0 >= 0.001 >= 0.4, no cliff!)
    c3 = EquivalenceCriteria(transfer_type="three_way", lower_margin=-1.5, upper_margin=1.5, n_mc_sims=1000)
    p_000 = analyze_power(_make_sites(3, run_sd=0.0, rep_sd=0.4), sh0, c3, DesignSpec(3, 3, 2)).conditional_power
    p_001 = analyze_power(_make_sites(3, run_sd=0.001, rep_sd=0.4), sh0, c3, DesignSpec(3, 3, 2)).conditional_power
    p_400 = analyze_power(_make_sites(3, run_sd=0.4, rep_sd=0.4), sh0, c3, DesignSpec(3, 3, 2)).conditional_power
    assert abs(p_000 - p_001) < 0.04
    assert p_000 >= p_400

    # 3. 3-way I=1 with site_by_item_sd > 0 hard block
    sh_si = SharedUncertainty(VarianceComponent(1.0, 20.0), VarianceComponent(0.5, 20.0))
    r_3_i1 = analyze_power(_make_sites(3, run_sd=0.3, rep_sd=0.3), sh_si, c3, DesignSpec(1, 4, 2))
    assert r_3_i1.conditional_power == 0.0
    assert r_3_i1.joint_power == 0.0
    assert any("Unidentifiable" in n for n in r_3_i1.notes)

    # 4. 3-way nested R=1 precision block when run_sd > 0 or site_by_item_sd > 0
    c3_prec = EquivalenceCriteria(
        transfer_type="three_way", lower_margin=-2.5, upper_margin=2.5, include_precision_check=True, max_sd_ratio=2.0, n_mc_sims=800
    )
    r_3_nest_p = analyze_power(_make_sites(3, run_sd=0.4, rep_sd=0.3), sh0, c3_prec, DesignSpec(6, 1, 2, "nested"))
    assert r_3_nest_p.precision_power == 0.0
    assert r_3_nest_p.joint_power == 0.0

    # 5. SNIS ESS remains healthy (> 30) even when sigma / Delta = 0.005
    s_tiny = list(_make_sites(3, run_sd=0.0, rep_sd=0.01).values())
    _, _, _, _, med_ess = _simulate_three_way_bayesian_lmm_trials(
        s_tiny,
        sh0,
        EquivalenceCriteria(transfer_type="three_way", lower_margin=-2.0, upper_margin=2.0),
        DesignSpec(3, 4, 2),
        0.0,
        0.0,
        300,
        42,
    )
    assert med_ess > 30.0

    # 6. MLS UCB >= est^2 and p-value valid at df=2 up to alpha_cap
    num = [(0.9, 2.0), (0.1, 10.0)]
    den = [(0.9, 2.0), (0.1, 10.0)]
    ucb_sq_cap = float(compute_mls_variance_ratio_ucb_sq(num, den, alpha=0.34))
    assert ucb_sq_cap >= 1.0
    est, ucb, p_prec, passed = compute_mls_precision_test(num, den, max_sd_ratio=1.05, alpha=0.05)
    assert ucb >= est
    assert 0.0 <= p_prec <= 1.0 and not passed

    # 7. Asymmetric 3-way all_pairwise boundary evaluation completes and remains controlled
    c_asym = EquivalenceCriteria(
        transfer_type="three_way", three_way_mode="all_pairwise", lower_margin=-1.0, upper_margin=3.0, n_mc_sims=800
    )
    r_asym = analyze_power(_make_sites(3, run_sd=0.2, rep_sd=0.2), sh0, c_asym, DesignSpec(4, 4, 2))
    assert r_asym.boundary_false_equiv_rate is not None and r_asym.boundary_false_equiv_rate < 0.08


def test_three_way_snis_small_df_no_tail_truncation():
    """Small-df designs (I=1,R=2,K=1 and I=2,R=2,K=1) must preserve healthy ESS and not beat larger designs via tail truncation."""
    from src.data_ingestion import cv_to_log_sd, pct_margin_to_log_bounds
    from src.power_analysis import _simulate_three_way_bayesian_lmm_trials

    ip_log = cv_to_log_sd(0.02)
    run_log = ip_log * math.sqrt(0.5)
    rep_log = ip_log * math.sqrt(0.5)
    sites_nb = [
        SiteUncertainty("Ulm 1", 100.0, VarianceComponent(run_log), VarianceComponent(rep_log)),
        SiteUncertainty("Ulm 2", 100.0, VarianceComponent(run_log * 1.15), VarianceComponent(rep_log * 1.15)),
        SiteUncertainty("FN", 100.0, VarianceComponent(run_log * 1.15), VarianceComponent(rep_log * 1.15)),
    ]
    sh_nb = SharedUncertainty(VarianceComponent(cv_to_log_sd(0.05)), VarianceComponent(0.0))
    lo, hi = pct_margin_to_log_bounds(-20.0, 20.0, use_reciprocal_upper=True)
    crit_nb = EquivalenceCriteria(
        transfer_type="three_way",
        scale="relative_log",
        lower_margin=lo,
        upper_margin=hi,
        expected_bias_b=math.log(1.005),
        expected_bias_c=math.log(1.005),
        three_way_mode="vs_reference",
        n_mc_sims=800,
        random_seed=42,
    )

    pwr_121, _, _, _, ess_121 = _simulate_three_way_bayesian_lmm_trials(
        sites_nb, sh_nb, crit_nb, DesignSpec(1, 2, 1, "crossed"), crit_nb.expected_bias_b, crit_nb.expected_bias_c, 800, 42
    )
    pwr_121_4096, _, _, _, _ = _simulate_three_way_bayesian_lmm_trials(
        sites_nb, sh_nb, crit_nb, DesignSpec(1, 2, 1, "crossed"), crit_nb.expected_bias_b, crit_nb.expected_bias_c, 800, 42, q_draws=4096
    )
    pwr_221, _, _, _, ess_221 = _simulate_three_way_bayesian_lmm_trials(
        sites_nb, sh_nb, crit_nb, DesignSpec(2, 2, 1, "crossed"), crit_nb.expected_bias_b, crit_nb.expected_bias_c, 800, 42
    )
    pwr_323, _, _, _, ess_323 = _simulate_three_way_bayesian_lmm_trials(
        sites_nb, sh_nb, crit_nb, DesignSpec(3, 2, 3, "crossed"), crit_nb.expected_bias_b, crit_nb.expected_bias_c, 800, 42
    )
    assert ess_121 >= 150.0
    assert ess_221 >= 50.0
    assert ess_323 >= 50.0
    # q=512 must closely match q=4096 (no tail-truncation bias at small df)
    assert abs(pwr_121 - pwr_121_4096) < 0.03
    assert pwr_221 <= pwr_323 + 0.05


def test_three_way_precision_corner_cases():
    """Verify 3-way R=1,K=1 with si_sd>0 block, crossed R=1 opt-in prior block, and single_obs_per_run note suppression."""
    sh0 = SharedUncertainty(VarianceComponent(1.0, 20.0), VarianceComponent(0.0, 20.0))
    sh_si = SharedUncertainty(VarianceComponent(1.0, 20.0), VarianceComponent(1.0, 20.0))

    # 1. R=1, K=1, I=6 with run_sd=0 and si_sd=1.0 must block precision check (ratio biased toward 1.0 otherwise)
    s_si = _make_sites(3, run_sd=0.0, rep_sd=0.5)
    c_prec = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-3.0,
        upper_margin=3.0,
        include_precision_check=True,
        max_sd_ratio=1.5,
        n_mc_sims=600,
    )
    r_si = analyze_power(s_si, sh_si, c_prec, DesignSpec(6, 1, 1, "crossed"))
    assert r_si.precision_power == 0.0
    assert any("R=1, K=1" in n for n in r_si.notes)

    # 2. Crossed R=1 with run_sd=0.0 + opted-in prior_run_sd=0.4 must also block precision in both notes and simulation
    s_opt_zero = {
        "Site A": SiteUncertainty(
            "Site A", 100.0, VarianceComponent(0.0, 10.0), VarianceComponent(0.3, 20.0),
            use_informative_run_prior=True, prior_run_sd=0.4, prior_run_df=10.0,
        ),
        "Site B": SiteUncertainty("Site B", 100.0, VarianceComponent(0.0, 10.0), VarianceComponent(0.3, 20.0)),
        "Site C": SiteUncertainty("Site C", 100.0, VarianceComponent(0.0, 10.0), VarianceComponent(0.3, 20.0)),
    }
    r_opt0 = analyze_power(s_opt_zero, sh0, c_prec, DesignSpec(3, 1, 3, "crossed"))
    assert r_opt0.precision_power == 0.0

    # 3. single_obs_per_run (I=1, R=2, K=1) with opted-in Site B prior must NOT emit a spurious blocked warning
    s_i1_r2 = {
        "Site A": SiteUncertainty("Site A", 100.0, VarianceComponent(0.3, 10.0), VarianceComponent(0.3, 20.0)),
        "Site B": SiteUncertainty(
            "Site B", 100.0, VarianceComponent(0.3, 10.0), VarianceComponent(0.3, 20.0),
            use_informative_run_prior=True, prior_run_sd=0.3, prior_run_df=30.0,
        ),
        "Site C": SiteUncertainty("Site C", 100.0, VarianceComponent(0.3, 10.0), VarianceComponent(0.3, 20.0)),
    }
    r_i1_r2 = analyze_power(s_i1_r2, sh0, c_prec, DesignSpec(1, 2, 1, "crossed"))
    assert not any("Precision comparability blocked" in n for n in r_i1_r2.notes)


def test_shifted_tig_proposal_normalization_and_large_design_snis_ess():
    """Verify exact density normalization of _sample_shifted_tig_or_hst_mixture and healthy SNIS ESS without precision bias."""
    import numpy as np

    from src.power_analysis import (
        _half_student_t_logpdf_sd,
        _sample_shifted_tig_or_hst_mixture,
        _simulate_three_way_bayesian_lmm_trials,
    )

    # 1. Exact density normalization: E_q[p_target(v) / q(v | v_base)] == 1.0
    rng = np.random.default_rng(123)
    vs, lqs = _sample_shifted_tig_or_hst_mixture(
        rng=rng,
        ss=np.full(40, 20.0),
        df_eff=7.0,
        m_mult=18.0,
        v_base=np.full((40, 2048), 0.09),
        sc_loc=np.full(40, 0.4),
        sc_wide=np.full(40, 0.8),
        prior_scale=1.0,
    )
    lp_target = _half_student_t_logpdf_sd(np.sqrt(vs), 4.0, 1.0) - np.log(2.0 * np.sqrt(vs))
    z_est = float(np.mean(np.exp(lp_target - lqs)))
    assert math.isclose(z_est, 1.0, abs_tol=0.03)

    # 2. Moderate/large crossed and nested designs maintain med_ess >= 100 / 512 and unbiased precision power
    sites_pos = list(_make_sites(3, run_sd=0.4, rep_sd=0.3, df=20.0).values())
    sh_si = SharedUncertainty(VarianceComponent(1.0, 10.0), VarianceComponent(0.2, 10.0))
    crit = EquivalenceCriteria(
        transfer_type="three_way",
        lower_margin=-1.0,
        upper_margin=1.0,
        include_precision_check=True,
        max_sd_ratio=1.5,
        n_mc_sims=600,
        random_seed=42,
    )
    for design in (
        DesignSpec(6, 6, 3, "crossed"),
        DesignSpec(10, 8, 3, "crossed"),
        DesignSpec(12, 10, 4, "crossed"),
        DesignSpec(8, 4, 2, "nested"),
    ):
        pwr512, _, prec512, _, ess512 = _simulate_three_way_bayesian_lmm_trials(
            sites_pos, sh_si, crit, design, 0.0, 0.0, 600, 42, q_draws=512
        )
        assert ess512 >= 100.0
        if design.n_items >= 10:
            pwr4096, _, prec4096, _, _ = _simulate_three_way_bayesian_lmm_trials(
                sites_pos, sh_si, crit, design, 0.0, 0.0, 600, 42, q_draws=4096
            )
            assert abs(pwr512 - pwr4096) < 0.02
            assert prec512 is not None and prec4096 is not None
            assert abs(prec512 - prec4096) < 0.02

    # 3. Zero-variance boundary cases remain well-behaved with healthy ESS
    sites_zero = list(_make_sites(3, run_sd=0.0, rep_sd=0.3, df=20.0).values())
    sh_zero = SharedUncertainty(VarianceComponent(1.0, 10.0), VarianceComponent(0.0, 10.0))
    _, _, prec_z, _, ess_z = _simulate_three_way_bayesian_lmm_trials(
        sites_zero, sh_zero, crit, DesignSpec(6, 6, 3, "crossed"), 0.0, 0.0, 300, 42
    )
    assert prec_z is not None and prec_z > 0.80
    assert ess_z >= 50.0


def test_synthetic_df_and_confounded_runs_blocked_from_informative_prior_and_roundtrip():
    """Synthetic Combined-IP splits and confounded K=1 runs must never feed into 3-way InverseGamma priors."""
    from src.models import TransferPlan

    su_synth = SiteUncertainty(
        site_name="Site A",
        mean=100.0,
        run_sd=VarianceComponent(sd=0.5, df=7.5, df_is_synthetic=True),
        rep_sd=VarianceComponent(sd=0.5, df=7.5, df_is_synthetic=True),
        ip_df_override=15.0,
        use_informative_run_prior=True,
        prior_run_sd=0.5,
        prior_run_df=7.5,
    )
    assert su_synth.effective_run_prior() is None

    su_conf = SiteUncertainty(
        site_name="Site B",
        mean=100.0,
        run_sd=VarianceComponent(sd=0.4, df=10.0),
        rep_sd=VarianceComponent(sd=0.4, df=10.0),
        use_informative_run_prior=True,
        prior_run_sd=0.4,
        prior_run_df=10.0,
        run_rep_confounded=True,
    )
    assert su_conf.effective_run_prior() is None

    # 3-way crossed R=1 with synthetic Combined-IP split must be blocked as unidentifiable (power == 0.0)
    sites_r1 = {
        "Site A": su_synth,
        "Site B": SiteUncertainty("Site B", 100.0, VarianceComponent(0.5, 7.5, df_is_synthetic=True), VarianceComponent(0.5, 7.5, df_is_synthetic=True)),
        "Site C": SiteUncertainty("Site C", 100.0, VarianceComponent(0.5, 7.5, df_is_synthetic=True), VarianceComponent(0.5, 7.5, df_is_synthetic=True)),
    }
    sh0 = SharedUncertainty(VarianceComponent(1.0, 20.0), VarianceComponent(0.0, 20.0))
    crit = EquivalenceCriteria(transfer_type="three_way", lower_margin=-2.0, upper_margin=2.0)
    design_r1 = DesignSpec(3, 1, 2, "crossed")
    res_r1 = analyze_power(sites_r1, sh0, crit, design_r1)
    assert res_r1.conditional_power == 0.0
    assert any("Unidentifiable" in n for n in res_r1.notes)

    # JSON round-trip preserves df_is_synthetic=True
    plan = TransferPlan.create(
        title="Roundtrip",
        method_name="Assay",
        analyte_unit="%",
        transfer_type="three_way",
        sites=sites_r1,
        shared_uncertainty=sh0,
        criteria=crit,
        design=design_r1,
    )
    restored = TransferPlan.from_json(plan.to_json())
    assert restored.sites["Site A"].run_sd.df_is_synthetic is True
    assert restored.sites["Site A"].rep_sd.df_is_synthetic is True
    assert restored.sites["Site A"].effective_run_prior() is None


def test_three_way_physical_prior_fixes_r2_cliff_and_two_one_sided_parity():
    """Physical Half-t(7) prior decouples SD scale from Delta (fixing R=2 spike), and two_one_sided matches TOST parity."""
    from src.data_ingestion import cv_to_log_sd, pct_margin_to_log_bounds

    ip_log = cv_to_log_sd(0.02)

    def _sites(run_share: float) -> dict[str, SiteUncertainty]:
        r_ref = ip_log * math.sqrt(run_share)
        p_ref = ip_log * math.sqrt(1.0 - run_share)
        return {
            "Ulm 1": SiteUncertainty("Ulm 1", 100.0, VarianceComponent(r_ref, 20.0), VarianceComponent(p_ref, 20.0)),
            "Ulm 2": SiteUncertainty("Ulm 2", 100.0, VarianceComponent(r_ref * 1.15, 20.0), VarianceComponent(p_ref * 1.15, 20.0)),
            "FN": SiteUncertainty("FN", 100.0, VarianceComponent(r_ref * 1.15, 20.0), VarianceComponent(p_ref * 1.15, 20.0)),
        }

    sh = SharedUncertainty(VarianceComponent(cv_to_log_sd(0.05), 20.0), VarianceComponent(0.0, 20.0))
    bias = math.log(1.005)

    # 1. R=2, I=3, K=3 (50/50 split): ±10% and ±20% power are realistic (>0.70, >0.95) and boundary <= 0.05
    lo10, hi10 = pct_margin_to_log_bounds(-10.0, 10.0, use_reciprocal_upper=True)
    lo20, hi20 = pct_margin_to_log_bounds(-20.0, 20.0, use_reciprocal_upper=True)
    r_10 = analyze_power(
        _sites(0.5),
        sh,
        EquivalenceCriteria(
            transfer_type="three_way",
            scale="relative_log",
            lower_margin=lo10,
            upper_margin=hi10,
            expected_bias_b=bias,
            expected_bias_c=bias,
            n_mc_sims=800,
        ),
        DesignSpec(3, 2, 3, "crossed"),
    )
    r_20 = analyze_power(
        _sites(0.5),
        sh,
        EquivalenceCriteria(
            transfer_type="three_way",
            scale="relative_log",
            lower_margin=lo20,
            upper_margin=hi20,
            expected_bias_b=bias,
            expected_bias_c=bias,
            n_mc_sims=800,
        ),
        DesignSpec(3, 2, 3, "crossed"),
    )
    assert r_10.joint_power > 0.70
    assert r_10.boundary_false_equiv_rate is not None and r_10.boundary_false_equiv_rate <= 0.05
    assert r_20.joint_power > 0.95

    # 2. Pure repeatability (0% run SD), I=3, K=2, R=2 at ±8%: no R=2 spike (>0.85 power vs old ±41.7% cliff)
    lo8, hi8 = pct_margin_to_log_bounds(-8.0, 8.0, use_reciprocal_upper=True)
    r_rep = analyze_power(
        _sites(0.0),
        sh,
        EquivalenceCriteria(
            transfer_type="three_way",
            scale="relative_log",
            lower_margin=lo8,
            upper_margin=hi8,
            expected_bias_b=bias,
            expected_bias_c=bias,
            n_mc_sims=800,
        ),
        DesignSpec(3, 2, 2, "crossed"),
    )
    assert r_rep.joint_power > 0.85

    # 3. two_one_sided >= joint_rope power at small n, both <= 0.055 boundary rate
    s_abs = _make_sites(3, run_sd=0.4, rep_sd=0.3, df=20.0)
    sh_abs = SharedUncertainty(VarianceComponent(1.0, 10.0), VarianceComponent(0.2, 10.0))
    d_abs = DesignSpec(4, 4, 2, "crossed")
    r_tos = analyze_power(
        s_abs,
        sh_abs,
        EquivalenceCriteria(
            transfer_type="three_way",
            lower_margin=-1.0,
            upper_margin=1.0,
            bayesian_equivalence_rule="two_one_sided",
            n_mc_sims=800,
        ),
        d_abs,
    )
    r_jnt = analyze_power(
        s_abs,
        sh_abs,
        EquivalenceCriteria(
            transfer_type="three_way",
            lower_margin=-1.0,
            upper_margin=1.0,
            bayesian_equivalence_rule="joint_rope",
            n_mc_sims=800,
        ),
        d_abs,
    )
    assert r_tos.joint_power >= r_jnt.joint_power
    assert r_tos.boundary_false_equiv_rate is not None and r_tos.boundary_false_equiv_rate <= 0.055
    assert r_jnt.boundary_false_equiv_rate is not None and r_jnt.boundary_false_equiv_rate <= 0.055
