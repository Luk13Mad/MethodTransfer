"""Plotly interactive visualization builders for Method Transfer Planning & Evaluation.

ARCHITECTURAL ROLE (Pure Visualization Layer — ZERO Streamlit imports):
- Single Source of Truth for every chart rendered in `app.py` across Tabs 1, 2, and 4.
- Every function accepts domain dataclasses / DataFrames and returns a `plotly.graph_objects.Figure`.
- Do NOT put `st.plotly_chart()` or UI state inside this file; keep figures pure and unit-testable.
- All scale display conversions (`relative_log` -> `%` or `%CV`) happen via `_to_display_diff`
  and `src.data_ingestion.log_sd_to_cv`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from src.data_ingestion import log_sd_to_cv
from src.evaluation.interface import EvaluationResult
from src.models import (
    EquivalenceCriteria,
    PowerResult,
    SharedUncertainty,
    SiteUncertainty,
)


def plot_variance_breakdown(
    sites: dict[str, SiteUncertainty],
    shared: SharedUncertainty,
    scale: str,
) -> go.Figure:
    """Stacked bar chart showing variance contributions (Run, Repeatability, Item, Site×Item)."""
    labels = list(sites.keys()) + ["Across-Item", "Site × Item"]
    is_log = scale == "relative_log"

    def _to_display(sd: float) -> float:
        return log_sd_to_cv(sd) * 100.0 if is_log else sd

    run_vals = [_to_display(sites[s].run_sd.sd) for s in sites] + [0.0, 0.0]
    rep_vals = [_to_display(sites[s].rep_sd.sd) for s in sites] + [0.0, 0.0]
    shared_vals = [0.0] * len(sites) + [
        _to_display(shared.item_sd.sd),
        _to_display(shared.site_by_item_sd.sd),
    ]

    y_title = "%CV (approx. from log SD)" if is_log else "Standard Deviation (SD)"

    fig = go.Figure()
    fig.add_trace(
        go.Bar(name="Between-Run SD", x=labels, y=run_vals, marker_color="#2E86AB")
    )
    fig.add_trace(
        go.Bar(name="Within-Run Repeatability SD", x=labels, y=rep_vals, marker_color="#48BFE3")
    )
    fig.add_trace(
        go.Bar(name="Shared / Item SD", x=labels, y=shared_vals, marker_color="#F18F01")
    )

    fig.update_layout(
        barmode="group",
        title="Uncertainty Components Overview",
        yaxis_title=y_title,
        xaxis_title="Site / Variance Source",
        height=360,
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_power_curve_vs_bias(
    curve_df: pd.DataFrame,
    criteria: EquivalenceCriteria,
    analyte_unit: str = "",
) -> go.Figure:
    """Operating characteristic curve: Power vs true site bias with equivalence margins shaded."""
    is_log = criteria.scale == "relative_log"

    if is_log:
        x_vals = (np.exp(curve_df["true_bias"].to_numpy()) - 1.0) * 100.0
        lo_x = (math.exp(criteria.lower_margin) - 1.0) * 100.0
        hi_x = (math.exp(criteria.upper_margin) - 1.0) * 100.0
        cur_bias = (math.exp(criteria.expected_bias_b) - 1.0) * 100.0
        x_title = "True Relative Difference (%)"
    else:
        x_vals = curve_df["true_bias"].to_numpy()
        lo_x = criteria.lower_margin
        hi_x = criteria.upper_margin
        cur_bias = criteria.expected_bias_b
        unit_suffix = f" ({analyte_unit})" if analyte_unit else ""
        x_title = f"True Site Mean Difference{unit_suffix}"

    fig = go.Figure()

    # Shaded equivalence zone
    fig.add_vrect(
        x0=lo_x,
        x1=hi_x,
        fillcolor="rgba(46, 134, 171, 0.10)",
        line_width=0,
        annotation_text="Equivalence Region",
        annotation_position="top left",
    )

    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=curve_df["conditional_power"] * 100.0,
            mode="lines+markers",
            name="Conditional Power (point SDs)",
            line=dict(color="#2E86AB", width=2.5),
        )
    )
    if criteria.use_assurance_power:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=curve_df["assurance_power"] * 100.0,
                mode="lines+markers",
                name="Assurance Power (with prior df)",
                line=dict(color="#F18F01", width=2.5, dash="dash"),
            )
        )
    if criteria.include_precision_check:
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=curve_df["joint_power"] * 100.0,
                mode="lines",
                name="Joint Power (Mean + Precision)",
                line=dict(color="#2A9D8F", width=2.5, dash="dot"),
            )
        )

    fig.add_hline(
        y=criteria.target_power * 100.0,
        line_dash="dot",
        line_color="#E63946",
        annotation_text=f"Target {criteria.target_power:.0%}",
        annotation_position="top right",
    )
    fig.add_vline(x=lo_x, line_dash="dash", line_color="#6C757D")
    fig.add_vline(x=hi_x, line_dash="dash", line_color="#6C757D")
    fig.add_vline(
        x=cur_bias,
        line_dash="dot",
        line_color="#1D3557",
        annotation_text="Assumed Bias",
        annotation_position="bottom right",
    )

    fig.update_layout(
        title="Operating Characteristic Curve (Power vs. True Site Bias)",
        xaxis_title=x_title,
        yaxis_title="Power (%)",
        yaxis=dict(range=[0, 105]),
        height=400,
        margin=dict(l=40, r=20, t=55, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig


def plot_design_grid_heatmap(
    grid_df: pd.DataFrame,
    fixed_reps: int,
    target_power: float,
) -> go.Figure:
    """Heatmap of Joint Power across (n_items × n_runs) for a chosen replicate count."""
    sub = grid_df.loc[grid_df["n_reps"] == fixed_reps].copy()
    if sub.empty:
        return go.Figure()

    piv_pwr = sub.pivot(index="n_runs", columns="n_items", values="joint_power") * 100.0
    piv_obs = sub.pivot(index="n_runs", columns="n_items", values="total_obs")

    text_mat = [
        [
            f"{piv_pwr.iloc[r, c]:.1f}%<br>(N={int(piv_obs.iloc[r, c])})"
            for c in range(piv_pwr.shape[1])
        ]
        for r in range(piv_pwr.shape[0])
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=piv_pwr.values,
            x=[f"{i} items" for i in piv_pwr.columns],
            y=[f"{r} runs" for r in piv_pwr.index],
            text=text_mat,
            texttemplate="%{text}",
            colorscale="YlGnBu",
            zmin=0,
            zmax=100,
            colorbar=dict(title="Power (%)"),
        )
    )
    fig.update_layout(
        title=f"Joint Power Heatmap (Replicates per Item-Run = {fixed_reps}, Target = {target_power:.0%})",
        xaxis_title="Number of Items / Lots per Site",
        yaxis_title="Number of Runs / Analysts",
        height=380,
        margin=dict(l=50, r=20, t=55, b=45),
    )
    return fig


def plot_comparison_power_bars(power_result: PowerResult, target_power: float) -> go.Figure:
    """Bar chart comparing power across each pairwise site contrast and overall joint power."""
    labels = list(power_result.power_by_comparison.keys())
    values = [v * 100.0 for v in power_result.power_by_comparison.values()]
    colors = ["#2E86AB"] * len(labels)

    if power_result.precision_power is not None:
        labels.append("Precision Check")
        values.append(power_result.precision_power * 100.0)
        colors.append("#48BFE3")

    if len(labels) > 1:
        labels.append("Overall Joint Pass")
        values.append(power_result.joint_power * 100.0)
        colors.append("#2A9D8F")

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        )
    )
    fig.add_hline(
        y=target_power * 100.0,
        line_dash="dot",
        line_color="#E63946",
        annotation_text=f"Target {target_power:.0%}",
    )
    fig.update_layout(
        title="Power Breakdown by Acceptance Criterion",
        yaxis_title="Power (%)",
        yaxis=dict(range=[0, 112]),
        height=340,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def _to_display_diff(val: float, scale: str) -> float:
    return (math.exp(val) - 1.0) * 100.0 if scale == "relative_log" else val


def plot_equivalence_forest(result: EvaluationResult, analyte_unit: str = "") -> go.Figure:
    """Forest plot showing site contrast estimates & CI/HDI against the equivalence / ROPE zone."""
    is_log = result.scale == "relative_log"
    comps = result.comparisons
    if not comps:
        return go.Figure()

    lo_eq = _to_display_diff(comps[0].equivalence_lower, result.scale)
    hi_eq = _to_display_diff(comps[0].equivalence_upper, result.scale)

    fig = go.Figure()
    fig.add_vrect(
        x0=lo_eq,
        x1=hi_eq,
        fillcolor="rgba(42, 157, 143, 0.14)",
        line_width=0,
        annotation_text="Equivalence / ROPE",
        annotation_position="top left",
    )
    fig.add_vline(x=lo_eq, line_dash="dash", line_color="#2A9D8F")
    fig.add_vline(x=hi_eq, line_dash="dash", line_color="#2A9D8F")
    fig.add_vline(x=0.0, line_dash="dot", line_color="#6C757D")

    interval_lbl = (
        f"{result.diagnostics.get('confidence_level', '90%')} CI"
        if "TOST" in result.method
        else f"{result.diagnostics.get('hdi_prob', '95%')} HDI"
    )

    for comp in comps:
        est = _to_display_diff(comp.estimate, result.scale)
        lo = _to_display_diff(comp.lower_bound, result.scale)
        hi = _to_display_diff(comp.upper_bound, result.scale)
        color = "#2A9D8F" if comp.passed_mean else "#E63946"
        status_tag = "PASS" if comp.passed_mean else "FAIL"
        metric_txt = (
            f"p={comp.p_value_or_rope_prob:.4g}"
            if "TOST" in result.method
            else f"P(ROPE)={comp.p_value_or_rope_prob:.1%}"
        )

        fig.add_trace(
            go.Scatter(
                x=[est],
                y=[comp.comparison],
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[hi - est],
                    arrayminus=[est - lo],
                    thickness=3,
                    width=8,
                    color=color,
                ),
                mode="markers+text",
                marker=dict(size=12, color=color, symbol="diamond"),
                text=[f"  {status_tag} ({metric_txt})"],
                textposition="top center",
                name=f"{comp.comparison} ({status_tag})",
                hovertemplate=(
                    f"<b>{comp.comparison}</b><br>"
                    f"Estimate: {est:+.3f}<br>"
                    f"{interval_lbl}: [{lo:+.3f}, {hi:+.3f}]<br>"
                    f"{metric_txt}<extra></extra>"
                ),
            )
        )

    unit_suffix = f" ({analyte_unit})" if (analyte_unit and not is_log) else ""
    x_title = (
        "Relative Difference (%)" if is_log else f"Site Mean Difference{unit_suffix}"
    )

    fig.update_layout(
        title=f"Equivalence Assessment — Point Estimates & {interval_lbl}",
        xaxis_title=x_title,
        yaxis_title="",
        height=max(260, 120 + 75 * len(comps)),
        showlegend=False,
        margin=dict(l=40, r=30, t=55, b=45),
    )
    return fig


def plot_observed_item_profiles(
    df: pd.DataFrame,
    site_names: list[str],
    analyte_unit: str = "",
) -> go.Figure:
    """Observed measurements plotted by item and site (individual points + item-site mean lines)."""
    palette = ["#2E86AB", "#F18F01", "#2A9D8F", "#9B5DE5"]
    fig = go.Figure()

    work = df.copy()
    work["observed_value"] = pd.to_numeric(work["observed_value"], errors="coerce")
    work = work.dropna(subset=["observed_value"])
    work["site"] = work["site"].astype(str).str.strip()
    work["item_id"] = work["item_id"].astype(str).str.strip()
    item_order = sorted(work["item_id"].unique().tolist())

    for idx, sname in enumerate(site_names):
        sub = work.loc[work["site"].str.lower() == sname.strip().lower()]
        if sub.empty:
            continue
        color = palette[idx % len(palette)]
        # Individual replicates
        fig.add_trace(
            go.Scatter(
                x=sub["item_id"],
                y=sub["observed_value"],
                mode="markers",
                name=f"{sname} (obs)",
                marker=dict(color=color, size=7, opacity=0.55),
                legendgroup=sname,
                showlegend=False,
            )
        )
        # Item-level means connected across items
        means = sub.groupby("item_id")["observed_value"].mean().reindex(item_order).dropna()
        fig.add_trace(
            go.Scatter(
                x=means.index.tolist(),
                y=means.values.tolist(),
                mode="lines+markers",
                name=f"{sname} (mean)",
                line=dict(color=color, width=2.5),
                marker=dict(color=color, size=9, symbol="circle-open", line=dict(width=2)),
                legendgroup=sname,
            )
        )

    y_title = f"Observed Value ({analyte_unit})" if analyte_unit else "Observed Value"
    fig.update_layout(
        title="Observed Measurements by Item & Site",
        xaxis_title="Item / Lot",
        yaxis_title=y_title,
        height=380,
        margin=dict(l=45, r=20, t=50, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_bayesian_posteriors(result: EvaluationResult, analyte_unit: str = "") -> go.Figure:
    """Posterior density histograms with shaded ROPE and HDI bounds for each 3-way contrast."""
    comps = result.comparisons
    if not comps or not result.posterior_draws:
        return go.Figure()

    is_log = result.scale == "relative_log"
    n_c = len(comps)
    fig = make_subplots(
        rows=1,
        cols=n_c,
        subplot_titles=[
            f"{c.comparison} · P(ROPE)={c.p_value_or_rope_prob:.1%}" for c in comps
        ],
    )

    for col_idx, comp in enumerate(comps, start=1):
        raw_draws = np.asarray(result.posterior_draws.get(comp.comparison, []), dtype=float)
        if len(raw_draws) == 0:
            continue
        vals = (np.exp(raw_draws) - 1.0) * 100.0 if is_log else raw_draws
        lo_eq = _to_display_diff(comp.equivalence_lower, result.scale)
        hi_eq = _to_display_diff(comp.equivalence_upper, result.scale)
        lo_hdi = _to_display_diff(comp.lower_bound, result.scale)
        hi_hdi = _to_display_diff(comp.upper_bound, result.scale)
        est = _to_display_diff(comp.estimate, result.scale)
        bar_color = "#2A9D8F" if comp.passed_mean else "#E63946"

        fig.add_vrect(
            x0=lo_eq,
            x1=hi_eq,
            fillcolor="rgba(42, 157, 143, 0.14)",
            line_width=0,
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Histogram(
                x=vals,
                nbinsx=45,
                histnorm="probability density",
                marker_color=bar_color,
                opacity=0.65,
                name=comp.comparison,
                showlegend=False,
            ),
            row=1,
            col=col_idx,
        )
        fig.add_vline(x=lo_eq, line_dash="dash", line_color="#2A9D8F", row=1, col=col_idx)
        fig.add_vline(x=hi_eq, line_dash="dash", line_color="#2A9D8F", row=1, col=col_idx)
        fig.add_vline(x=est, line_color="#1D3557", line_width=2, row=1, col=col_idx)
        fig.add_vline(x=lo_hdi, line_dash="dot", line_color="#1D3557", row=1, col=col_idx)
        fig.add_vline(x=hi_hdi, line_dash="dot", line_color="#1D3557", row=1, col=col_idx)

    x_title = "Relative Difference (%)" if is_log else f"Difference ({analyte_unit or 'units'})"
    fig.update_xaxes(title_text=x_title)
    fig.update_yaxes(title_text="Density", col=1)
    fig.update_layout(
        title="Posterior Distributions with ROPE (dashed) & 95% HDI (dotted)",
        height=360,
        margin=dict(l=40, r=20, t=60, b=45),
    )
    return fig


def plot_mcmc_traces(result: EvaluationResult) -> go.Figure:
    """Multi-chain MCMC trace plots for convergence inspection."""
    chains_map = result.posterior_chains
    if not chains_map:
        return go.Figure()

    names = list(chains_map.keys())
    fig = make_subplots(rows=len(names), cols=1, subplot_titles=names, shared_xaxes=True)
    chain_colors = ["#2E86AB", "#F18F01", "#2A9D8F", "#9B5DE5", "#E63946"]

    for r_idx, name in enumerate(names, start=1):
        chains = chains_map[name]
        for c_idx, ch in enumerate(chains):
            # Subsample slightly if huge so browser stays snappy
            step = max(len(ch) // 500, 1)
            y_sub = ch[::step]
            x_sub = list(range(0, len(ch), step))
            fig.add_trace(
                go.Scatter(
                    x=x_sub,
                    y=y_sub,
                    mode="lines",
                    line=dict(width=1.0, color=chain_colors[c_idx % len(chain_colors)]),
                    opacity=0.75,
                    name=f"Chain {c_idx + 1}",
                    showlegend=(r_idx == 1),
                ),
                row=r_idx,
                col=1,
            )

    fig.update_xaxes(title_text="Post-Warmup Iteration", row=len(names), col=1)
    fig.update_layout(
        title="MCMC Chain Trace Diagnostics",
        height=max(280, 150 * len(names)),
        margin=dict(l=45, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_residual_diagnostics(result: EvaluationResult) -> go.Figure:
    """Side-by-side Residuals vs Fitted and Normal Q-Q diagnostic plots."""
    resid = np.asarray(result.residuals, dtype=float)
    fitted = np.asarray(result.fitted_values, dtype=float)
    if len(resid) < 3:
        return go.Figure()

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Conditional Residuals vs. Fitted", "Normal Q-Q Plot of Residuals"],
    )

    fig.add_trace(
        go.Scatter(
            x=fitted,
            y=resid,
            mode="markers",
            marker=dict(color="#2E86AB", size=7, opacity=0.75),
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#6C757D", row=1, col=1)

    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    fig.add_trace(
        go.Scatter(
            x=osm,
            y=osr,
            mode="markers",
            marker=dict(color="#F18F01", size=7, opacity=0.75),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    line_x = np.array([osm[0], osm[-1]])
    fig.add_trace(
        go.Scatter(
            x=line_x,
            y=intercept + slope * line_x,
            mode="lines",
            line=dict(color="#E63946", dash="dash"),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="Fitted Value (analysis scale)", row=1, col=1)
    fig.update_yaxes(title_text="Residual", row=1, col=1)
    fig.update_xaxes(title_text="Theoretical Normal Quantiles", row=1, col=2)
    fig.update_yaxes(title_text="Ordered Residuals", row=1, col=2)
    fig.update_layout(
        title="Model Residual Diagnostics",
        height=350,
        margin=dict(l=45, r=20, t=55, b=45),
    )
    return fig


def plot_variance_budget(budget_df: pd.DataFrame) -> go.Figure:
    """Horizontal 100% stacked bar showing exact share of Var(delta_hat) by source."""
    if budget_df.empty:
        return go.Figure()

    comps = budget_df["Comparison"].tolist()
    series = [
        ("Between-Run (%)", "Between-Run", "#2E86AB"),
        ("Repeatability (%)", "Repeatability", "#48BFE3"),
        ("Site × Item (%)", "Site × Item", "#F18F01"),
        ("Across-Item (%)", "Across-Item", "#E63946"),
    ]
    fig = go.Figure()
    for col, label, color in series:
        vals = budget_df[col].to_numpy(dtype=float)
        if np.all(vals < 0.05):
            continue
        fig.add_trace(
            go.Bar(
                name=label,
                y=comps,
                x=vals,
                orientation="h",
                marker_color=color,
                text=[f"{v:.1f}%" if v >= 6.0 else "" for v in vals],
                textposition="inside",
                hovertemplate=f"<b>%{{y}}</b><br>{label}: %{{x:.1f}}% of Var(δ̂)<extra></extra>",
            )
        )

    fig.update_layout(
        barmode="stack",
        title="Planned Contrast Variance Budget (% of Var(δ̂) by Source)",
        xaxis_title="Share of Contrast Variance (%)",
        xaxis=dict(range=[0, 100]),
        yaxis_title="",
        height=max(220, 120 + 55 * len(comps)),
        margin=dict(l=40, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_posterior_predictive_checks(result: EvaluationResult) -> go.Figure:
    """Two-panel Posterior Predictive Check: overall y distribution & per-site SD intervals."""
    ppc = result.diagnostics.get("ppc")
    if not ppc:
        return go.Figure()

    y_obs = np.asarray(ppc["y_obs"], dtype=float)
    y_rep_draws = np.asarray(ppc["y_rep_sample_draws"], dtype=float)  # (K, N)
    site_stats = ppc["site_stats"]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "PPC: Observed vs. Posterior Predictive Density",
            "PPC: Observed Site SDs vs. 90% Predictive Interval",
        ],
    )

    # Panel 1: Overlay KDE-like smooth histograms of K posterior predictive replicates vs observed
    all_vals = np.concatenate([y_obs, y_rep_draws.ravel()])
    x_min, x_max = float(np.min(all_vals)), float(np.max(all_vals))
    pad = max((x_max - x_min) * 0.1, 1e-4)
    grid = np.linspace(x_min - pad, x_max + pad, 160)

    def _kde_vals(arr: np.ndarray) -> np.ndarray:
        if len(arr) < 2 or float(np.std(arr)) < 1e-10:
            return np.zeros_like(grid)
        return stats.gaussian_kde(arr)(grid)

    for k in range(min(y_rep_draws.shape[0], 25)):
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=_kde_vals(y_rep_draws[k]),
                mode="lines",
                line=dict(color="rgba(72, 191, 227, 0.30)", width=1.2),
                name="Posterior Predictive (y_rep)" if k == 0 else None,
                showlegend=(k == 0),
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=grid,
            y=_kde_vals(y_obs),
            mode="lines",
            line=dict(color="#1D3557", width=3.0),
            name="Observed (y_obs)",
        ),
        row=1,
        col=1,
    )

    # Panel 2: Observed Site SD vs PPC 90% interval & median
    s_names = [s["site"] for s in site_stats]
    sd_obs = [s["obs_sd"] for s in site_stats]
    sd_med = [s["ppc_sd_median"] for s in site_stats]
    sd_lo = [s["ppc_sd_q05"] for s in site_stats]
    sd_hi = [s["ppc_sd_q95"] for s in site_stats]
    sd_pvals = [s["ppc_sd_pval"] for s in site_stats]

    fig.add_trace(
        go.Scatter(
            x=s_names,
            y=sd_med,
            error_y=dict(
                type="data",
                symmetric=False,
                array=[hi - m for hi, m in zip(sd_hi, sd_med)],
                arrayminus=[m - lo for m, lo in zip(sd_med, sd_lo)],
                thickness=2.5,
                width=10,
                color="#48BFE3",
            ),
            mode="markers",
            marker=dict(size=9, color="#48BFE3", symbol="circle"),
            name="PPC SD Median & 90% PI",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=s_names,
            y=sd_obs,
            mode="markers+text",
            marker=dict(size=12, color="#E63946", symbol="diamond"),
            text=[f"p={p:.2f}" for p in sd_pvals],
            textposition="top center",
            name="Observed Site SD (Bayes p)",
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="Response (analysis scale)", row=1, col=1)
    fig.update_yaxes(title_text="Density", row=1, col=1)
    fig.update_xaxes(title_text="Site", row=1, col=2)
    fig.update_yaxes(title_text="Within-Site Total SD", row=1, col=2)
    fig.update_layout(
        title="Posterior Predictive Checks (Model Fit Verification)",
        height=370,
        margin=dict(l=45, r=20, t=60, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=-0.26, xanchor="center", x=0.5),
    )
    return fig
