"""Evaluation helpers: run-sheet loading, demo data simulation, effect formatting, and Markdown reports.

ARCHITECTURAL ROLE (Step 2 I/O & Formatting Utility — no Streamlit/PyMC imports):
- Single Source of Truth (SSOT) for:
  1. `load_completed_run_sheet()`: reads CSV/Excel and auto-selects `"Master_Run_Sheet"` from
     Tab 3 Excel workbooks (uses `pd.read_excel`, NOT deprecated `ExcelFile.parse`).
  2. `simulate_completed_experiment()`: generates synthetic completed run-sheets respecting
     `plan.design`, `plan.criteria.scale`, and all variance components.
  3. `format_effect_value()`: unified native vs. `% / GMR` formatting shared by Tab 4 UI and
     exported Markdown reports.
  4. `generate_evaluation_report_markdown()`: audit-ready Markdown evaluation report.
"""

from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd

from src.data_ingestion import load_tabular_file, log_sd_to_cv
from src.doe_generator import format_margin_display, generate_doe_run_sheet
from src.evaluation.interface import EvaluationResult
from src.models import TransferPlan


def load_completed_run_sheet(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Load a completed run-sheet CSV or Excel workbook (auto-selecting Master_Run_Sheet if present)."""
    lower = filename.lower()
    if lower.endswith((".xlsx", ".xls")):
        buf = io.BytesIO(file_bytes)
        xl = pd.ExcelFile(buf)
        if "Master_Run_Sheet" in xl.sheet_names:
            return pd.read_excel(xl, sheet_name="Master_Run_Sheet")
        return pd.read_excel(xl, sheet_name=xl.sheet_names[0])
    return load_tabular_file(file_bytes, filename)


def simulate_completed_experiment(
    plan: TransferPlan,
    true_bias_b: float = 0.0,
    true_bias_c: float = 0.0,
    sd_multiplier_b: float = 1.0,
    sd_multiplier_c: float = 1.0,
    seed: int = 2026,
) -> pd.DataFrame:
    """Generate a realistic completed run-sheet matching the TransferPlan for testing/demo.

    Note:
        `true_bias_b` and `true_bias_c` are on the plan's analysis scale (native units for
        absolute scale, log-difference for relative_log scale).
    """
    rng = np.random.default_rng(seed)
    rs = generate_doe_run_sheet(plan, randomize_within_run=True, seed=plan.criteria.random_seed)
    site_names = list(plan.sites.keys())
    is_log = plan.criteria.scale == "relative_log"

    ref_mean = plan.sites[site_names[0]].mean
    base_mu = math.log(max(ref_mean, 1e-6)) if is_log else ref_mean

    biases = {site_names[0]: 0.0}
    sd_mults = {site_names[0]: 1.0}
    if len(site_names) >= 2:
        biases[site_names[1]] = true_bias_b
        sd_mults[site_names[1]] = sd_multiplier_b
    if len(site_names) >= 3:
        biases[site_names[2]] = true_bias_c
        sd_mults[site_names[2]] = sd_multiplier_c

    # Random effects draws
    unique_items = rs["item_id"].unique().tolist()
    u_item = {it: float(rng.normal(0.0, plan.shared_uncertainty.item_sd.sd)) for it in unique_items}

    si_keys = rs[["site", "item_id"]].drop_duplicates().itertuples(index=False, name=None)
    w_si = {
        (s, it): float(rng.normal(0.0, plan.shared_uncertainty.site_by_item_sd.sd))
        for s, it in si_keys
    }

    run_keys = rs[["site", "run_id"]].drop_duplicates().itertuples(index=False, name=None)
    v_run = {
        (s, r): float(rng.normal(0.0, plan.sites[s].run_sd.sd * sd_mults.get(s, 1.0)))
        for s, r in run_keys
    }

    obs_vals = []
    for row in rs.itertuples(index=False):
        s = row.site
        rep_sd = plan.sites[s].rep_sd.sd * sd_mults.get(s, 1.0)
        y_val = (
            base_mu
            + biases.get(s, 0.0)
            + u_item[row.item_id]
            + w_si[(s, row.item_id)]
            + v_run[(s, row.run_id)]
            + float(rng.normal(0.0, rep_sd))
        )
        raw_val = math.exp(y_val) if is_log else y_val
        # Preserve 8 significant figures across all assay magnitudes (avoids zeroing low-level trace assays)
        obs_vals.append(float(f"{raw_val:.8g}"))

    rs["observed_value"] = obs_vals
    rs["measurement_date"] = "2026-12-14"
    rs["operator_notes"] = "Simulated demo observation"
    return rs


def format_effect_value(val: float, scale: str, unit: str = "") -> str:
    """Format a contrast estimate or bound cleanly for absolute or relative_log scale."""
    if scale == "relative_log":
        pct = (math.exp(val) - 1.0) * 100.0
        gmr = math.exp(val) * 100.0
        return f"{pct:+.2f}% (GMR {gmr:.2f}%)"
    suffix = f" {unit}" if unit else ""
    return f"{val:+.4g}{suffix}"


def generate_evaluation_report_markdown(
    plan: TransferPlan,
    result: EvaluationResult,
) -> str:
    """Create a complete audit-ready Markdown evaluation report."""
    verdict = "PASS — Method Transfer Confirmed Comparable" if result.overall_pass else "FAIL — Equivalence Criteria Not Met"
    is_log = result.scale == "relative_log"
    unit = plan.analyte_unit or ""

    lines = [
        f"# Method Transfer Evaluation Report: {plan.title}",
        "",
        f"## Overall Verdict: **{verdict}**",
        "",
        f"- **Plan ID:** `{plan.plan_id}`",
        f"- **Evaluated (UTC):** {result.evaluated_at_utc}",
        f"- **Method / Assay:** {plan.method_name} ({unit or 'native units'})",
        f"- **Statistical Method:** {result.method}",
        f"- **Residual Variance Model:** {result.diagnostics.get('residual_variance_model', 'Per-site (heteroscedastic)')}",
        f"- **Scale:** {'Relative / Log-transformed (%CV / GMR)' if is_log else 'Absolute (native units)'}",
        f"- **Pre-Specified Equivalence Margin:** {format_margin_display(plan)}",
        f"- **Mean Equivalence:** {'PASS' if result.passed_mean_all else 'FAIL'}",
    ]
    joint_rp = result.diagnostics.get("joint_rope_prob")
    if joint_rp is not None:
        lines.append(
            f"- **Joint Posterior P(all contrasts ∈ ROPE | data):** {float(joint_rp):.2%} "
            "(decision rule uses per-contrast marginal IUT ROPE thresholds)"
        )
    if result.passed_precision_all is not None:
        lines.append(
            f"- **Precision Comparability (SD Ratio < {plan.criteria.max_sd_ratio:.2f}x):** "
            f"{'PASS' if result.passed_precision_all else 'FAIL'}"
        )

    lines.extend(
        [
            "",
            "## 1. Observed Data Summary",
            "",
            "| Site | N | Items | Runs | Mean | SD | Min | Max |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in result.site_summaries:
        lines.append(
            f"| {row['Site']} | {row['N']} | {row['Items']} | {row['Runs']} | "
            f"{row['Mean']:.4g} | {row['SD']:.4g} | {row['Min']:.4g} | {row['Max']:.4g} |"
        )

    lines.extend(["", "## 2. Equivalence Evaluation Results", ""])
    if plan.transfer_type == "two_way":
        ci_lbl = result.diagnostics.get("confidence_level", "90%")
        lines.append(
            f"| Comparison | Estimate | SE | df | {ci_lbl} CI | TOST max p-value | Mean Decision |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---|")
        for comp in result.comparisons:
            est_s = format_effect_value(comp.estimate, result.scale, unit)
            ci_s = f"[{format_effect_value(comp.lower_bound, result.scale)}, {format_effect_value(comp.upper_bound, result.scale)}]"
            df_s = f"{comp.df:.1f}" if comp.df is not None else "—"
            lines.append(
                f"| {comp.comparison} | {est_s} | {comp.se_or_sd:.4g} | {df_s} | {ci_s} | "
                f"{comp.p_value_or_rope_prob:.4g} (α={comp.threshold:.3f}) | **{'PASS' if comp.passed_mean else 'FAIL'}** |"
            )
    else:
        hdi_lbl = result.diagnostics.get("hdi_prob", "95%")
        bayes_metric_hdr = (
            "min(P(δ>L), P(δ<U))"
            if plan.criteria.bayesian_equivalence_rule == "two_one_sided"
            else "P(δ ∈ ROPE)"
        )
        lines.append(
            f"| Comparison | Posterior Mean | Post SD | {hdi_lbl} HDI | {bayes_metric_hdr} | R-hat | ESS | Mean Decision |"
        )
        lines.append("|---|---:|---:|---|---:|---:|---:|---|")
        for comp in result.comparisons:
            est_s = format_effect_value(comp.estimate, result.scale, unit)
            hdi_s = f"[{format_effect_value(comp.lower_bound, result.scale)}, {format_effect_value(comp.upper_bound, result.scale)}]"
            rhat_s = f"{comp.r_hat:.3f}" if comp.r_hat is not None else "—"
            ess_s = f"{comp.ess:.0f}" if comp.ess is not None else "—"
            lines.append(
                f"| {comp.comparison} | {est_s} | {comp.se_or_sd:.4g} | {hdi_s} | "
                f"{comp.p_value_or_rope_prob:.2%} (≥{comp.threshold:.0%}) | {rhat_s} | {ess_s} | "
                f"**{'PASS' if comp.passed_mean else 'FAIL'}** |"
            )

    if any(comp.passed_precision is not None for comp in result.comparisons):
        lines.extend(
            [
                "",
                "## 3. Precision / SD Ratio Comparability",
                "",
                "| Comparison | SD Ratio Estimate | Upper Bound | Limit (R_max) | Metric | Decision |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for comp in result.comparisons:
            if comp.passed_precision is None:
                continue
            metric_s = (
                f"p = {comp.precision_metric:.4g}"
                if plan.transfer_type == "two_way"
                else f"P(ratio < R_max) = {comp.precision_metric:.2%}"
            )
            lines.append(
                f"| {comp.comparison} | {comp.sd_ratio_estimate:.3f}x | {comp.sd_ratio_upper_bound:.3f}x | "
                f"{comp.max_sd_ratio:.2f}x | {metric_s} | **{'PASS' if comp.passed_precision else 'FAIL'}** |"
            )

    lines.extend(["", "## 4. Estimated Variance Components", ""])
    lines.append("| Component | Estimate | 95% Interval |")
    lines.append("|---|---:|---|")
    for k, v in result.variance_components.items():
        val_s = f"{v:.4f} ({log_sd_to_cv(v) * 100:.2f}% CV)" if is_log else f"{v:.4g}"
        iv = result.variance_component_intervals.get(k)
        iv_s = f"[{iv[0]:.4g}, {iv[1]:.4g}]" if iv is not None else "—"
        lines.append(f"| {k} | {val_s} | {iv_s} |")

    if result.diagnostics.get("backend"):
        lines.extend(
            [
                "",
                "## 5. Bayesian Sampler & ArviZ Convergence Diagnostics",
                "",
                f"- **Backend:** {result.diagnostics['backend']}",
                f"- **Likelihood:** {result.diagnostics.get('likelihood', 'Normal')}",
                f"- **Chains × Draws (Tune):** {result.diagnostics.get('n_chains')} × {result.diagnostics.get('n_draws_per_chain')} (tune={result.diagnostics.get('n_warmup')}, target_accept={result.diagnostics.get('target_accept')})",
                f"- **NUTS Divergences:** {result.diagnostics.get('divergences', 0)}",
                f"- **Max ArviZ R-hat:** {result.diagnostics.get('max_r_hat', 1.0):.4f}",
                f"- **Min ArviZ Bulk / Tail ESS:** {result.diagnostics.get('min_ess', 0.0):.0f} / {result.diagnostics.get('min_ess_tail', 0.0):.0f}",
            ]
        )
        ppc = result.diagnostics.get("ppc")
        if ppc:
            lines.append(
                f"- **Posterior Predictive Check (90% PI Empirical Coverage):** {ppc.get('coverage_90', 0.0):.1%}"
            )
            lines.extend(
                [
                    "",
                    "| Site | Observed SD | PPC SD 90% PI | Bayesian p-value (SD) |",
                    "|---|---:|---|---:|",
                ]
            )
            for s in ppc.get("site_stats", []):
                lines.append(
                    f"| {s['site']} | {s['obs_sd']:.4g} | [{s['ppc_sd_q05']:.4g}, {s['ppc_sd_q95']:.4g}] | {s['ppc_sd_pval']:.3f} |"
                )

    if result.warnings:
        lines.extend(["", "## 6. Diagnostics & Notes", ""])
        for w in result.warnings:
            lines.append(f"- {w}")

    return "\n".join(lines)
