"""DoE run-sheet generation, randomization, sample allocation, and export utilities (CSV, Excel, Markdown, JSON).

ARCHITECTURAL ROLE (Step 1 Artifact Exporter — no Streamlit imports):
- Translates a finalized `TransferPlan` into laboratory-executable run-sheets and reports.

SCHEMA COUPLING INVARIANT (DO NOT BREAK):
- `generate_doe_run_sheet()` MUST emit columns `("site", "item_id", "run_id", "replicate", "observed_value")`.
- `export_doe_to_excel_bytes()` MUST name the combined sheet `"Master_Run_Sheet"`.
- Both names are directly consumed by `src/evaluation/reporting.py:load_completed_run_sheet()` and
  validated by `REQUIRED_COLUMNS` in `src/evaluation/tost.py` and `src/evaluation/bayesian_lmm.py`.
- Always read per-site dimensions via `plan.design.for_site(site_name)` so unbalanced layouts work identically.
"""

from __future__ import annotations

import io
import math
import re
from typing import Any

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from src.data_ingestion import log_sd_to_cv
from src.models import TransferPlan


def _sanitize_sheet_name(name: str) -> str:
    cleaned = re.sub(r"[\\/*?:\[\]]+", "_", name).strip()
    return (cleaned or "Sheet")[:31]


def generate_doe_run_sheet(
    plan: TransferPlan,
    randomize_within_run: bool = True,
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate an executable, randomized DoE run-sheet DataFrame for lab execution.

    The output columns (`site`, `item_id`, `run_id`, `replicate`, `observed_value`)
    match the Step 2 Evaluation schema directly.
    """
    rng = np.random.default_rng(plan.criteria.random_seed if seed is None else seed)
    design = plan.design
    site_names = list(plan.sites.keys())
    rows: list[dict[str, Any]] = []

    analysts = [a.strip() for a in design.analyst_names if a.strip()]

    for s_idx, site_name in enumerate(site_names):
        site_code = re.sub(r"[^A-Za-z0-9]+", "", site_name) or f"S{s_idx + 1}"
        sd_spec = design.for_site(site_name)
        n_items_s = sd_spec.n_items
        n_runs_s = sd_spec.n_runs
        n_reps_s = sd_spec.n_reps

        if design.pairing == "paired":
            item_ids = [f"{design.item_prefix}-{i:02d}" for i in range(1, n_items_s + 1)]
        else:
            item_ids = [
                f"{site_code}-{design.item_prefix}-{i:02d}"
                for i in range(1, n_items_s + 1)
            ]

        site_rows: list[dict[str, Any]] = []
        if design.run_structure == "crossed":
            for r in range(1, n_runs_s + 1):
                run_id = f"{site_code}-{design.run_prefix}-{r:02d}"
                analyst = (
                    analysts[(r - 1) % len(analysts)]
                    if analysts
                    else f"Analyst {((r - 1) % max(n_runs_s, 1)) + 1}"
                )
                run_block = []
                for item_id in item_ids:
                    for rep in range(1, n_reps_s + 1):
                        run_block.append(
                            {
                                "plan_id": plan.plan_id,
                                "site": site_name,
                                "run_id": run_id,
                                "analyst": analyst,
                                "item_id": item_id,
                                "replicate": rep,
                                "observed_value": np.nan,
                                "measurement_date": "",
                                "operator_notes": "",
                            }
                        )
                if randomize_within_run and len(run_block) > 1:
                    perm = rng.permutation(len(run_block))
                    run_block = [run_block[i] for i in perm]
                site_rows.extend(run_block)
        else:
            # Nested runs within each item
            run_counter = 0
            for item_id in item_ids:
                for r in range(1, n_runs_s + 1):
                    run_counter += 1
                    run_id = f"{site_code}-{item_id}-{design.run_prefix}-{r:02d}"
                    analyst = (
                        analysts[(run_counter - 1) % len(analysts)]
                        if analysts
                        else f"Analyst {((r - 1) % max(n_runs_s, 1)) + 1}"
                    )
                    run_block = [
                        {
                            "plan_id": plan.plan_id,
                            "site": site_name,
                            "run_id": run_id,
                            "analyst": analyst,
                            "item_id": item_id,
                            "replicate": rep,
                            "observed_value": np.nan,
                            "measurement_date": "",
                            "operator_notes": "",
                        }
                        for rep in range(1, n_reps_s + 1)
                    ]
                    if randomize_within_run and len(run_block) > 1:
                        perm = rng.permutation(len(run_block))
                        run_block = [run_block[i] for i in perm]
                    site_rows.extend(run_block)

        for exec_order, row in enumerate(site_rows, start=1):
            row["execution_order"] = exec_order
            rows.append(row)

    ordered_cols = [
        "plan_id",
        "site",
        "execution_order",
        "run_id",
        "analyst",
        "item_id",
        "replicate",
        "observed_value",
        "measurement_date",
        "operator_notes",
    ]
    return pd.DataFrame(rows, columns=ordered_cols)


def build_sample_allocation_table(run_sheet: pd.DataFrame) -> pd.DataFrame:
    """Summarize number of aliquots/measurements required per item and per site."""
    piv = (
        run_sheet.pivot_table(
            index="item_id",
            columns="site",
            values="replicate",
            aggfunc="count",
            fill_value=0,
        )
        .reset_index()
    )
    site_cols = [c for c in piv.columns if c != "item_id"]
    piv["Total_Measurements"] = piv[site_cols].sum(axis=1)
    return piv


def format_margin_display(plan: TransferPlan) -> str:
    """Human-readable representation of equivalence margins on the chosen scale."""
    c = plan.criteria
    if c.scale == "relative_log":
        lo_pct = (math.exp(c.lower_margin) - 1.0) * 100.0
        hi_pct = (math.exp(c.upper_margin) - 1.0) * 100.0
        lo_ratio = math.exp(c.lower_margin) * 100.0
        hi_ratio = math.exp(c.upper_margin) * 100.0
        return f"[{lo_pct:+.2f}%, {hi_pct:+.2f}%] (GMR {lo_ratio:.2f}% to {hi_ratio:.2f}%; log [{c.lower_margin:.4f}, {c.upper_margin:.4f}])"
    unit = f" {plan.analyte_unit}" if plan.analyte_unit else ""
    return f"[{c.lower_margin:+.4g}, {c.upper_margin:+.4g}]{unit}"


def generate_protocol_markdown(plan: TransferPlan, run_sheet: pd.DataFrame) -> str:
    """Generate a clean Markdown method transfer planning protocol summary."""
    c = plan.criteria
    d = plan.design
    pr = plan.power_result
    site_names = list(plan.sites.keys())
    n_sites = len(site_names)

    transfer_label = (
        f"Two-Way Transfer ({site_names[0]} -> {site_names[1]})"
        if plan.transfer_type == "two_way"
        else f"Three-Way Parallel Transfer ({site_names[0]} -> {site_names[1]} & {site_names[2]})"
    )
    eval_method = (
        f"Two One-Sided Tests (TOST), one-sided alpha = {c.alpha:.3f} ({100 * (1 - 2 * c.alpha):.0f}% CI)"
        if plan.transfer_type == "two_way"
        else (
            f"Bayesian Linear Mixed Model (LMM), ROPE probability >= {c.rope_prob_threshold:.2%}, "
            f"comparisons: {'All Pairwise (B vs A, C vs A, C vs B)' if c.three_way_mode == 'all_pairwise' else 'vs Reference (B vs A, C vs A)'}"
        )
    )

    lines = [
        f"# Method Transfer Plan: {plan.title}",
        "",
        f"- **Plan ID:** `{plan.plan_id}`",
        f"- **Created (UTC):** {plan.created_at_utc}",
        f"- **Method / Assay:** {plan.method_name} ({plan.analyte_unit or 'native units'})",
        f"- **Transfer Type:** {transfer_label}",
        f"- **Planned Evaluation (Step 2):** {eval_method}",
        f"- **Analysis Scale:** {'Relative / Log-transformed (%CV / GMR)' if c.scale == 'relative_log' else 'Absolute (native units)'}",
        f"- **Equivalence Margin:** {format_margin_display(plan)}",
    ]

    if c.include_precision_check:
        lines.append(
            f"- **Precision Comparability Criterion:** Receiving/Reference IP SD ratio < {c.max_sd_ratio:.2f}x "
            f"(alpha = {c.precision_alpha:.3f})"
        )

    lines.extend(
        [
            "",
            "## 1. Planned Experimental Design (DoE)",
            "",
            f"- **Design Balance:** {'Unbalanced (site-specific counts)' if d.unbalanced else 'Balanced across sites'}",
            f"- **Pairing:** {'Paired / Crossed items shared across all sites' if d.pairing == 'paired' else 'Unpaired (independent items per site)'}",
            f"- **Run Structure:** {'Crossed (each run measures all items)' if d.run_structure == 'crossed' else 'Nested (independent runs per item)'}",
            f"- **Total Unique Items Required:** {d.total_unique_items(n_sites, site_names)}"
            + (
                f" ({d.shared_items_count(site_names)} shared across all sites)"
                if d.pairing == "paired"
                else ""
            ),
            f"- **Total Measurements Across All Sites:** {len(run_sheet)}",
        ]
    )

    if d.unbalanced:
        lines.extend(
            [
                "",
                "| Site | Items / Lots | Runs | Replicates / Item-Run | Total Measurements |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for sname in site_names:
            sp = d.for_site(sname)
            lines.append(
                f"| {sname} | {sp.n_items} | {sp.n_runs} | {sp.n_reps} | {sp.observations} |"
            )
    else:
        lines.extend(
            [
                f"- **Items per Site:** {d.n_items}",
                f"- **Runs / Analysts per Site:** {d.n_runs} ({'per site' if d.run_structure == 'crossed' else 'per item'})",
                f"- **Replicates per Item per Run:** {d.n_reps}",
                f"- **Measurements per Site:** {d.observations_per_site}",
            ]
        )

    lines.extend(
        [
            "",
            "## 2. Uncertainty Assumptions",
            "",
            "| Site / Component | Mean | Between-Run SD (df) | Repeatability SD (df) | Intermediate Precision SD (df) | Source |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )

    def _fmt_sd(val: float) -> str:
        if c.scale == "relative_log":
            return f"{val:.4f} ({log_sd_to_cv(val) * 100:.2f}% CV)"
        return f"{val:.4g}"

    for sname, su in plan.sites.items():
        lines.append(
            f"| {sname} | {su.mean:.4g} | {_fmt_sd(su.run_sd.sd)} ({su.run_sd.df:.1f}) | "
            f"{_fmt_sd(su.rep_sd.sd)} ({su.rep_sd.df:.1f}) | "
            f"{_fmt_sd(su.intermediate_precision_sd)} ({su.intermediate_precision_df:.1f}) | {su.source} |"
        )

    sh = plan.shared_uncertainty
    lines.append(
        f"| Across-Item SD | — | — | — | {_fmt_sd(sh.item_sd.sd)} ({sh.item_sd.df:.1f}) | {sh.item_sd.source} |"
    )
    lines.append(
        f"| Site × Item Interaction SD | — | — | — | {_fmt_sd(sh.site_by_item_sd.sd)} ({sh.site_by_item_sd.df:.1f}) | {sh.site_by_item_sd.source} |"
    )

    if pr is not None:
        lines.extend(
            [
                "",
                "## 3. Power Analysis Summary",
                "",
                f"- **Target Power:** {c.target_power:.1%}",
                f"- **Conditional Mean Power (at point SDs):** {pr.conditional_power:.1%}",
                f"- **Assurance Mean Power (propagating prior df):** {pr.assurance_power:.1%}",
            ]
        )
        if pr.precision_power is not None:
            lines.append(f"- **Precision Comparability Power:** {pr.precision_power:.1%}")
        lines.append(f"- **Overall Joint Power:** {pr.joint_power:.1%}")
        if pr.boundary_false_equiv_rate is not None:
            lines.append(f"- **Boundary False Equivalence Rate (at margin):** {pr.boundary_false_equiv_rate:.2%}")

        lines.extend(
            [
                "",
                "| Comparison | Planned SE | Effective df | Comparison Power |",
                "|---|---:|---:|---:|",
            ]
        )
        for comp, se_val in pr.se_by_comparison.items():
            df_val = pr.df_by_comparison.get(comp, float("nan"))
            pwr_val = pr.power_by_comparison.get(comp, float("nan"))
            lines.append(f"| {comp} | {se_val:.5g} | {df_val:.1f} | {pwr_val:.1%} |")

        if pr.notes:
            lines.append("")
            lines.append("### Statistical Notes & Warnings")
            for note in pr.notes:
                lines.append(f"- {note}")

    if plan.notes.strip():
        lines.extend(["", "## 4. Study Notes", "", plan.notes.strip()])

    lines.extend(
        [
            "",
            "---",
            "*Fill in the `observed_value` column of the exported run-sheet upon lab completion and keep the exported `.json` plan file for Step 2 Evaluation.*",
        ]
    )
    return "\n".join(lines)


def export_doe_to_excel_bytes(plan: TransferPlan, run_sheet: pd.DataFrame) -> bytes:
    """Create a multi-sheet formatted Excel workbook (.xlsx) for lab execution."""
    wb = openpyxl.Workbook()
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    input_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    title_font = Font(size=13, bold=True, color="1F4E78")

    # 1. Protocol_Summary sheet
    ws_sum = wb.active
    ws_sum.title = "Protocol_Summary"
    ws_sum["A1"] = f"Method Transfer Plan: {plan.title}"
    ws_sum["A1"].font = title_font

    pr = plan.power_result
    site_names = list(plan.sites.keys())
    per_site_summary = ", ".join(
        f"{s}: {plan.design.for_site(s).n_items}×{plan.design.for_site(s).n_runs}×{plan.design.for_site(s).n_reps} ({plan.design.for_site(s).observations})"
        for s in site_names
    )
    summary_rows = [
        ("Plan ID", plan.plan_id),
        ("Created (UTC)", plan.created_at_utc),
        ("Method / Assay", plan.method_name),
        ("Unit", plan.analyte_unit or "native"),
        ("Transfer Type", "Two-Way (TOST)" if plan.transfer_type == "two_way" else "Three-Way (Bayesian LMM)"),
        ("Analysis Scale", plan.criteria.scale),
        ("Equivalence Margin", format_margin_display(plan)),
        ("Design Balance", "Unbalanced (site-specific)" if plan.design.unbalanced else "Balanced"),
        ("Pairing", plan.design.pairing),
        ("Run Structure", plan.design.run_structure),
        ("Per-Site Layout (Items×Runs×Reps)", per_site_summary),
        ("Total Unique Items", plan.design.total_unique_items(len(site_names), site_names)),
        ("Total Observations", len(run_sheet)),
        ("Target Power", f"{plan.criteria.target_power:.1%}"),
        ("Conditional Power", f"{pr.conditional_power:.1%}" if pr else "N/A"),
        ("Assurance Power", f"{pr.assurance_power:.1%}" if pr else "N/A"),
        ("Joint Power", f"{pr.joint_power:.1%}" if pr else "N/A"),
    ]
    for idx, (k, v) in enumerate(summary_rows, start=3):
        ws_sum.cell(row=idx, column=1, value=k).font = Font(bold=True)
        ws_sum.cell(row=idx, column=2, value=v)
    ws_sum.column_dimensions["A"].width = 28
    ws_sum.column_dimensions["B"].width = 58

    def _write_df_sheet(wb_obj: openpyxl.Workbook, title: str, df: pd.DataFrame, highlight_obs: bool = False) -> None:
        ws = wb_obj.create_sheet(title=_sanitize_sheet_name(title))
        cols = list(df.columns)
        for col_idx, col_name in enumerate(cols, start=1):
            cell = ws.cell(row=1, column=col_idx, value=col_name)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")

        obs_col_idx = cols.index("observed_value") + 1 if (highlight_obs and "observed_value" in cols) else None
        for row_idx, row_vals in enumerate(df.itertuples(index=False, name=None), start=2):
            for col_idx, val in enumerate(row_vals, start=1):
                clean_val = None if (isinstance(val, float) and math.isnan(val)) else val
                cell = ws.cell(row=row_idx, column=col_idx, value=clean_val)
                if obs_col_idx and col_idx == obs_col_idx:
                    cell.fill = input_fill

        ws.freeze_panes = "A2"
        for col_idx, col_name in enumerate(cols, start=1):
            lengths = [len(str(col_name))] + [
                len(str(v)) for v in df[col_name].dropna().head(200).tolist()
            ]
            max_len = max(lengths)
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 3, 12), 36)

    # 2. Master_Run_Sheet
    _write_df_sheet(wb, "Master_Run_Sheet", run_sheet, highlight_obs=True)

    # 3. Per-site worksheets
    for site_name in plan.sites.keys():
        sub = run_sheet.loc[run_sheet["site"] == site_name].reset_index(drop=True)
        _write_df_sheet(wb, f"Sheet_{site_name}", sub, highlight_obs=True)

    # 4. Sample_Allocation
    alloc = build_sample_allocation_table(run_sheet)
    _write_df_sheet(wb, "Sample_Allocation", alloc, highlight_obs=False)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
