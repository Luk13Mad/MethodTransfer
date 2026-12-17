"""Method Transfer Planner & Evaluator — Streamlit Entry Point.

ARCHITECTURAL ROLE (Thin UI Orchestration Layer — see `ARCHITECTURE.md`):
- Orchestrates user inputs, Streamlit session state, and tab layout across 5 workflow tabs.
- MUST NOT implement statistical formulas, REML/MCMC math, or inline `go.Figure` charts;
  delegate all computation to `src/` (`data_ingestion`, `power_analysis`, `doe_generator`,
  `plotting`, `evaluation/*`) so business logic stays unit-testable outside Streamlit.

DATAFLOW ACROSS TABS (top-to-bottom within each Streamlit rerun):
- Sidebar  -> `cfg` (title, method_name, analyte_unit, transfer_type, scale, site_names)
- Tab 1    -> `sites: dict[str, SiteUncertainty]`, `shared_unc: SharedUncertainty`
- Tab 2    -> `criteria: EquivalenceCriteria`, `design: DesignSpec`, `power_res: PowerResult`
- Tab 3    -> `plan: TransferPlan`, `run_sheet: pd.DataFrame` (exports .xlsx/.csv/.md/.json)
- Tab 4    -> Consumes `plan` (or uploaded .json) + completed run-sheet -> `EvaluationResult`
- Tab 5    -> Static scenario guides & FAQ (`src/docs_faq.py`)

STREAMLIT 1.68+ UI INVARIANTS:
- Use `width="stretch"` (NOT deprecated `use_container_width=True`).
- Tab 4 evaluation results (`eval_result`) MUST be stored in `st.session_state` behind an explicit
  button click so switching tabs or clicking download buttons never re-runs PyMC NUTS sampling.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.data_ingestion import (
    DataEstimationSummary,
    auto_detect_columns,
    cv_to_log_sd,
    estimate_uncertainty_from_dataframe,
    load_tabular_file,
    log_sd_to_cv,
    melt_wide_to_long,
    pct_margin_to_log_bounds,
    pool_variance_components,
)
from src.doe_generator import (
    build_sample_allocation_table,
    export_doe_to_excel_bytes,
    format_margin_display,
    generate_doe_run_sheet,
    generate_protocol_markdown,
)
from src.docs_faq import render_guides_and_faq
from src.docs_math import (
    render_tab1_math_methods,
    render_tab2_math_methods,
    render_tab4_math_methods,
)
from src.evaluation.bayesian_lmm import (
    ThreeWayBayesianLMMEvaluator,
    run_prior_sensitivity_analysis,
)
from src.evaluation.interface import EvaluationResult
from src.evaluation.reporting import (
    format_effect_value,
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
from src.plotting import (
    plot_bayesian_posteriors,
    plot_comparison_power_bars,
    plot_design_grid_heatmap,
    plot_equivalence_forest,
    plot_mcmc_traces,
    plot_observed_item_profiles,
    plot_posterior_predictive_checks,
    plot_power_curve_vs_bias,
    plot_residual_diagnostics,
    plot_variance_breakdown,
    plot_variance_budget,
)
from src.power_analysis import (
    analyze_power,
    compute_contrast_variance_budget,
    generate_power_curve_vs_bias,
    search_candidate_designs,
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"

st.set_page_config(
    page_title="Method Transfer Planner",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    """Initialize persistent session-state keys.

    SESSION-STATE REGISTRY (Single Source of Truth for app state):
    - `uploaded_df`, `uploaded_filename`, `data_summary`: Tab 1 historical/pilot upload & ANOVA summary.
    - `grid_search_df`: Tab 2 cached DoE grid-search DataFrame (only recomputed on button click).
    - `design_n_items`, `design_n_runs`, `design_n_reps`: Tab 2 balanced design defaults/applied values.
    - `design_unbalanced`, `site_design_overrides`: Tab 2 per-site unbalanced dimensions keyed by site name.
    - `eval_df`, `eval_source_label`: Tab 4 loaded or simulated completed run-sheet DataFrame.
    - `eval_result`, `eval_plan_used`: Tab 4 cached EvaluationResult + plan snapshot (prevents re-running PyMC).
    - `eval_prior_sens_df`: Tab 4 cached 3-regime Prior Sensitivity DataFrame (cleared on new evaluation run).

    WIDGET-KEY RULE:
    Inputs with explicit keys (`ui_n_*`, `ui_unbal_*`, `ui_design_unbalanced`) override `value=`
    once instantiated. Whenever applying a recommended design programmatically, delete matching
    `ui_*` keys before `st.rerun()` so widgets immediately reflect the new values.
    """
    defaults: dict[str, Any] = {
        "uploaded_df": None,
        "uploaded_filename": None,
        "data_summary": None,
        "grid_search_df": None,
        "design_n_items": 4,
        "design_n_runs": 3,
        "design_n_reps": 2,
        "design_unbalanced": False,
        "site_design_overrides": {},
        "eval_df": None,
        "eval_source_label": None,
        "eval_result": None,
        "eval_plan_used": None,
        "eval_prior_sens_df": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _sd_input_value_to_analysis_scale(val: float, scale: str) -> float:
    """Convert UI input (native SD or %CV) to analysis scale (native SD or log SD)."""
    if scale == "relative_log":
        return cv_to_log_sd(val / 100.0)
    return float(val)


def _analysis_scale_to_display(val: float, scale: str) -> str:
    if scale == "relative_log":
        return f"{val:.4f} ({log_sd_to_cv(val) * 100.0:.2f}% CV)"
    return f"{val:.4g}"


def _render_terminology_guide() -> None:
    """Collapsible terminology guide explaining Items, Runs, Replicates, and variance components."""
    with st.expander("📖 Terminology & Variance Hierarchy Guide", expanded=False):
        st.markdown(
            """
- **Items (Lots / Batches / Samples):** Distinct physical test materials measured in the study (e.g., production lots or specimens).
  - **Across-Item SD ($\\sigma_{\\text{item}}$):** True lot-to-lot variation. In a **Paired** design (same lots split across all sites), across-item variability cancels out when comparing site means; in an **Unpaired** design, it adds to comparison uncertainty.
  - **Site × Item Interaction SD ($\\sigma_{\\text{site}\\times\\text{item}}$):** Lot-dependent site bias (e.g., matrix effects where Site B reads slightly higher on Lot 1 and lower on Lot 2).
- **Runs (Analytical Runs / Days / Analysts / Calibrations):** Independent execution sessions within a site (different days, calibrations, instruments, or analysts).
  - **Between-Run SD ($\\sigma_{\\text{run}}$):** Day-to-day / analyst-to-analyst / calibration-to-calibration drift within a site.
  - **Single-Day Execution (`Runs = 1`):** Allowed—if $\\sigma_{\\text{run}} = 0$, all error is repeatability. If $\\sigma_{\\text{run}} > 0$, a single run's random shift affects every measurement at that site equally (so power cannot be improved indefinitely by adding replicates, and in evaluation between-run drift is confounded with site bias).
- **Replicates (Within-Run Repetitions):** Repeated preparations or measurements of the **same item within the same run** under repeatability conditions (same analyst, day, and calibration).
  - **Repeatability SD ($\\sigma_{\\text{rep}}$):** Pure within-run measurement noise.
- **Intermediate Precision SD ($\\sigma_{\\text{IP}}$):** Total within-site reproducibility, $\\sigma_{\\text{IP}} = \\sqrt{\\sigma_{\\text{run}}^2 + \\sigma_{\\text{rep}}^2}$.
- **Degrees of Freedom (df):** Sample size behind a historical SD estimate (e.g., $n - 1$). Smaller df means greater uncertainty about the true variance, which lowers **Assurance Power**.
            """
        )


def _render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.title("🧪 Method Transfer")
        st.caption("Step 1: Statistical Planning & DoE")

        st.subheader("Study Configuration")
        title = st.text_input("Plan Title", value="HPLC Potency Method Transfer")
        method_name = st.text_input("Method / Assay Name", value="RP-HPLC Assay v2.1")
        analyte_unit = st.text_input("Measurement Unit", value="% Label Claim")

        transfer_label = st.radio(
            "Transfer Topology",
            options=[
                "Two-Way (A → B | TOST)",
                "Three-Way Parallel (A → B & C | Bayesian LMM)",
            ],
            index=0,
        )
        transfer_type = "two_way" if transfer_label.startswith("Two-Way") else "three_way"

        scale_label = st.radio(
            "Equivalence Scale",
            options=[
                "Absolute (±Δ in native units)",
                "Relative / % (Log-transformed / Ratio)",
            ],
            index=0,
            help=(
                "Absolute operates in native measurement units. Relative / % analyzes log(y), "
                "where SDs correspond to %CV and equivalence margins correspond to geometric mean ratios."
            ),
        )
        scale = "absolute" if scale_label.startswith("Absolute") else "relative_log"

        st.subheader("Sites")
        site_a_name = st.text_input("Reference (Sending) Site", value="Site A")
        site_b_name = st.text_input("Receiving Site 1", value="Site B")
        site_names = [site_a_name.strip() or "Site A", site_b_name.strip() or "Site B"]
        if transfer_type == "three_way":
            site_c_name = st.text_input("Receiving Site 2", value="Site C")
            site_names.append(site_c_name.strip() or "Site C")

        st.divider()
        st.subheader("Quick Sample Data")
        col_s1, col_s2 = st.columns(2)
        if col_s1.button("Site A Data", width="stretch", help="Load 5 lots × 3 runs × 2 reps at Site A"):
            sample_path = SAMPLE_DATA_DIR / "site_a_historical_long.csv"
            if sample_path.exists():
                st.session_state["uploaded_df"] = pd.read_csv(sample_path)
                st.session_state["uploaded_filename"] = sample_path.name
                st.rerun()
        if col_s2.button("3-Site Pilot", width="stretch", help="Load multi-site pilot dataset (Sites A, B, C)"):
            sample_path = SAMPLE_DATA_DIR / "multi_site_pilot_long.csv"
            if sample_path.exists():
                st.session_state["uploaded_df"] = pd.read_csv(sample_path)
                st.session_state["uploaded_filename"] = sample_path.name
                st.rerun()

        if st.session_state["uploaded_df"] is not None:
            if st.button("Clear Loaded Data", width="stretch"):
                st.session_state["uploaded_df"] = None
                st.session_state["uploaded_filename"] = None
                st.session_state["data_summary"] = None
                st.rerun()

    return {
        "title": title,
        "method_name": method_name,
        "analyte_unit": analyte_unit,
        "transfer_type": transfer_type,
        "scale": scale,
        "site_names": site_names,
    }


def _render_data_upload_section(scale: str, default_site_name: str) -> DataEstimationSummary | None:
    st.markdown("### Historical / Pilot Data Upload (Optional)")
    st.caption(
        "Upload CSV or Excel data representing site reproducibility and/or across-item variability. "
        "You can use uploaded estimates directly, enter Mean/SD/df manually, or mix & pool both per site."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV, TSV, or Excel file",
        type=["csv", "tsv", "xlsx", "xls"],
        key="hist_data_uploader",
    )
    if uploaded_file is not None:
        try:
            df_loaded = load_tabular_file(uploaded_file.getvalue(), uploaded_file.name)
            st.session_state["uploaded_df"] = df_loaded
            st.session_state["uploaded_filename"] = uploaded_file.name
        except Exception as exc:
            st.error(f"Could not read file: {exc}")

    df_raw: pd.DataFrame | None = st.session_state.get("uploaded_df")
    if df_raw is None:
        return None

    st.success(
        f"Loaded **{st.session_state['uploaded_filename']}** "
        f"({len(df_raw)} rows × {df_raw.shape[1]} columns)"
    )

    with st.expander("Preview & Map Columns", expanded=True):
        st.dataframe(df_raw.head(10), width="stretch")
        fmt = st.radio(
            "Data Layout",
            options=["Long format (one measurement column)", "Wide format (one column per site)"],
            horizontal=True,
            key="data_layout_mode",
        )
        cols = list(df_raw.columns)
        none_opt = "(None)"

        if fmt.startswith("Long"):
            detected = auto_detect_columns(df_raw)
            c1, c2, c3, c4 = st.columns(4)
            val_idx = cols.index(detected["value"]) if detected["value"] in cols else 0
            val_col = c1.selectbox("Measurement Value *", options=cols, index=val_idx)

            opt_cols = [none_opt] + cols
            site_idx = opt_cols.index(detected["site"]) if detected["site"] in opt_cols else 0
            item_idx = opt_cols.index(detected["item"]) if detected["item"] in opt_cols else 0
            run_idx = opt_cols.index(detected["run"]) if detected["run"] in opt_cols else 0

            site_sel = c2.selectbox("Site Column (optional)", options=opt_cols, index=site_idx)
            item_sel = c3.selectbox("Item / Lot Column (optional)", options=opt_cols, index=item_idx)
            run_sel = c4.selectbox("Run / Analyst / Day Column (optional)", options=opt_cols, index=run_idx)

            df_long = df_raw
            site_col = None if site_sel == none_opt else site_sel
            item_col = None if item_sel == none_opt else item_sel
            run_col = None if run_sel == none_opt else run_sel
        else:
            numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df_raw[c])]
            site_cols = st.multiselect(
                "Select Site Value Columns *",
                options=cols,
                default=numeric_cols[:3],
            )
            opt_cols = [none_opt] + [c for c in cols if c not in site_cols]
            c1, c2 = st.columns(2)
            item_sel = c1.selectbox("Item / Lot Column (optional)", options=opt_cols, index=0, key="wide_item")
            run_sel = c2.selectbox("Run / Day Column (optional)", options=opt_cols, index=0, key="wide_run")
            item_col = None if item_sel == none_opt else item_sel
            run_col = None if run_sel == none_opt else run_sel
            if not site_cols:
                st.warning("Select at least one site measurement column.")
                return None
            df_long = melt_wide_to_long(df_raw, site_columns=site_cols, item_col=item_col, run_col=run_col)
            val_col = "value"
            site_col = "site"

        try:
            summary = estimate_uncertainty_from_dataframe(
                df=df_long,
                val_col=val_col,
                scale=scale,  # type: ignore[arg-type]
                site_col=site_col,
                item_col=item_col,
                run_col=run_col,
                default_site_name=default_site_name,
            )
            st.session_state["data_summary"] = summary
        except Exception as exc:
            st.error(f"Variance estimation failed: {exc}")
            return None

        # Display extracted variance summary
        rows = []
        for sname, su in summary.sites.items():
            rows.append(
                {
                    "Site in Data": sname,
                    "N": su.n_observations,
                    "Mean": round(su.mean, 4),
                    "Between-Run SD": _analysis_scale_to_display(su.run_sd.sd, scale),
                    "Run df": round(su.run_sd.df, 1),
                    "Repeatability SD": _analysis_scale_to_display(su.rep_sd.sd, scale),
                    "Rep df": round(su.rep_sd.df, 1),
                    "Intermediate Precision SD": _analysis_scale_to_display(su.intermediate_precision_sd, scale),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        sc1, sc2 = st.columns(2)
        sc1.info(
            f"**Estimated Across-Item SD:** {_analysis_scale_to_display(summary.shared.item_sd.sd, scale)} "
            f"(df = {summary.shared.item_sd.df:.1f})"
        )
        sc2.info(
            f"**Estimated Site × Item Interaction SD:** "
            f"{_analysis_scale_to_display(summary.shared.site_by_item_sd.sd, scale)} "
            f"(df = {summary.shared.site_by_item_sd.df:.1f})"
        )
        if summary.notes:
            with st.expander("Estimation Notes"):
                for note in summary.notes:
                    st.write(f"- {note}")

    return st.session_state.get("data_summary")


def _configure_site_uncertainty(
    site_name: str,
    site_index: int,
    scale: str,
    data_summary: DataEstimationSummary | None,
    ref_site: SiteUncertainty | None,
) -> SiteUncertainty:
    """Interactive widget block to define uncertainty for one site (manual, data, pooled, or copied)."""
    is_log = scale == "relative_log"
    sd_unit_label = "%CV" if is_log else "SD"
    default_run = 0.6 if is_log else 0.55
    default_rep = 0.45 if is_log else 0.40

    modes = ["Manual (Mean / SD / df)"]
    if data_summary is not None and len(data_summary.sites) > 0:
        modes.append("From Uploaded Data")
        modes.append("Mix: Pool Uploaded Data + Manual")
    if ref_site is not None:
        modes.append(f"Copy from {ref_site.site_name} (+ optional inflation)")

    # Sensible default mode: if data contains a matching site name, default to From Uploaded Data;
    # else if receiving site and Site A came from data, allow easy copying or manual.
    default_idx = 0
    matched_data_site: str | None = None
    if data_summary is not None:
        for ds in data_summary.sites.keys():
            if ds.strip().lower() == site_name.strip().lower():
                matched_data_site = ds
                break
        if matched_data_site is not None:
            default_idx = modes.index("From Uploaded Data")
        elif site_index == 0 and len(data_summary.sites) == 1:
            matched_data_site = next(iter(data_summary.sites.keys()))
            default_idx = modes.index("From Uploaded Data")
        elif ref_site is not None:
            default_idx = modes.index(f"Copy from {ref_site.site_name} (+ optional inflation)")

    mode = st.selectbox(
        f"Uncertainty Source for {site_name}",
        options=modes,
        index=default_idx,
        key=f"site_mode_{site_index}",
    )

    if mode.startswith("Copy from") and ref_site is not None:
        cp1, cp2 = st.columns([1.4, 1.0])
        inflation = cp1.slider(
            f"Conservative SD Inflation Factor for {site_name}",
            min_value=0.5,
            max_value=2.0,
            value=1.10,
            step=0.05,
            key=f"site_infl_{site_index}",
            help="Multiply reference site SDs by this factor (e.g., 1.10 = assume 10% higher variability at receiving site).",
        )
        rec_rel_df = float(
            cp2.number_input(
                "Receiving Site Prior Certainty (df)",
                min_value=2.0,
                max_value=1000.0,
                value=8.0,
                step=1.0,
                key=f"site_copy_df_{site_index}",
                help=(
                    "Epistemic certainty about how closely this unmeasured receiving site matches "
                    "the inflated reference SD (keeps Assurance Power honest even if Site A has huge historical df). "
                    "Set >= 1000 to assume exact fixed ratio to Site A."
                ),
            )
        )
        return SiteUncertainty(
            site_name=site_name,
            mean=ref_site.mean,
            run_sd=VarianceComponent(
                sd=ref_site.run_sd.sd * inflation,
                df=rec_rel_df,
                source="copied",
                notes=f"Copied from {ref_site.site_name} × {inflation:.2f}",
            ),
            rep_sd=VarianceComponent(
                sd=ref_site.rep_sd.sd * inflation,
                df=rec_rel_df,
                source="copied",
                notes=f"Copied from {ref_site.site_name} × {inflation:.2f}",
            ),
            source="copied",
            copied_from_site=ref_site.site_name,
            copied_inflation=float(inflation),
        )

    data_site_obj: SiteUncertainty | None = None
    if mode in ("From Uploaded Data", "Mix: Pool Uploaded Data + Manual") and data_summary is not None:
        ds_options = list(data_summary.sites.keys())
        ds_idx = ds_options.index(matched_data_site) if matched_data_site in ds_options else 0
        chosen_ds = st.selectbox(
            f"Map Uploaded Site to {site_name}",
            options=ds_options,
            index=ds_idx,
            key=f"site_ds_map_{site_index}",
        )
        data_site_obj = data_summary.sites[chosen_ds]

    if mode == "From Uploaded Data" and data_site_obj is not None:
        st.caption(
            f"Mean = {data_site_obj.mean:.4g} | "
            f"Run SD = {_analysis_scale_to_display(data_site_obj.run_sd.sd, scale)} (df={data_site_obj.run_sd.df:.1f}) | "
            f"Rep SD = {_analysis_scale_to_display(data_site_obj.rep_sd.sd, scale)} (df={data_site_obj.rep_sd.df:.1f})"
        )
        return SiteUncertainty(
            site_name=site_name,
            mean=data_site_obj.mean,
            run_sd=data_site_obj.run_sd,
            rep_sd=data_site_obj.rep_sd,
            source="data",
            n_observations=data_site_obj.n_observations,
        )

    # Manual or Pooled entry
    input_style = st.radio(
        "Parameterization",
        options=["Split (Between-Run + Repeatability)", "Combined Intermediate Precision"],
        horizontal=True,
        key=f"site_param_style_{site_index}",
    )

    c_mean, c1, c2 = st.columns(3)
    mean_val = c_mean.number_input(
        "Expected Mean",
        value=float(data_site_obj.mean) if data_site_obj else 100.0,
        format="%.4g",
        key=f"site_mean_{site_index}",
    )

    manual_ip_df_override = None
    if input_style.startswith("Split"):
        run_in = c1.number_input(
            f"Between-Run {sd_unit_label}",
            min_value=0.0,
            value=default_run,
            step=0.05,
            format="%.4f",
            key=f"site_run_sd_{site_index}",
            help=(
                "Day-to-day, analyst-to-analyst, or calibration-to-calibration variability between "
                "independent runs within this site. Set to 0 if between-run drift is negligible."
            ),
        )
        run_df = c1.number_input(
            "Between-Run df",
            min_value=1.0,
            max_value=10000.0,
            value=10.0,
            step=1.0,
            key=f"site_run_df_{site_index}",
            help="Degrees of freedom of the historical Between-Run SD estimate (typically number of runs − 1).",
        )
        rep_in = c2.number_input(
            f"Repeatability {sd_unit_label}",
            min_value=0.0,
            value=default_rep,
            step=0.05,
            format="%.4f",
            key=f"site_rep_sd_{site_index}",
            help="Within-run repeatability noise across repeated measurements of the same item inside the same run.",
        )
        rep_df = c2.number_input(
            "Repeatability df",
            min_value=1.0,
            max_value=10000.0,
            value=20.0,
            step=1.0,
            key=f"site_rep_df_{site_index}",
            help="Degrees of freedom of the historical Repeatability SD estimate (e.g., total obs − number of item-run cells).",
        )
        manual_run_vc = VarianceComponent(
            sd=_sd_input_value_to_analysis_scale(run_in, scale),
            df=float(run_df),
            source="manual",
            notes="Manual between-run estimate",
        )
        manual_rep_vc = VarianceComponent(
            sd=_sd_input_value_to_analysis_scale(rep_in, scale),
            df=float(rep_df),
            source="manual",
            notes="Manual repeatability estimate",
        )
    else:
        ip_in = c1.number_input(
            f"Intermediate Precision {sd_unit_label}",
            min_value=0.0,
            value=math.hypot(default_run, default_rep),
            step=0.05,
            format="%.4f",
            key=f"site_ip_sd_{site_index}",
            help="Total within-site reproducibility SD: sqrt(Between-Run SD² + Repeatability SD²).",
        )
        ip_df = c1.number_input(
            "IP Degrees of Freedom (df)",
            min_value=1.0,
            max_value=10000.0,
            value=15.0,
            step=1.0,
            key=f"site_ip_df_{site_index}",
            help="Effective degrees of freedom of the historical Intermediate Precision estimate.",
        )
        run_var_pct = c2.slider(
            "Between-Run Share of Variance (%)",
            min_value=0,
            max_value=95,
            value=50,
            step=5,
            key=f"site_run_share_{site_index}",
            help="Proportion of intermediate precision variance due to run-to-run / analyst-to-analyst effects.",
        )
        ip_analysis = _sd_input_value_to_analysis_scale(ip_in, scale)
        frac = run_var_pct / 100.0
        # Partition total IP df proportionally across run and rep variance shares so
        # Welch-Satterthwaite on the split components preserves total IP df (never doubling it).
        run_df_part = max(float(ip_df) * frac, 1.0) if frac > 0.0 else 1.0
        rep_df_part = max(float(ip_df) * (1.0 - frac), 1.0) if frac < 1.0 else 1.0
        manual_run_vc = VarianceComponent(
            sd=ip_analysis * math.sqrt(frac),
            df=run_df_part,
            source="manual",
            notes=f"Derived from IP ({run_var_pct}% run share)",
        )
        manual_rep_vc = VarianceComponent(
            sd=ip_analysis * math.sqrt(1.0 - frac),
            df=rep_df_part,
            source="manual",
            notes=f"Derived from IP ({100 - run_var_pct}% rep share)",
        )
        manual_ip_df_override: float | None = float(ip_df)

    if mode == "Mix: Pool Uploaded Data + Manual" and data_site_obj is not None:
        pooled_run = pool_variance_components([data_site_obj.run_sd, manual_run_vc], source_label="pooled")
        pooled_rep = pool_variance_components([data_site_obj.rep_sd, manual_rep_vc], source_label="pooled")
        st.caption(
            f"Pooled result → Run SD = {_analysis_scale_to_display(pooled_run.sd, scale)} (df={pooled_run.df:.1f}), "
            f"Rep SD = {_analysis_scale_to_display(pooled_rep.sd, scale)} (df={pooled_rep.df:.1f})"
        )
        return SiteUncertainty(
            site_name=site_name,
            mean=mean_val,
            run_sd=pooled_run,
            rep_sd=pooled_rep,
            source="pooled",
            n_observations=data_site_obj.n_observations,
        )

    return SiteUncertainty(
        site_name=site_name,
        mean=mean_val,
        run_sd=manual_run_vc,
        rep_sd=manual_rep_vc,
        source="manual",
        ip_df_override=manual_ip_df_override,
    )


def _configure_shared_uncertainty(
    scale: str,
    data_summary: DataEstimationSummary | None,
) -> SharedUncertainty:
    """Configure across-item SD and optional site×item interaction SD."""
    is_log = scale == "relative_log"
    sd_unit_label = "%CV" if is_log else "SD"
    has_data_item = bool(
        data_summary is not None and data_summary.shared.item_sd.source == "data"
    )
    has_data_si = bool(
        data_summary is not None and data_summary.shared.site_by_item_sd.source == "data"
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Across-Item (Lot-to-Lot) Variability**")
        item_modes = ["Manual (SD / df)"]
        if has_data_item:
            item_modes.extend(["From Uploaded Data", "Mix: Pool Uploaded Data + Manual"])
        item_mode = st.selectbox(
            "Across-Item Source",
            options=item_modes,
            index=1 if has_data_item else 0,
            key="shared_item_mode",
        )
        if item_mode == "From Uploaded Data" and data_summary is not None:
            item_vc = data_summary.shared.item_sd
            st.caption(
                f"From data: {_analysis_scale_to_display(item_vc.sd, scale)} (df = {item_vc.df:.1f})"
            )
        else:
            sc1, sc2 = st.columns(2)
            in_sd = sc1.number_input(
                f"Across-Item {sd_unit_label}",
                min_value=0.0,
                value=1.8,
                step=0.1,
                format="%.4f",
                key="shared_item_sd",
                help=(
                    "Material-to-material (lot-to-lot) variability across distinct items. "
                    "Cancels out in fully paired transfers; adds directly to error in unpaired transfers."
                ),
            )
            in_df = sc2.number_input(
                "Across-Item df",
                min_value=1.0,
                max_value=10000.0,
                value=10.0,
                step=1.0,
                key="shared_item_df",
                help="Degrees of freedom of the historical Across-Item SD estimate (typically number of lots − 1).",
            )
            manual_item = VarianceComponent(
                sd=_sd_input_value_to_analysis_scale(in_sd, scale),
                df=float(in_df),
                source="manual",
                notes="Manual across-item SD",
            )
            if item_mode.startswith("Mix") and data_summary is not None:
                item_vc = pool_variance_components([data_summary.shared.item_sd, manual_item], source_label="pooled")
                st.caption(
                    f"Pooled: {_analysis_scale_to_display(item_vc.sd, scale)} (df = {item_vc.df:.1f})"
                )
            else:
                item_vc = manual_item

    with c2:
        st.markdown("**Site × Item Interaction (Matrix Effect)**")
        si_modes = ["Manual (SD / df)"]
        if has_data_si:
            si_modes.extend(["From Uploaded Data", "Mix: Pool Uploaded Data + Manual"])
        si_mode = st.selectbox(
            "Site × Item Source",
            options=si_modes,
            index=1 if has_data_si else 0,
            key="shared_si_mode",
            help="Set > 0 if different sites may show slight lot-dependent bias even in a paired design.",
        )
        if si_mode == "From Uploaded Data" and data_summary is not None:
            si_vc = data_summary.shared.site_by_item_sd
            st.caption(
                f"From data: {_analysis_scale_to_display(si_vc.sd, scale)} (df = {si_vc.df:.1f})"
            )
        else:
            sc1, sc2 = st.columns(2)
            in_si_sd = sc1.number_input(
                f"Site × Item {sd_unit_label}",
                min_value=0.0,
                value=0.0,
                step=0.05,
                format="%.4f",
                key="shared_si_sd",
                help="Lot-dependent site bias (matrix effect). Remains in paired transfers and is reduced only by testing more items.",
            )
            in_si_df = sc2.number_input(
                "Site × Item df",
                min_value=1.0,
                max_value=10000.0,
                value=15.0,
                step=1.0,
                key="shared_si_df",
                help="Degrees of freedom of the historical Site × Item interaction SD estimate.",
            )
            manual_si = VarianceComponent(
                sd=_sd_input_value_to_analysis_scale(in_si_sd, scale),
                df=float(in_si_df),
                source="manual",
                notes="Manual site×item interaction SD",
            )
            if si_mode.startswith("Mix") and data_summary is not None:
                si_vc = pool_variance_components(
                    [data_summary.shared.site_by_item_sd, manual_si],
                    source_label="pooled",
                )
                st.caption(
                    f"Pooled: {_analysis_scale_to_display(si_vc.sd, scale)} (df = {si_vc.df:.1f})"
                )
            else:
                si_vc = manual_si

    return SharedUncertainty(item_sd=item_vc, site_by_item_sd=si_vc)


def main() -> None:
    _init_session_state()
    cfg = _render_sidebar()

    st.title("Analytical Method Transfer Planner")
    mode_badge = (
        "Two-Way Transfer (Site A → Site B | TOST)"
        if cfg["transfer_type"] == "two_way"
        else "Three-Way Parallel Transfer (Site A → Site B & Site C | Bayesian LMM)"
    )
    st.caption(f"**{cfg['title']}** · {cfg['method_name']} · {mode_badge}")

    tab_inputs, tab_power, tab_doe, tab_eval, tab_faq = st.tabs(
        [
            "1. Uncertainty & Data Inputs",
            "2. Power Analysis & DoE Optimization",
            "3. Executable DoE & Export",
            "4. Evaluation (TOST & Bayesian LMM)",
            "5. Guides & FAQ",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: UNCERTAINTY & DATA INPUTS
    # ------------------------------------------------------------------
    with tab_inputs:
        _render_terminology_guide()
        render_tab1_math_methods()
        data_summary = _render_data_upload_section(
            scale=cfg["scale"],
            default_site_name=cfg["site_names"][0],
        )

        st.divider()
        st.markdown("### Site-Level Uncertainty Specification")
        sites: dict[str, SiteUncertainty] = {}
        site_cols = st.columns(len(cfg["site_names"]))
        ref_site_obj: SiteUncertainty | None = None

        for idx, (col, sname) in enumerate(zip(site_cols, cfg["site_names"])):
            with col:
                with st.container(border=True):
                    role_tag = "Reference / Sending" if idx == 0 else f"Receiving {idx}"
                    st.markdown(f"#### {sname}  \n*{role_tag}*")
                    su = _configure_site_uncertainty(
                        site_name=sname,
                        site_index=idx,
                        scale=cfg["scale"],
                        data_summary=data_summary,
                        ref_site=ref_site_obj if idx > 0 else None,
                    )
                    sites[sname] = su
                    if idx == 0:
                        ref_site_obj = su

        st.markdown("### Across-Item & Interaction Uncertainty")
        with st.container(border=True):
            shared_unc = _configure_shared_uncertainty(
                scale=cfg["scale"],
                data_summary=data_summary,
            )

        st.plotly_chart(
            plot_variance_breakdown(sites=sites, shared=shared_unc, scale=cfg["scale"]),
            width="stretch",
        )

    # ------------------------------------------------------------------
    # TAB 2: POWER ANALYSIS & DOE OPTIMIZATION
    # ------------------------------------------------------------------
    with tab_power:
        left_col, right_col = st.columns([1.05, 1.35], gap="large")

        with left_col:
            st.markdown("### Acceptance Criteria & Hyperparameters")
            with st.container(border=True):
                if cfg["scale"] == "absolute":
                    sym_margin = st.checkbox("Symmetric Equivalence Margin (±Δ)", value=True)
                    if sym_margin:
                        delta_val = st.number_input(
                            f"Equivalence Margin Δ ({cfg['analyte_unit'] or 'units'})",
                            min_value=0.001,
                            value=2.0,
                            step=0.1,
                            format="%.4g",
                        )
                        lower_margin = -float(delta_val)
                        upper_margin = float(delta_val)
                    else:
                        mc1, mc2 = st.columns(2)
                        lower_margin = float(
                            mc1.number_input("Lower Margin (L)", value=-2.0, step=0.1, format="%.4g")
                        )
                        upper_margin = float(
                            mc2.number_input("Upper Margin (U)", value=2.0, step=0.1, format="%.4g")
                        )
                    bias_b = float(
                        st.number_input(
                            f"Assumed True Bias: {cfg['site_names'][1]} − {cfg['site_names'][0]}",
                            value=0.0,
                            step=0.1,
                            format="%.4g",
                            help="Expected true mean shift under the alternative hypothesis (0 = no bias).",
                        )
                    )
                    bias_c = 0.0
                    if cfg["transfer_type"] == "three_way":
                        bias_c = float(
                            st.number_input(
                                f"Assumed True Bias: {cfg['site_names'][2]} − {cfg['site_names'][0]}",
                                value=0.0,
                                step=0.1,
                                format="%.4g",
                            )
                        )
                else:
                    use_recip = st.checkbox(
                        "Use symmetric log-ratio bounds (e.g., 95% to 1/0.95 = 105.26%)",
                        value=True,
                    )
                    if use_recip:
                        pct_margin = st.number_input(
                            "Relative Equivalence Margin (%)",
                            min_value=0.1,
                            max_value=50.0,
                            value=5.0,
                            step=0.5,
                        )
                        lower_margin, upper_margin = pct_margin_to_log_bounds(
                            -pct_margin, pct_margin, use_reciprocal_upper=True
                        )
                    else:
                        mc1, mc2 = st.columns(2)
                        lo_pct = mc1.number_input("Lower Margin (%)", value=-5.0, max_value=-0.1, step=0.5)
                        hi_pct = mc2.number_input("Upper Margin (%)", value=5.0, min_value=0.1, step=0.5)
                        lower_margin, upper_margin = pct_margin_to_log_bounds(
                            lo_pct, hi_pct, use_reciprocal_upper=False
                        )
                    st.caption(f"Log-scale bounds: [{lower_margin:.4f}, {upper_margin:.4f}]")
                    bias_b_pct = st.number_input(
                        f"Assumed Relative Bias: {cfg['site_names'][1]} vs {cfg['site_names'][0]} (%)",
                        value=0.0,
                        min_value=-40.0,
                        max_value=60.0,
                        step=0.5,
                    )
                    bias_b = math.log(1.0 + bias_b_pct / 100.0)
                    bias_c = 0.0
                    if cfg["transfer_type"] == "three_way":
                        bias_c_pct = st.number_input(
                            f"Assumed Relative Bias: {cfg['site_names'][2]} vs {cfg['site_names'][0]} (%)",
                            value=0.0,
                            min_value=-40.0,
                            max_value=60.0,
                            step=0.5,
                        )
                        bias_c = math.log(1.0 + bias_c_pct / 100.0)

                if upper_margin <= lower_margin:
                    st.error("Upper equivalence margin must be greater than lower margin.")
                    st.stop()

                target_power = st.slider(
                    "Target Power (%)",
                    min_value=50,
                    max_value=99,
                    value=85,
                    step=1,
                ) / 100.0

                alpha = 0.05
                three_way_mode = "vs_reference"
                rope_thresh = 0.95
                prior_bias_sd: float | None = None
                n_mc_sims = 2000

                if cfg["transfer_type"] == "two_way":
                    alpha = st.number_input(
                        "TOST One-Sided α",
                        min_value=0.005,
                        max_value=0.20,
                        value=0.05,
                        step=0.005,
                        format="%.3f",
                        help="α = 0.05 corresponds to a 90% two-sided confidence interval inside [L, U].",
                    )
                else:
                    comp_choice = st.radio(
                        "3-Way Comparison Scope",
                        options=[
                            "vs Reference only (B vs A, C vs A)",
                            "All Pairwise (B vs A, C vs A, and C vs B)",
                        ],
                        index=0,
                    )
                    three_way_mode = (
                        "vs_reference" if comp_choice.startswith("vs Reference") else "all_pairwise"
                    )
                    rope_thresh = st.slider(
                        "ROPE Posterior Probability Threshold",
                        min_value=0.80,
                        max_value=0.99,
                        value=0.95,
                        step=0.01,
                        help="Declare equivalence when P(L < δ < U | data) ≥ threshold for every required contrast.",
                    )
                    use_auto_prior = st.checkbox(
                        "Auto Weakly Informative Prior on Site Bias (τ = 2·Δ)",
                        value=True,
                    )
                    if not use_auto_prior:
                        prior_bias_sd = float(
                            st.number_input(
                                "Custom Prior SD on Site Bias (τ, analysis scale)",
                                min_value=0.001,
                                value=max(abs(lower_margin), abs(upper_margin)) * 2.0,
                                format="%.4g",
                            )
                        )
                    n_mc_sims = int(
                        st.select_slider(
                            "Monte Carlo Simulation Trials",
                            options=[500, 1000, 2000, 3000, 5000],
                            value=2000,
                        )
                    )

                st.divider()
                include_prec = st.checkbox(
                    "Include Precision / SD Ratio Comparability Check",
                    value=False,
                    help="Also require receiving site intermediate precision SD / reference site SD < R_max.",
                )
                max_sd_ratio = 1.5
                prec_alpha = 0.05
                if include_prec:
                    pc1, pc2 = st.columns(2)
                    max_sd_ratio = float(
                        pc1.number_input(
                            "Max SD Ratio (R_max)",
                            min_value=1.05,
                            max_value=5.0,
                            value=1.50,
                            step=0.05,
                        )
                    )
                    prec_alpha = float(
                        pc2.number_input(
                            "Precision α",
                            min_value=0.005,
                            max_value=0.20,
                            value=0.05,
                            step=0.005,
                            format="%.3f",
                        )
                    )

                use_assurance = st.checkbox(
                    "Propagate Historical df Uncertainty (Assurance Power)",
                    value=True,
                    help=(
                        "Integrates power over the Scaled-Inv-χ² uncertainty of historical SD estimates "
                        "given their degrees of freedom (df). More realistic than plug-in power when df is small."
                    ),
                )

            criteria = EquivalenceCriteria(
                transfer_type=cfg["transfer_type"],
                scale=cfg["scale"],
                lower_margin=lower_margin,
                upper_margin=upper_margin,
                expected_bias_b=bias_b,
                expected_bias_c=bias_c,
                target_power=target_power,
                alpha=float(alpha),
                three_way_mode=three_way_mode,  # type: ignore[arg-type]
                rope_prob_threshold=float(rope_thresh),
                prior_bias_sd=prior_bias_sd,
                include_precision_check=include_prec,
                max_sd_ratio=max_sd_ratio,
                precision_alpha=prec_alpha,
                use_assurance_power=use_assurance,
                n_mc_sims=n_mc_sims,
            )

        with right_col:
            st.markdown("### Candidate Experimental Design (DoE)")
            _render_terminology_guide()
            render_tab2_math_methods()
            with st.container(border=True):
                dc1, dc2 = st.columns(2)
                pairing_choice = dc1.radio(
                    "Item Pairing Across Sites",
                    options=[
                        "Paired / Crossed (same lots at all sites)",
                        "Unpaired (independent lots per site)",
                    ],
                    index=0,
                    help="Paired designs cancel out across-item variability in site bias comparisons.",
                )
                pairing = "paired" if pairing_choice.startswith("Paired") else "unpaired"

                run_struct_choice = dc2.radio(
                    "Run / Analyst Structure",
                    options=[
                        "Crossed (each run tests all items)",
                        "Nested (independent runs per item)",
                    ],
                    index=0,
                    help=(
                        "Crossed: e.g., 3 analytical runs/days at each site, each measuring all lots. "
                        "Nested: each lot gets its own independent runs."
                    ),
                )
                run_structure = "crossed" if run_struct_choice.startswith("Crossed") else "nested"

                unbalanced_mode = st.checkbox(
                    "Unbalanced / Site-Specific Design (different items, runs, or replicates per site)",
                    value=bool(st.session_state["design_unbalanced"]),
                    key="ui_design_unbalanced",
                    help=(
                        "Enable when sites have different logistical capacities (e.g., Site A measures more "
                        "items, runs, or replicates than Site B or C). In paired mode, items Lot-01..Lot-min "
                        "are shared across all sites."
                    ),
                )
                st.session_state["design_unbalanced"] = unbalanced_mode

                run_label_suffix = " (per site)" if run_structure == "crossed" else " (per item)"
                site_designs_map: dict[str, SiteDesignSpec] = {}
                overrides_store: dict[str, dict[str, int]] = st.session_state["site_design_overrides"]

                items_help = (
                    "Number of distinct physical items/lots/batches measured at each site. "
                    "In Paired mode, the same lots (Lot-01..Lot-N) are shared across all sites."
                )
                runs_help = (
                    "Number of independent analytical runs (days, calibrations, instruments, or analysts). "
                    "You can set this to 1 for single-day/single-run execution, but if Between-Run SD > 0, "
                    "between-run drift cannot be estimated or averaged out from a single run."
                )
                reps_help = (
                    "Number of repeat measurements/preparations of the same item within each run "
                    "(under repeatability conditions: same day, analyst, and calibration)."
                )

                if not unbalanced_mode:
                    sc1, sc2, sc3 = st.columns(3)
                    n_items = int(
                        sc1.number_input(
                            "Items / Lots per Site",
                            min_value=1,
                            max_value=50,
                            value=int(st.session_state["design_n_items"]),
                            step=1,
                            key="ui_n_items",
                            help=items_help,
                        )
                    )
                    n_runs = int(
                        sc2.number_input(
                            f"Runs / Analysts{run_label_suffix}",
                            min_value=1,
                            max_value=30,
                            value=int(st.session_state["design_n_runs"]),
                            step=1,
                            key="ui_n_runs",
                            help=runs_help,
                        )
                    )
                    n_reps = int(
                        sc3.number_input(
                            "Replicates per Item-Run",
                            min_value=1,
                            max_value=20,
                            value=int(st.session_state["design_n_reps"]),
                            step=1,
                            key="ui_n_reps",
                            help=reps_help,
                        )
                    )
                    st.session_state["design_n_items"] = n_items
                    st.session_state["design_n_runs"] = n_runs
                    st.session_state["design_n_reps"] = n_reps
                else:
                    st.caption(
                        "Configure Items, Runs, and Replicates independently for each site:"
                    )
                    for s_idx, sname in enumerate(cfg["site_names"]):
                        prev = overrides_store.get(
                            sname,
                            {
                                "n_items": int(st.session_state["design_n_items"]),
                                "n_runs": int(st.session_state["design_n_runs"]),
                                "n_reps": int(st.session_state["design_n_reps"]),
                            },
                        )
                        u_lbl, u1, u2, u3, u_tot = st.columns([1.15, 1.0, 1.0, 1.0, 0.75])
                        role_str = "Ref" if s_idx == 0 else f"Rec {s_idx}"
                        u_lbl.markdown(f"**{sname}**  \n*{role_str}*")
                        si_items = int(
                            u1.number_input(
                                "Items",
                                min_value=1,
                                max_value=50,
                                value=int(prev["n_items"]),
                                step=1,
                                key=f"ui_unbal_items_{s_idx}",
                                help=items_help if s_idx == 0 else None,
                            )
                        )
                        si_runs = int(
                            u2.number_input(
                                "Runs",
                                min_value=1,
                                max_value=30,
                                value=int(prev["n_runs"]),
                                step=1,
                                key=f"ui_unbal_runs_{s_idx}",
                                help=runs_help if s_idx == 0 else None,
                            )
                        )
                        si_reps = int(
                            u3.number_input(
                                "Reps",
                                min_value=1,
                                max_value=20,
                                value=int(prev["n_reps"]),
                                step=1,
                                key=f"ui_unbal_reps_{s_idx}",
                                help=reps_help if s_idx == 0 else None,
                            )
                        )
                        sp = SiteDesignSpec(n_items=si_items, n_runs=si_runs, n_reps=si_reps)
                        site_designs_map[sname] = sp
                        overrides_store[sname] = {
                            "n_items": si_items,
                            "n_runs": si_runs,
                            "n_reps": si_reps,
                        }
                        u_tot.metric("Obs", f"{sp.observations}")

                    # Keep fallback scalars aligned with Reference Site A
                    ref_sp = site_designs_map[cfg["site_names"][0]]
                    n_items, n_runs, n_reps = ref_sp.n_items, ref_sp.n_runs, ref_sp.n_reps

                    if pairing == "paired":
                        shared_cnt = min(sp.n_items for sp in site_designs_map.values())
                        max_cnt = max(sp.n_items for sp in site_designs_map.values())
                        if shared_cnt == max_cnt:
                            st.caption(
                                f"Paired overlap: all sites share the same **{shared_cnt}** items (`Lot-01` to `Lot-{shared_cnt:02d}`)."
                            )
                        else:
                            extra_parts = [
                                f"{sn}: +{sp.n_items - shared_cnt}"
                                for sn, sp in site_designs_map.items()
                                if sp.n_items > shared_cnt
                            ]
                            st.caption(
                                f"Partial paired overlap: **`Lot-01` to `Lot-{shared_cnt:02d}`** ({shared_cnt} items) are shared across all sites; "
                                f"additional single/subset-site items ({', '.join(extra_parts)}) are combined via exact GLS."
                            )

            design = DesignSpec(
                n_items=n_items,
                n_runs=n_runs,
                n_reps=n_reps,
                pairing=pairing,  # type: ignore[arg-type]
                run_structure=run_structure,  # type: ignore[arg-type]
                unbalanced=unbalanced_mode,
                site_designs=site_designs_map,
            )

            power_res = analyze_power(sites=sites, shared=shared_unc, criteria=criteria, design=design)
            n_sites = len(cfg["site_names"])

            # KPI Metrics
            m1, m2, m3, m4 = st.columns(4)
            delta_vs_target = (power_res.joint_power - target_power) * 100.0
            m1.metric(
                "Overall Joint Power",
                f"{power_res.joint_power:.1%}",
                delta=f"{delta_vs_target:+.1f}% vs target",
                delta_color="normal",
            )
            m2.metric(
                "Conditional Power",
                f"{power_res.conditional_power:.1%}",
                help="Mean equivalence power evaluated at point estimates of SDs.",
            )
            tot_obs = design.total_observations(n_sites, cfg["site_names"])
            tot_lots = design.total_unique_items(n_sites, cfg["site_names"])
            if design.unbalanced:
                obs_breakdown = " · ".join(
                    f"{s}: {design.for_site(s).observations}" for s in cfg["site_names"]
                )
                obs_delta_text = f"{obs_breakdown} ({tot_lots} lots)"
            else:
                obs_delta_text = f"{design.observations_per_site}/site · {tot_lots} lots"
            m3.metric(
                "Total Measurements",
                f"{tot_obs}",
                delta=obs_delta_text,
                delta_color="off",
            )
            m4.metric(
                "Boundary False Equiv.",
                f"{(power_res.boundary_false_equiv_rate or 0.0):.2%}",
                help="Probability of declaring equivalence when true bias sits right on the equivalence margin.",
            )

            if power_res.joint_power >= target_power:
                st.success(
                    f"Design meets the **{target_power:.0%}** target power "
                    f"(Joint Power = **{power_res.joint_power:.1%}**)."
                )
            else:
                st.warning(
                    f"Design is below the **{target_power:.0%}** target power "
                    f"(Joint Power = **{power_res.joint_power:.1%}**). Increase Runs, Items, or Replicates, "
                    f"or run the DoE Grid Search below."
                )

            for note in power_res.notes:
                st.warning(note)

            # Per-comparison summary table
            comp_rows = []
            for comp_name, se_val in power_res.se_by_comparison.items():
                comp_rows.append(
                    {
                        "Comparison": comp_name,
                        "Planned SE": _analysis_scale_to_display(se_val, cfg["scale"]),
                        "Effective df": round(power_res.df_by_comparison[comp_name], 1),
                        "Mean Power": f"{power_res.power_by_comparison[comp_name]:.1%}",
                    }
                )
            st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

            # Charts
            chart_tab1, chart_tab2, chart_tab3 = st.tabs(
                ["Operating Characteristic Curve", "Variance Budget (Power Drivers)", "Criterion Breakdown"]
            )
            with chart_tab1:
                curve_df = generate_power_curve_vs_bias(
                    sites=sites, shared=shared_unc, criteria=criteria, design=design
                )
                st.plotly_chart(
                    plot_power_curve_vs_bias(curve_df, criteria, analyte_unit=cfg["analyte_unit"]),
                    width="stretch",
                )
            with chart_tab2:
                budget_df = compute_contrast_variance_budget(
                    sites=sites, shared=shared_unc, criteria=criteria, design=design
                )
                st.plotly_chart(plot_variance_budget(budget_df), width="stretch")
                # Highlight the dominant variance driver across comparisons
                driver_cols = ["Between-Run (%)", "Repeatability (%)", "Site × Item (%)", "Across-Item (%)"]
                avg_shares = {c_lbl.replace(" (%)", ""): float(budget_df[c_lbl].mean()) for c_lbl in driver_cols}
                top_driver, top_pct = max(avg_shares.items(), key=lambda kv: kv[1])
                if top_pct > 0:
                    lever_hint = {
                        "Between-Run": "increasing **Runs / Analysts** will give the largest power gain",
                        "Repeatability": "increasing **Replicates**, **Runs**, or **Items** will reduce this error",
                        "Site × Item": "only testing **more distinct Items / Lots** will reduce this component",
                        "Across-Item": "switching to **Paired items** or adding **more Items / Lots** will give the largest gain",
                    }[top_driver]
                    st.info(
                        f"**Primary Variance Driver:** **{top_driver}** accounts for ~**{top_pct:.1f}%** of "
                        f"planned $\\text{{Var}}(\\hat{{\\delta}})$ — {lever_hint}."
                    )
                disp_budget = budget_df.copy()
                disp_budget["Planned SE"] = disp_budget["Planned SE"].map(
                    lambda v: _analysis_scale_to_display(v, cfg["scale"])
                )
                for dc in driver_cols:
                    disp_budget[dc] = disp_budget[dc].map(lambda v: f"{v:.1f}%")
                st.dataframe(
                    disp_budget[["Comparison", "Planned SE"] + driver_cols],
                    width="stretch",
                    hide_index=True,
                )
            with chart_tab3:
                st.plotly_chart(
                    plot_comparison_power_bars(power_res, target_power=target_power),
                    width="stretch",
                )

        # Automated DoE Grid Search
        st.divider()
        st.markdown("### DoE Sample Size Search & Sensitivity Heatmap")
        st.caption(
            "Sweep combinations of Items, Runs, and Replicates to identify the minimum-effort design meeting your target power."
        )
        search_scope_choice = st.radio(
            "Search Scope",
            options=[
                "Optimize all sites equally (balanced)",
                f"Optimize Receiving Site(s) only (keep {cfg['site_names'][0]} fixed at current counts)",
            ],
            index=1 if unbalanced_mode else 0,
            horizontal=True,
        )
        optimize_scope = (
            "all_sites" if search_scope_choice.startswith("Optimize all") else "receiving_only"
        )

        g1, g2, g3, g4 = st.columns([1, 1, 1, 0.9])
        item_min, item_max = g1.slider("Items Range", 1, 15, (2, 6))
        run_min, run_max = g2.slider("Runs Range", 1, 10, (2, 5))
        rep_min, rep_max = g3.slider("Replicates Range", 1, 6, (1, 3))
        run_search = g4.button("Run DoE Search", type="primary", width="stretch")

        if run_search:
            with st.spinner("Evaluating candidate designs..."):
                grid_df = search_candidate_designs(
                    sites=sites,
                    shared=shared_unc,
                    criteria=criteria,
                    base_design=design,
                    item_range=range(item_min, item_max + 1),
                    run_range=range(run_min, run_max + 1),
                    rep_range=range(rep_min, rep_max + 1),
                    optimize_scope=optimize_scope,  # type: ignore[arg-type]
                )
                st.session_state["grid_search_df"] = grid_df

        grid_df = st.session_state.get("grid_search_df")
        if grid_df is not None and not grid_df.empty:
            passing = grid_df.loc[grid_df["meets_target"]]
            grid_scope = (
                str(grid_df["optimize_scope"].iloc[0])
                if "optimize_scope" in grid_df.columns
                else "all_sites"
            )
            hc1, hc2 = st.columns([1.2, 1.0])
            with hc1:
                rep_choices = sorted(grid_df["n_reps"].unique().tolist())
                sel_rep = st.selectbox(
                    "Heatmap Replicates Slice",
                    options=rep_choices,
                    index=min(len(rep_choices) - 1, 1),
                )
                st.plotly_chart(
                    plot_design_grid_heatmap(grid_df, fixed_reps=int(sel_rep), target_power=target_power),
                    width="stretch",
                )
            with hc2:
                st.markdown("**Top Recommended Designs**")
                if not passing.empty:
                    top = passing.iloc[0]
                    scope_note = (
                        f" (Receiving site(s), keeping {cfg['site_names'][0]} fixed)"
                        if grid_scope == "receiving_only"
                        else ""
                    )
                    st.info(
                        f"**Most Efficient Design Passing Target{scope_note}:** "
                        f"**{int(top['n_items'])} items × {int(top['n_runs'])} runs × {int(top['n_reps'])} reps** "
                        f"({int(top['total_obs'])} total obs, Joint Power = **{top['joint_power']:.1%}**)"
                    )
                    if st.button("Apply Top Recommended Design", width="stretch"):
                        # Clear cached widget keys so inputs pick up the newly applied values cleanly
                        for wk in list(st.session_state.keys()):
                            if wk.startswith(("ui_n_", "ui_unbal_", "ui_design_unbalanced")):
                                del st.session_state[wk]
                        if grid_scope == "receiving_only":
                            ref_name = cfg["site_names"][0]
                            ref_curr = design.for_site(ref_name)
                            st.session_state["design_unbalanced"] = True
                            st.session_state["site_design_overrides"][ref_name] = {
                                "n_items": ref_curr.n_items,
                                "n_runs": ref_curr.n_runs,
                                "n_reps": ref_curr.n_reps,
                            }
                            for rec_name in cfg["site_names"][1:]:
                                st.session_state["site_design_overrides"][rec_name] = {
                                    "n_items": int(top["n_items"]),
                                    "n_runs": int(top["n_runs"]),
                                    "n_reps": int(top["n_reps"]),
                                }
                        else:
                            st.session_state["design_unbalanced"] = False
                            st.session_state["design_n_items"] = int(top["n_items"])
                            st.session_state["design_n_runs"] = int(top["n_runs"])
                            st.session_state["design_n_reps"] = int(top["n_reps"])
                        st.rerun()
                else:
                    st.warning("No design in this grid reached the target power. Expand the search ranges.")

                disp_cols = [
                    "n_items",
                    "n_runs",
                    "n_reps",
                    "total_obs",
                    "conditional_power",
                    "assurance_power",
                    "joint_power",
                    "meets_target",
                ]
                disp_df = grid_df[disp_cols].head(12).copy()
                for pc in ("conditional_power", "assurance_power", "joint_power"):
                    disp_df[pc] = (disp_df[pc] * 100.0).map(lambda x: f"{x:.1f}%")
                st.dataframe(disp_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: EXECUTABLE DOE & EXPORT
    # ------------------------------------------------------------------
    with tab_doe:
        st.markdown("### Executable DoE Run-Sheet & Protocol Export")
        ec1, ec2, ec3, ec4 = st.columns(4)
        item_prefix = ec1.text_input(
            "Item / Lot Prefix",
            value="Lot",
            help="Label prefix for physical test materials in the run-sheet (e.g., Lot-01, Batch-01, Sample-01).",
        )
        run_prefix = ec2.text_input(
            "Run Prefix",
            value="Run",
            help="Label prefix for independent analytical runs/days/sessions (e.g., Run-01, Day-01).",
        )
        analyst_str = ec3.text_input(
            "Analyst Names (comma-separated, optional)",
            value="Analyst 1, Analyst 2",
            help="Assigned cyclically across runs in the generated run-sheet.",
        )
        rand_seed = int(
            ec4.number_input(
                "Randomization Seed",
                min_value=0,
                max_value=999999,
                value=42,
                help="Fixed seed for reproducible within-run execution order randomization.",
            )
        )

        rc1, rc2 = st.columns([1, 2])
        randomize_runs = rc1.checkbox("Randomize execution order within each run", value=True)
        study_notes = rc2.text_input(
            "Protocol Notes (optional)",
            value="Ensure blinded sample preparation and balanced equipment calibration prior to Run-01.",
        )

        final_design = DesignSpec(
            n_items=design.n_items,
            n_runs=design.n_runs,
            n_reps=design.n_reps,
            pairing=design.pairing,
            run_structure=design.run_structure,
            item_prefix=item_prefix.strip() or "Lot",
            run_prefix=run_prefix.strip() or "Run",
            analyst_names=[a.strip() for a in analyst_str.split(",") if a.strip()],
            unbalanced=design.unbalanced,
            site_designs=design.site_designs,
        )

        plan = TransferPlan.create(
            title=cfg["title"],
            method_name=cfg["method_name"],
            analyte_unit=cfg["analyte_unit"],
            transfer_type=cfg["transfer_type"],
            sites=sites,
            shared_uncertainty=shared_unc,
            criteria=criteria,
            design=final_design,
            power_result=power_res,
            notes=study_notes,
        )

        run_sheet = generate_doe_run_sheet(
            plan=plan,
            randomize_within_run=randomize_runs,
            seed=rand_seed,
        )
        alloc_table = build_sample_allocation_table(run_sheet)
        protocol_md = generate_protocol_markdown(plan=plan, run_sheet=run_sheet)
        excel_bytes = export_doe_to_excel_bytes(plan=plan, run_sheet=run_sheet)
        csv_bytes = run_sheet.to_csv(index=False).encode("utf-8")
        plan_json_bytes = plan.to_json().encode("utf-8")

        # Download Action Bar
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button(
            "📥 Excel Workbook (.xlsx)",
            data=excel_bytes,
            file_name=f"{plan.plan_id}_DoE_Workbook.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            width="stretch",
        )
        d2.download_button(
            "📄 Master Run-Sheet (.csv)",
            data=csv_bytes,
            file_name=f"{plan.plan_id}_RunSheet.csv",
            mime="text/csv",
            width="stretch",
        )
        d3.download_button(
            "📝 Protocol Summary (.md)",
            data=protocol_md.encode("utf-8"),
            file_name=f"{plan.plan_id}_Protocol.md",
            mime="text/markdown",
            width="stretch",
        )
        d4.download_button(
            "🔗 Transfer Plan (.json)",
            data=plan_json_bytes,
            file_name=f"{plan.plan_id}_Plan.json",
            mime="application/json",
            width="stretch",
            help="Save this JSON plan to load directly into Step 2 (Evaluation) once results return.",
        )

        st.divider()
        sub_t1, sub_t2, sub_t3 = st.tabs(
            ["Randomized Run-Sheet", "Sample / Lot Allocation", "Protocol Summary Preview"]
        )
        with sub_t1:
            site_filter = st.multiselect(
                "Filter Sites",
                options=cfg["site_names"],
                default=cfg["site_names"],
            )
            filtered_rs = run_sheet.loc[run_sheet["site"].isin(site_filter)]
            st.dataframe(filtered_rs, width="stretch", hide_index=True)
        with sub_t2:
            st.caption("Number of aliquots / measurements needed per item at each participating site.")
            st.dataframe(alloc_table, width="stretch", hide_index=True)
        with sub_t3:
            st.markdown(protocol_md)

    # ------------------------------------------------------------------
    # TAB 4: EVALUATION (TWO-WAY TOST & THREE-WAY BAYESIAN LMM)
    # ------------------------------------------------------------------
    with tab_eval:
        st.markdown("### Method Transfer Evaluation")
        st.caption(
            "Execute the pre-specified **Two-Way Hierarchical TOST** or **Three-Way Bayesian LMM** "
            "once your planned DoE measurements have arrived."
        )
        render_tab4_math_methods()

        # 1. Select Plan Source
        plan_source = st.radio(
            "Transfer Plan Source",
            options=[
                "Use Active Plan from Tabs 1–3",
                "Upload Saved Transfer Plan (.json)",
            ],
            horizontal=True,
            key="eval_plan_source",
        )
        active_eval_plan: TransferPlan | None = plan
        if plan_source.startswith("Upload"):
            plan_upload = st.file_uploader(
                "Upload Saved Transfer Plan (.json)",
                type=["json"],
                key="eval_plan_up",
            )
            if plan_upload is not None:
                try:
                    active_eval_plan = TransferPlan.from_json(plan_upload.getvalue().decode("utf-8"))
                    st.success(f"Loaded Plan `{active_eval_plan.plan_id}` — **{active_eval_plan.title}**")
                except Exception as exc:
                    st.error(f"Could not parse Transfer Plan JSON: {exc}")
                    active_eval_plan = None
            else:
                active_eval_plan = None

        if active_eval_plan is None:
            st.info("Upload a saved `.json` Transfer Plan (or switch to the Active Plan) to begin evaluation.")
        else:
            eval_method_lbl = (
                f"Two-Way Hierarchical REML TOST (α = {active_eval_plan.criteria.alpha:.3f}, "
                f"{100 * (1 - 2 * active_eval_plan.criteria.alpha):.0f}% CI)"
                if active_eval_plan.transfer_type == "two_way"
                else (
                    f"Three-Way Bayesian LMM (PyMC NUTS + ArviZ, ROPE P ≥ {active_eval_plan.criteria.rope_prob_threshold:.0%}, "
                    f"{'All Pairwise' if active_eval_plan.criteria.three_way_mode == 'all_pairwise' else 'vs Reference'})"
                )
            )
            eval_sites = list(active_eval_plan.sites.keys())
            with st.container(border=True):
                ec_a, ec_b, ec_c = st.columns([1.4, 1.4, 1.0])
                ec_a.markdown(f"**Method:** {eval_method_lbl}")
                ec_b.markdown(f"**Equivalence Margin:** {format_margin_display(active_eval_plan)}")
                prec_tag = (
                    f"Enabled (R_max = {active_eval_plan.criteria.max_sd_ratio:.2f}x)"
                    if active_eval_plan.criteria.include_precision_check
                    else "Disabled"
                )
                ec_c.markdown(f"**Precision Check:** {prec_tag}")

            # 2. Load or Simulate Completed Experimental Data
            st.markdown("#### Completed Experimental Run-Sheet")
            up_col, sim_col = st.columns([1.25, 1.0], gap="large")
            with up_col:
                data_upload = st.file_uploader(
                    "Upload Completed Run-Sheet (.csv, .tsv, or .xlsx workbook)",
                    type=["csv", "tsv", "xlsx", "xls"],
                    key="eval_data_up",
                    help="Excel workbooks exported from Tab 3 are automatically read from `Master_Run_Sheet`.",
                )
                if data_upload is not None:
                    try:
                        loaded_rs = load_completed_run_sheet(data_upload.getvalue(), data_upload.name)
                        st.session_state["eval_df"] = loaded_rs
                        st.session_state["eval_source_label"] = data_upload.name
                    except Exception as exc:
                        st.error(f"Could not read experimental file: {exc}")

            with sim_col:
                with st.container(border=True):
                    st.markdown("**Or Simulate Demo Data (for testing)**")
                    st.caption("Generates realistic completed measurements matching the active plan.")
                    sim_b1, sim_b2 = st.columns(2)
                    half_margin = 0.5 * (
                        active_eval_plan.criteria.upper_margin - active_eval_plan.criteria.lower_margin
                    )
                    if sim_b1.button("Simulate Equivalent (Pass)", width="stretch", key="btn_sim_pass"):
                        sim_df = simulate_completed_experiment(
                            plan=active_eval_plan,
                            true_bias_b=0.05 * half_margin,
                            true_bias_c=-0.05 * half_margin,
                            seed=2026,
                        )
                        st.session_state["eval_df"] = sim_df
                        st.session_state["eval_source_label"] = "Simulated Equivalent Run-Sheet"
                        st.session_state["eval_result"] = None
                    if sim_b2.button("Simulate Biased (Fail)", width="stretch", key="btn_sim_fail"):
                        sim_df = simulate_completed_experiment(
                            plan=active_eval_plan,
                            true_bias_b=1.25 * active_eval_plan.criteria.upper_margin,
                            true_bias_c=0.10 * half_margin,
                            seed=2027,
                        )
                        st.session_state["eval_df"] = sim_df
                        st.session_state["eval_source_label"] = "Simulated Biased Run-Sheet"
                        st.session_state["eval_result"] = None

            eval_raw_df: pd.DataFrame | None = st.session_state.get("eval_df")
            if eval_raw_df is not None:
                st.success(
                    f"Active Evaluation Dataset: **{st.session_state.get('eval_source_label', 'Loaded Data')}** "
                    f"({len(eval_raw_df)} rows)"
                )

                # Column mapping if uploaded file doesn't use the standard DoE column names
                req_cols = ("site", "item_id", "run_id", "replicate", "observed_value")
                missing_std = [c for c in req_cols if c not in eval_raw_df.columns]
                eval_ready_df = eval_raw_df.copy()

                if missing_std:
                    with st.expander("Map Columns to Evaluation Schema", expanded=True):
                        st.warning(
                            f"Standard DoE columns missing ({', '.join(missing_std)}). Map your columns below:"
                        )
                        det = auto_detect_columns(eval_raw_df)
                        all_cols = list(eval_raw_df.columns)
                        none_opt = "(Auto-assign single level)"
                        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
                        col_site = mc1.selectbox(
                            "Site *",
                            options=all_cols,
                            index=all_cols.index(det["site"]) if det["site"] in all_cols else 0,
                            key="eval_map_site",
                        )
                        col_val = mc2.selectbox(
                            "Observed Value *",
                            options=all_cols,
                            index=all_cols.index(det["value"]) if det["value"] in all_cols else 0,
                            key="eval_map_val",
                        )
                        opt_cols = [none_opt] + all_cols
                        col_item = mc3.selectbox(
                            "Item / Lot",
                            options=opt_cols,
                            index=opt_cols.index(det["item"]) if det["item"] in opt_cols else 0,
                            key="eval_map_item",
                        )
                        col_run = mc4.selectbox(
                            "Run / Analyst",
                            options=opt_cols,
                            index=opt_cols.index(det["run"]) if det["run"] in opt_cols else 0,
                            key="eval_map_run",
                        )
                        col_rep = mc5.selectbox(
                            "Replicate",
                            options=opt_cols,
                            index=0,
                            key="eval_map_rep",
                        )
                        eval_ready_df = pd.DataFrame(
                            {
                                "site": eval_raw_df[col_site],
                                "observed_value": eval_raw_df[col_val],
                                "item_id": (
                                    eval_raw_df[col_item]
                                    if col_item != none_opt
                                    else "Item-01"
                                ),
                                "run_id": (
                                    eval_raw_df[col_run] if col_run != none_opt else "Run-01"
                                ),
                                "replicate": (
                                    eval_raw_df[col_rep] if col_rep != none_opt else 1
                                ),
                            }
                        )

                with st.expander("Preview Observed Run-Sheet", expanded=False):
                    st.dataframe(eval_ready_df.head(25), width="stretch", hide_index=True)

                # Model & Sampler Settings (residual variance model for both 2-way & 3-way + PyMC NUTS for 3-way)
                n_chains_ui, n_warmup_ui, n_draws_ui, hdi_prob_ui = 4, 800, 1000, 0.95
                target_accept_ui, robust_lik_ui, pooled_resid_ui = 0.92, False, False

                expander_title = (
                    "Model Settings (Residual Variance)"
                    if active_eval_plan.transfer_type == "two_way"
                    else "PyMC Model, Residual Variance & NUTS Sampler Settings"
                )
                with st.expander(expander_title, expanded=False):
                    resid_mode_choice = st.radio(
                        "Residual (Within-Run) Variance Model",
                        options=[
                            "Per-site (heteroscedastic — separate repeatability SD per site)",
                            "Pooled (homoscedastic — shared repeatability SD across sites)",
                        ],
                        index=0,
                        horizontal=True,
                        key="eval_resid_mode",
                        help=(
                            "Heteroscedastic allows sites to differ in repeatability (required for unconstrained precision tests). "
                            "Pooled recovers degrees of freedom and stabilizes estimates on very small transfers when equal repeatability is defensible."
                        ),
                    )
                    pooled_resid_ui = resid_mode_choice.startswith("Pooled")

                    if active_eval_plan.transfer_type == "three_way":
                        mc_a, mc_b, mc_c, mc_d = st.columns(4)
                        n_chains_ui = int(mc_a.number_input("Chains", 2, 8, 4, step=1, key="mcmc_chains"))
                        n_warmup_ui = int(mc_b.number_input("Tune / Chain", 200, 4000, 800, step=100, key="mcmc_warm"))
                        n_draws_ui = int(mc_c.number_input("Draws / Chain", 400, 5000, 1000, step=100, key="mcmc_draws"))
                        hdi_prob_ui = float(
                            mc_d.select_slider("ArviZ HDI Mass", options=[0.90, 0.95], value=0.95, key="mcmc_hdi")
                        )
                        mc_e, mc_f = st.columns(2)
                        target_accept_ui = float(
                            mc_e.slider("NUTS target_accept", 0.80, 0.99, 0.92, step=0.01, key="mcmc_target_accept")
                        )
                        robust_lik_ui = bool(
                            mc_f.checkbox(
                                "Use Robust Student-t Likelihood (outlier-resistant)",
                                value=False,
                                key="mcmc_robust",
                            )
                        )

                evaluator = (
                    TwoWayTOSTEvaluator(pooled_residual_variance=pooled_resid_ui)
                    if active_eval_plan.transfer_type == "two_way"
                    else ThreeWayBayesianLMMEvaluator(
                        n_chains=n_chains_ui,
                        n_warmup=n_warmup_ui,
                        n_draws=n_draws_ui,
                        target_accept=target_accept_ui,
                        hdi_prob=hdi_prob_ui,
                        robust_likelihood=robust_lik_ui,
                        pooled_residual_variance=pooled_resid_ui,
                        run_ppc=True,
                    )
                )
                val_errors = evaluator.validate_data(active_eval_plan, eval_ready_df)
                if val_errors:
                    for err in val_errors:
                        st.error(err)
                else:
                    # Evaluation runs ONLY on explicit click and caches results in session_state so
                    # interacting with diagnostic tabs or download buttons does not re-trigger PyMC NUTS.
                    run_eval_btn = st.button(
                        f"▶ Run {'Two-Way TOST' if active_eval_plan.transfer_type == 'two_way' else 'Three-Way Bayesian LMM'} Evaluation",
                        type="primary",
                        width="stretch",
                        key="btn_run_evaluation",
                    )
                    if run_eval_btn:
                        spinner_msg = (
                            "Fitting hierarchical REML LMM and executing TOST..."
                            if active_eval_plan.transfer_type == "two_way"
                            else f"Sampling {n_chains_ui} MCMC chains ({n_chains_ui * n_draws_ui:,} posterior draws)..."
                        )
                        with st.spinner(spinner_msg):
                            try:
                                res = evaluator.evaluate(active_eval_plan, eval_ready_df)
                                st.session_state["eval_result"] = res
                                st.session_state["eval_plan_used"] = active_eval_plan
                                st.session_state["eval_prior_sens_df"] = None
                            except Exception as exc:
                                st.error(f"Evaluation failed: {exc}")

            # 3. Render Evaluation Results Dashboard
            eval_res: EvaluationResult | None = st.session_state.get("eval_result")
            eval_plan_used: TransferPlan | None = st.session_state.get("eval_plan_used")
            if eval_res is not None and eval_plan_used is not None:
                st.divider()
                if eval_res.overall_pass:
                    st.success(
                        f"### ✅ METHOD TRANSFER PASSED — {eval_res.method}\n"
                        f"All pre-specified equivalence acceptance criteria for Plan `{eval_res.plan_id}` were met."
                    )
                else:
                    st.error(
                        f"### ❌ METHOD TRANSFER FAILED — {eval_res.method}\n"
                        f"One or more acceptance criteria for Plan `{eval_res.plan_id}` were not met."
                    )

                for w in eval_res.warnings:
                    st.warning(w)

                # KPI Row
                k1, k2, k3, k4 = st.columns(4)
                joint_rp_val = eval_res.diagnostics.get("joint_rope_prob")
                if joint_rp_val is not None:
                    k1.metric(
                        "Mean Equivalence",
                        "PASS" if eval_res.passed_mean_all else "FAIL",
                        delta=f"Joint P(all ∈ ROPE) = {float(joint_rp_val):.1%}",
                        delta_color="off",
                    )
                else:
                    k1.metric("Mean Equivalence", "PASS" if eval_res.passed_mean_all else "FAIL")
                if eval_res.passed_precision_all is not None:
                    k2.metric("Precision Check", "PASS" if eval_res.passed_precision_all else "FAIL")
                else:
                    k2.metric("Precision Check", "Not Required")
                k3.metric("Observations Analyzed", f"{eval_res.diagnostics.get('n_observations', 0)}")
                if eval_plan_used.transfer_type == "two_way":
                    k4.metric(
                        "Satterthwaite df",
                        f"{eval_res.diagnostics.get('satterthwaite_df', 0.0):.1f}",
                    )
                else:
                    n_div = int(eval_res.diagnostics.get("divergences", 0))
                    k4.metric(
                        "ArviZ R̂ / Divergences",
                        f"{eval_res.diagnostics.get('max_r_hat', 1.0):.3f} ({n_div} div)",
                        delta=f"min ESS = {eval_res.diagnostics.get('min_ess', 0):.0f}",
                        delta_color="off",
                    )

                # Forest Plot
                st.plotly_chart(
                    plot_equivalence_forest(eval_res, analyte_unit=eval_plan_used.analyte_unit),
                    width="stretch",
                )

                # Detailed Comparisons Table
                st.markdown("#### Pairwise Equivalence Results")
                comp_table = []
                for comp in eval_res.comparisons:
                    row_d: dict[str, Any] = {
                        "Comparison": comp.comparison,
                        "Estimate": format_effect_value(
                            comp.estimate, eval_res.scale, eval_plan_used.analyte_unit
                        ),
                        "SE / Post SD": round(comp.se_or_sd, 5),
                        "Interval": (
                            f"[{format_effect_value(comp.lower_bound, eval_res.scale)}, "
                            f"{format_effect_value(comp.upper_bound, eval_res.scale)}]"
                        ),
                    }
                    if eval_plan_used.transfer_type == "two_way":
                        row_d["df"] = round(comp.df, 1) if comp.df is not None else None
                        row_d["p_lower / p_upper"] = f"{comp.p_lower:.4g} / {comp.p_upper:.4g}"
                        row_d["TOST max p"] = f"{comp.p_value_or_rope_prob:.4g} (< {comp.threshold:.3f})"
                    else:
                        row_d["P(δ ∈ ROPE)"] = f"{comp.p_value_or_rope_prob:.2%} (≥ {comp.threshold:.0%})"
                        row_d["R̂ / ESS"] = f"{comp.r_hat:.3f} / {comp.ess:.0f}"
                    row_d["Mean Decision"] = "PASS" if comp.passed_mean else "FAIL"
                    if comp.passed_precision is not None:
                        row_d["SD Ratio (UB)"] = (
                            f"{comp.sd_ratio_estimate:.3f}x ({comp.sd_ratio_upper_bound:.3f}x < {comp.max_sd_ratio:.2f}x)"
                        )
                        row_d["Precision"] = "PASS" if comp.passed_precision else "FAIL"
                    comp_table.append(row_d)
                st.dataframe(pd.DataFrame(comp_table), width="stretch", hide_index=True)

                # Diagnostic Plots Tabs
                diag_tabs_labels = ["Data Profile (Item × Site)"]
                if eval_plan_used.transfer_type == "three_way":
                    diag_tabs_labels.extend(
                        [
                            "Posterior Distributions (ROPE)",
                            "Posterior Predictive Check (PPC) & Prior Sensitivity",
                            "MCMC Trace & ArviZ Summary",
                        ]
                    )
                diag_tabs_labels.extend(["Variance Components & Site Stats", "Residual Diagnostics"])
                diag_tabs = st.tabs(diag_tabs_labels)

                tab_ptr = 0
                with diag_tabs[tab_ptr]:
                    if eval_raw_df is not None:
                        st.plotly_chart(
                            plot_observed_item_profiles(
                                eval_ready_df if "eval_ready_df" in locals() else eval_raw_df,
                                site_names=list(eval_plan_used.sites.keys()),
                                analyte_unit=eval_plan_used.analyte_unit,
                            ),
                            width="stretch",
                        )
                tab_ptr += 1

                if eval_plan_used.transfer_type == "three_way":
                    with diag_tabs[tab_ptr]:
                        st.plotly_chart(
                            plot_bayesian_posteriors(eval_res, analyte_unit=eval_plan_used.analyte_unit),
                            width="stretch",
                        )
                    tab_ptr += 1

                    with diag_tabs[tab_ptr]:
                        ppc_data = eval_res.diagnostics.get("ppc")
                        if ppc_data:
                            cov_90 = float(ppc_data.get("coverage_90", 0.0))
                            st.caption(
                                f"Posterior predictive 90% interval empirical coverage: **{cov_90:.1%}** "
                                "(well-calibrated models sit near ~90%; Bayesian predictive p-values near 0.5 indicate strong fit)."
                            )
                            st.plotly_chart(plot_posterior_predictive_checks(eval_res), width="stretch")
                            ppc_rows = [
                                {
                                    "Site": s["site"],
                                    "Obs Mean": round(s["obs_mean"], 4),
                                    "PPC Mean 90% PI": f"[{s['ppc_mean_q05']:.4g}, {s['ppc_mean_q95']:.4g}]",
                                    "Bayes p (Mean)": round(s["ppc_mean_pval"], 3),
                                    "Obs SD": round(s["obs_sd"], 4),
                                    "PPC SD 90% PI": f"[{s['ppc_sd_q05']:.4g}, {s['ppc_sd_q95']:.4g}]",
                                    "Bayes p (SD)": round(s["ppc_sd_pval"], 3),
                                }
                                for s in ppc_data.get("site_stats", [])
                            ]
                            st.dataframe(pd.DataFrame(ppc_rows), width="stretch", hide_index=True)

                        st.divider()
                        st.markdown("#### Prior Sensitivity Check")
                        st.caption(
                            "Re-evaluates the exact same dataset under Baseline, Wider / Skeptical for Equivalence "
                            "(2.5× τ, 2.5× SD scale — less shrinkage toward 0, conservative stress test), and "
                            "Narrower / Stronger Zero-Shrinkage (0.5× τ, 0.7× SD scale) priors to confirm conclusions are data-driven."
                        )
                        if (
                            eval_raw_df is not None
                            and isinstance(evaluator, ThreeWayBayesianLMMEvaluator)
                            and st.button(
                                "Run Prior Sensitivity Analysis (3 Prior Regimes)",
                                key="btn_prior_sens",
                            )
                        ):
                            with st.spinner("Sampling Baseline, Wider, and Tighter prior regimes..."):
                                try:
                                    sens_df = run_prior_sensitivity_analysis(
                                        plan=eval_plan_used,
                                        data=eval_ready_df if "eval_ready_df" in locals() else eval_raw_df,
                                        base_evaluator=evaluator,
                                    )
                                    st.session_state["eval_prior_sens_df"] = sens_df
                                except Exception as exc:
                                    st.error(f"Prior sensitivity analysis failed: {exc}")

                        sens_df_show = st.session_state.get("eval_prior_sens_df")
                        if sens_df_show is not None and not sens_df_show.empty:
                            disp_sens = sens_df_show.copy()
                            disp_sens["Post Mean"] = disp_sens["Post Mean"].map(
                                lambda v: format_effect_value(v, eval_res.scale, eval_plan_used.analyte_unit)
                            )
                            disp_sens["HDI"] = [
                                f"[{format_effect_value(lo, eval_res.scale)}, {format_effect_value(hi, eval_res.scale)}]"
                                for lo, hi in zip(disp_sens["HDI Lower"], disp_sens["HDI Upper"])
                            ]
                            disp_sens["P(δ ∈ ROPE)"] = disp_sens["P(δ ∈ ROPE)"].map(lambda p: f"{p:.2%}")
                            disp_sens["R-hat"] = disp_sens["R-hat"].map(lambda r: f"{r:.3f}")
                            st.dataframe(
                                disp_sens[["Prior Regime", "Comparison", "Post Mean", "HDI", "P(δ ∈ ROPE)", "R-hat", "Decision"]],
                                width="stretch",
                                hide_index=True,
                            )
                    tab_ptr += 1

                    with diag_tabs[tab_ptr]:
                        st.plotly_chart(plot_mcmc_traces(eval_res), width="stretch")
                        az_sum = eval_res.diagnostics.get("arviz_summary")
                        if az_sum:
                            st.markdown("**Official ArviZ Summary (`arviz.summary`)**")
                            st.dataframe(pd.DataFrame(az_sum), width="stretch", hide_index=True)
                    tab_ptr += 1

                with diag_tabs[tab_ptr]:
                    vc_col, ss_col = st.columns(2)
                    with vc_col:
                        st.markdown("**Estimated Variance Components**")
                        vc_rows = []
                        for vk, vv in eval_res.variance_components.items():
                            iv = eval_res.variance_component_intervals.get(vk)
                            vc_rows.append(
                                {
                                    "Component": vk,
                                    "SD Estimate": _analysis_scale_to_display(vv, eval_res.scale),
                                    "95% HDI": f"[{iv[0]:.4g}, {iv[1]:.4g}]" if iv is not None else "—",
                                }
                            )
                        st.dataframe(pd.DataFrame(vc_rows), width="stretch", hide_index=True)
                    with ss_col:
                        st.markdown("**Raw Site Summary Statistics**")
                        st.dataframe(pd.DataFrame(eval_res.site_summaries), width="stretch", hide_index=True)
                tab_ptr += 1

                with diag_tabs[tab_ptr]:
                    st.plotly_chart(plot_residual_diagnostics(eval_res), width="stretch")

                # Export Evaluation Report
                st.divider()
                report_md = generate_evaluation_report_markdown(eval_plan_used, eval_res)
                ex1, ex2, ex3 = st.columns(3)
                ex1.download_button(
                    "📝 Download Evaluation Report (.md)",
                    data=report_md.encode("utf-8"),
                    file_name=f"{eval_plan_used.plan_id}_Evaluation_Report.md",
                    mime="text/markdown",
                    type="primary",
                    width="stretch",
                )
                ex2.download_button(
                    "📊 Download Evaluation Summary (.json)",
                    data=eval_res.to_summary_json().encode("utf-8"),
                    file_name=f"{eval_plan_used.plan_id}_Evaluation_Summary.json",
                    mime="application/json",
                    width="stretch",
                )
                if eval_raw_df is not None:
                    ex3.download_button(
                        "📄 Download Analyzed Dataset (.csv)",
                        data=eval_raw_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"{eval_plan_used.plan_id}_Observed_Data.csv",
                        mime="text/csv",
                        width="stretch",
                    )

    # ------------------------------------------------------------------
    # TAB 5: PRACTICAL GUIDES & FAQ
    # ------------------------------------------------------------------
    with tab_faq:
        render_guides_and_faq()


if __name__ == "__main__":
    main()
