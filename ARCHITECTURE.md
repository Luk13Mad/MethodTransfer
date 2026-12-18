# Architecture & Contributor Guide (`method_transfer`)

> **Audience:** Human maintainers and AI coding agents working in this repository.  
> Read this file first before adding features or refactoring so module boundaries, statistical invariants, and single sources of truth stay intact.

---

## 1. Layered Architecture & Dependency Direction

Dependencies flow strictly **top-down**. Lower layers must **never** import from higher layers, and **no statistical module under `src/` (except `docs_math.py` and `docs_faq.py`) may import `streamlit`**.

```text
app.py                         (Streamlit UI shell, session-state orchestration, tab layout)
 ├── src/docs_math.py          (Streamlit-rendered LaTeX methodology & citations — UI docs only)
 ├── src/docs_faq.py           (Streamlit-rendered prose guides & FAQ — UI docs only)
 ├── src/plotting.py           (Pure Plotly figure builders — returns go.Figure, zero Streamlit)
 ├── src/doe_generator.py      (DoE run-sheet generation, Excel/CSV/Markdown exports)
 ├── src/power_analysis.py     (2-way TOST & 3-way Bayesian LMM power, variance budget, grid search)
 ├── src/data_ingestion.py     (CSV/Excel loading, scale transforms, ANOVA variance estimation, pooling)
 └── src/evaluation/           (Step 2 evaluators consuming TransferPlan + completed run-sheet)
      ├── interface.py         (Abstract MethodTransferEvaluator, ComparisonOutcome, EvaluationResult)
      ├── tost.py              (2-way Hierarchical REML LMM + Satterthwaite df + TOST + MLS precision)
      ├── bayesian_lmm.py      (3-way PyMC NUTS + ArviZ LMM + PPC + Prior Sensitivity)
      └── reporting.py         (Run-sheet Excel/CSV loader, demo simulator, Markdown report export)
           └── src/models.py   (Pure dataclasses + JSON serialization — leaf dependency, stdlib only)
```

---

## 2. Single Source of Truth (SSOT) — Do Not Duplicate

| Responsibility | Canonical Location | Rule for Agents |
|---|---|---|
| Domain schemas & JSON persistence | `src/models.py` (`TransferPlan`, `DesignSpec`, `EquivalenceCriteria`, `SiteUncertainty`) | Single source of truth for plan/design dataclasses and JSON persistence. |
| Within-site SD prior scale | `src/models.py` (`compute_within_prior_scale`) | Keeps Tab 2 SNIS and Tab 4 PyMC synchronized on the physical scale `2.5 * max(IP_sd, si_sd)` decoupled from margin $\Delta$. |
| Scale conversions (`%CV ↔ log_sd`, `% margin ↔ log bounds`) | `src/data_ingestion.py` (`cv_to_log_sd`, `log_sd_to_cv`, `pct_margin_to_log_bounds`) | Never reimplement $\sqrt{\ln(1+\text{CV}^2)}$ or ratio-to-log formulas elsewhere. |
| Data-to-data variance pooling (df-weighted SS) | `src/data_ingestion.py` (`pool_variance_components`) | Used for combining independent uploaded data variance components; rejects `df_is_synthetic=True`. |
| Balanced paired contrast variance | `_pairwise_contrast_variance_batch` in `src/power_analysis.py` | Exact closed-form balanced paired contrast variance. |
| Burdick–Graybill MLS precision test | `compute_mls_variance_ratio_ucb_sq` & `compute_mls_precision_test` in `src/power_analysis.py` | Shared by Tab 2 precision power and Tab 4 `TwoWayTOSTEvaluator`. |
| Run-sheet & Evaluation column contract | `("site", "item_id", "run_id", "replicate", "observed_value")` + Excel sheet `"Master_Run_Sheet"` | Owned jointly by `src/doe_generator.py`, `src/evaluation/reporting.py`, and `REQUIRED_COLUMNS` in `tost.py`/`bayesian_lmm.py`. Never rename one without updating all four. |
| All Plotly figures | `src/plotting.py` | Keep `app.py` free of inline `go.Figure()` construction. |
| Evaluation summary formatting | `format_effect_value` in `src/evaluation/reporting.py` | Use for consistent native vs. `% / GMR` formatting across UI and Markdown reports. |

---

## 3. Critical Domain & Technical Invariants

1. **Analysis Scale Invariant (`absolute` vs. `relative_log`):**
   - When `criteria.scale == "relative_log"`, **all internal SDs** (`run_sd.sd`, `rep_sd.sd`, `item_sd.sd`, `site_by_item_sd.sd`), **margins** (`lower_margin`, `upper_margin`), and **biases** (`expected_bias_b`, `expected_bias_c`) are stored on the **natural-log scale**.
   - **Exception:** `SiteUncertainty.mean` is always stored on the **native measurement scale** (so demo simulation and UI display know the native reference level).
   - UI layers convert `%CV ↔ log_sd` and `% ↔ log(ratio)` strictly at the boundary (`app.py`, `plotting.py`, `reporting.py`).

2. **Planning Speed vs. Evaluation Exactness:**
   - **Tab 2 (Planning):** Uses fast vectorized sufficient-statistic Bayesian SNIS (`_simulate_three_way_bayesian_lmm_trials` in `src/power_analysis.py`) for 3-way Bayesian power, vectorized REML-analog MS + MLS simulation (`_simulate_two_way_reml_and_mls`), and 64-point vectorized Gauss–Legendre quadrature (`exact_tost_power_batch`) for exact paired-$t$ / single-component 2-way cases. **Never** replace Tab 2 quadrature with scalar `scipy.integrate.quad` loops or invoke PyMC NUTS inside interactive sliders/grid search—it will make Streamlit reruns take minutes.
   - **Tab 4 (Evaluation):** Uses exact **within-cell scaled REML LMM (analytic gradient) + Fisher-information Satterthwaite df + MLS precision** (`src/evaluation/tost.py`) for 2-way and **PyMC 6.5 (NUTS / NUMBA) + ArviZ 1.3** (`src/evaluation/bayesian_lmm.py`) for 3-way.

3. **PyMC / PyTensor / ArviZ 1.3+ Runtime Invariants (`src/evaluation/bayesian_lmm.py`):**
   - `PYTENSOR_FLAGS` **must** point to a writable cache directory **before** `import pymc` (avoids `~/.pytensor` permission errors in sandboxes/CI).
   - Sample with `cores=1` and `compile_kwargs={"mode": "NUMBA"}` (avoids macOS `multiprocessing` fork deadlocks inside Streamlit threads and removes C-compiler requirements).
   - Keep **ArviZ 1.3+ parameter names**: `az.summary(..., ci_prob=..., ci_kind="hdi")` and `az.hdi(..., prob=...)` (legacy `hdi_prob=` was removed in ArviZ 1.x).

4. **Streamlit 1.68+ UI & Session-State Invariants (`app.py`):**
   - Use `width="stretch"` (not deprecated `use_container_width=True`).
   - Whenever programmatically overwriting inputs that own explicit widget keys (`ui_n_*`), delete those keys from `st.session_state` before calling `st.rerun()`, or Streamlit will ignore the new `value=`.

---

## 4. Common Extension Playbooks

- **Add a new statistical check or hyperparameter to planning & evaluation:**
  1. Add field to `EquivalenceCriteria` in `src/models.py`.
  2. Wire into `src/power_analysis.py` (Tab 2) and `src/evaluation/{tost,bayesian_lmm}.py` (Tab 4).
  3. Expose widget in `app.py`, update `src/doe_generator.py` / `src/evaluation/reporting.py`, and add a unit test in `tests/`.
- **Add a new diagnostic chart to Tab 2 or Tab 4:**
  1. Implement a pure function returning `go.Figure` in `src/plotting.py` (no Streamlit calls).
  2. Render via `st.plotly_chart(..., width="stretch")` in `app.py`.
- **Add a new evaluator backend:**
  1. Subclass `MethodTransferEvaluator` in `src/evaluation/interface.py` and return a standard `EvaluationResult`.

---

## 5. Verification Commands

```bash
.venv/bin/pytest -v                               # Full suite (43 tests, incl. PyMC NUTS & AppTest)
.venv/bin/pytest tests/test_app_smoke.py -k "not tab4" -v   # Fast UI-only smoke test (~3.5s)
.venv/bin/streamlit run app.py                    # Launch local app
```
