# Changelog

All notable changes to **Method Transfer Planner & Evaluator** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **Three-Way Bayesian LMM Priors & Decision Rule (`src/models.py`, `src/power_analysis.py`, `src/evaluation/bayesian_lmm.py`):**
  - Replaced margin-coupled within-site SD priors with physically anchored $\text{Half-}t_7(0, 2.5\max(\sigma_{\text{IP}}, \sigma_{\text{si}}))$ priors via `compute_within_prior_scale` (decoupled from acceptance margin $\Delta$), preventing tail inflation at $R = 2$ ($\text{df}_{\text{run}} = 1$).
  - Made **Two One-Sided Posterior (Bayesian TOST)** ($\min(P(\delta > L \mid \mathbf{y}), P(\delta < U \mid \mathbf{y})) \ge p_{\text{thresh}}$) with official ArviZ 90% HDI the default 3-way equivalence rule, keeping **Joint ROPE** ($P(L < \delta < U \mid \mathbf{y}) \ge p_{\text{thresh}}$, 95% HDI) as an option.
  - Restricted informative historical `InverseGamma` between-run priors to explicit opt-in on validated sites, and automatically blocked synthetic Combined-IP splits (`df_is_synthetic=True`) and confounded nested $K = 1$ sites from opting in.
- **Two-Way Planning & Evaluation (`src/data_ingestion.py`, `src/power_analysis.py`, `src/evaluation/tost.py`):**
  - Added Henderson Method III (crossed `item × run`) and exact unbalanced two-stage nested ANOVA estimators with orthogonal Satterthwaite df, REML-analog MS simulation in Tab 2 matching Tab 4 REML behavior, and **Burdick–Graybill Modified Large Sample (MLS)** precision comparability checks across both planning and evaluation.
  - Standardized planning on balanced paired designs and expanded the `pytest` suite to 43 tests.

### Fixed
- **Three-Way SNIS ESS Collapse & Precision Power Bias (`src/power_analysis.py`):** Replaced naive prior proposals with conditional shifted truncated-`InverseGamma` + defensive $\text{Half-}t_4$ mixture proposals, added targeted `q_draws = 2048` retries for low-ESS trials, and surfaced low median-ESS warnings.
- **Prior Sensitivity Regimes (`src/evaluation/bayesian_lmm.py`):** Clarified sensitivity scenarios into Baseline, Wider/Skeptical (less zero-shrinkage / weak run prior), and Narrower (stronger zero-shrinkage).

### Removed
- **Removed `"Mix: Pool Uploaded Data + Manual"` (`"pooled"` source kind):** Removed mixed data + manual pooling across UI and models with no backwards compatibility; `pool_variance_components` now rejects `df_is_synthetic=True` and is reserved strictly for data-to-data multi-site combining.

## [1.0.0] - 2026-12-15

### Added
- **Step 1 — Uncertainty Specification & Data Ingestion (Tab 1):**
  - CSV / TSV / Excel upload (long and wide formats) with heuristic column detection and unbalanced-safe ANOVA / Satterthwaite variance component estimation (`Between-Run`, `Repeatability`, `Across-Item`, `Site × Item`).
  - Flexible per-site and per-component mixing: manual `Mean / SD / df` (split or combined Intermediate Precision), uploaded data, df-weighted pooling of data + manual, or copying from Reference Site A with conservative SD inflation.
  - Support for both **Absolute** (`±Δ` / asymmetric `[L, U]`) and **Relative / %** (log-transformed / GMR) scales.
- **Step 1 — Power Analysis & DoE Optimization (Tab 2):**
  - Exact vectorized 64-point Gauss–Legendre (Owen's Q) power for **Two-Way TOST** and exact $F$-test precision comparability power.
  - Vectorized hierarchical Monte Carlo ROPE power for **Three-Way Parallel Bayesian LMM** (`vs Reference` and `All Pairwise` criteria).
  - Full support for **Balanced** and **Unbalanced / Site-Specific** designs (including partially overlapping paired lots via exact Woodbury/GLS covariance), **Paired vs. Unpaired** items, and **Crossed vs. Nested** runs.
  - **Assurance (Predictive) Power** propagating historical `df` uncertainty via Scaled-Inverse-$\chi^2$ sampling.
  - **Planned Variance-Budget Breakdown** (Euler homogeneous decomposition) and automated DoE grid search (all sites or receiving sites only with Reference Site A fixed) with power heatmaps and operating characteristic curves.
- **Step 1 — Executable DoE & Exports (Tab 3):**
  - Within-run randomized DoE run-sheet generator and sample/lot allocation table.
  - Exports for formatted multi-sheet Excel workbooks (`.xlsx`), master CSV (`.csv`), Markdown protocol summary (`.md`), and serialized `TransferPlan` (`.json`).
- **Step 2 — Statistical Evaluation (Tab 4):**
  - **Two-Way Hierarchical REML LMM + TOST** with exact REML Fisher-information Satterthwaite degrees of freedom, paired-$t$ exact reduction, and optional precision $F$-test UCB.
  - **Three-Way Bayesian LMM** powered by **PyMC (NUTS / NUMBA)** and **ArviZ** with non-centered Gelman $\text{Half-}t_3$ random effects, optional **robust Student-$t$ likelihood**, official ArviZ HDI / ROPE / rank-normalized $\widehat{R}$ / Bulk & Tail ESS / divergence diagnostics, **Posterior Predictive Checks (PPC)**, and 3-regime **Prior Sensitivity Analysis**.
  - **Pooled (homoscedastic) vs. Per-site (heteroscedastic)** residual variance toggle across both evaluators.
  - Interactive evaluation dashboard (forest plot, item × site profiles, posterior ROPE densities, PPC overlays, MCMC trace & `arviz.summary` table, residual Q-Q diagnostics), built-in demo data simulation, and downloadable Markdown / JSON / CSV reports.
- **Documentation, Testing & Maintainability:**
  - Collapsible **Statistical Methods** sections with LaTeX equations and peer-reviewed / regulatory citations across Tabs 1, 2, and 4.
  - **Tab 5 (`Guides & FAQ`)** with 7 prose walkthroughs for incomplete knowledge and logistical constraints plus 10 FAQs.
  - `ARCHITECTURE.md` and explicit architectural + inline mathematical comments across all modules.
  - Comprehensive 25-test `pytest` suite covering data ingestion, exact TOST/GLS/precision math, unbalanced designs, DoE exports, REML TOST, PyMC NUTS + PPC + prior sensitivity, and headless Streamlit `AppTest` smoke tests.
