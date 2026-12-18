# Method Transfer Planner & Evaluator

An interactive **Streamlit** application for statistical planning, Design of Experiments (DoE), and post-experiment evaluation of **Two-Way** (`Site A → Site B`) and **Three-Way Parallel** (`Site A → Site B & Site C`) analytical method transfers.

> **⚠️ Disclaimer — No Guarantee of Statistical Correctness**  
> This software is provided **"as is"**. **There is no guarantee of statistical correctness, mathematical accuracy, or fitness for any particular purpose.** It has **not** been formally validated under GxP, 21 CFR Part 11, ISO/IEC 17025, or any other regulatory quality standard. All study designs, sample-size calculations, statistical models, and equivalence conclusions produced by this tool **must be independently reviewed and verified by a qualified statistician** before being used for regulatory submissions, quality release decisions, or production transfers.

---

## Key Features

### 1. Uncertainty & Data Inputs (Tab 1)
- **Flexible, mixable variance specification** independently per site (`Site A`, `Site B`, `Site C`) and shared component (`Across-Item`, `Site × Item Interaction`):
  - Upload historical or pilot **CSV / TSV / Excel** data (long or wide format) with automatic column detection and unbalanced-safe ANOVA / Satterthwaite variance component estimation.
  - Enter **Mean, SD (or `%CV`), and degrees of freedom (`df`)** manually (split `Between-Run + Repeatability`, or `Combined Intermediate Precision` with configurable run-variance share).
  - Configure each site/component independently via uploaded data, manual entry (`Between-Run + Repeatability` or `Combined Intermediate Precision`), or **Copy from Reference Site A** with a conservative SD inflation factor (e.g., `1.15×–1.25×`).
- Supports both **Absolute scale** (`±Δ` or asymmetric `[L, U]`) and **Relative / % scale** (log-transformed / Geometric Mean Ratio).

### 2. Power Analysis & DoE Optimization (Tab 2)
- **Two-Way Transfer (TOST):** Vectorized orthogonal-MS REML-analog simulation matching Tab 4 REML Fisher-information Satterthwaite df and boundary behavior (exact 64-point Gauss–Legendre Owen's Q quadrature for pure single-component / paired-$t$ cases), boundary Type I error check, and optional Burdick–Graybill Modified Large Sample (MLS) precision comparability power.
- **Three-Way Parallel Transfer (Bayesian LMM):** Vectorized sufficient-statistic Bayesian Self-Normalized Importance Sampling (SNIS, using conditional shifted truncated-`InverseGamma` / defensive $\text{Half-}t_4$ mixture proposals and ESS monitoring) matching Tab 4 PyMC NUTS 1-to-1—with weakly informative, physically anchored $\text{Half-}t_7(0, 2.5\max(\sigma_{\text{IP}}, \sigma_{\text{si}}))$ priors by default on within-site SDs (decoupled from acceptance margin $\Delta$), optional **opt-in** historical `InverseGamma` between-run priors for validated non-synthetic/non-confounded sites (`Student-t` shift at crossed $R = 1$), default **Two One-Sided Posterior (Bayesian TOST)** equivalence rule (plus optional **Joint ROPE**), and precision posterior integration for either **vs. Reference** (`B vs A`, `C vs A`) or **All Pairwise** (`B vs A`, `C vs A`, `C vs B`).
- **Balanced Paired Designs:** Supports shared-lot **Crossed vs. Nested** run structures across all participating sites.
- **Variance Budget & Grid Search:** Exact variance-budget breakdown showing which component drives $\text{Var}(\hat{\delta})$, operating characteristic curves, and an automated balanced DoE grid search.

### 3. Executable DoE & Export (Tab 3)
- Generates **within-run randomized lab run-sheets** and **sample/lot allocation tables**.
- One-click exports:
  - Formatted multi-sheet **Excel Workbook (`.xlsx`)** (`Protocol_Summary`, `Master_Run_Sheet`, per-site worksheets, `Sample_Allocation`)
  - **Master Run-Sheet (`.csv`)**
  - **Protocol Summary (`.md`)**
  - Serialized **Transfer Plan (`.json`)** to reload directly into Tab 4 once lab results arrive.

### 4. Statistical Evaluation (Tab 4)
- Evaluates the active plan or an uploaded `.json` plan alongside a completed `.csv`/`.xlsx` run-sheet (auto-reading `Master_Run_Sheet`, with column-mapping fallback and built-in demo data simulation).
- **Two-Way Hierarchical REML TOST:** Exact REML Linear Mixed Model (within-cell scaled with analytic REML gradients) with REML Fisher-information Satterthwaite df, TOST 90% CI & max $p$-value, and optional Burdick–Graybill Modified Large Sample (MLS) precision SD-ratio upper confidence bound.
- **Three-Way Bayesian LMM (PyMC + ArviZ):** Non-centered hierarchical LMM sampled via **PyMC NUTS (NUMBA)** with physically anchored $\text{Half-}t_7$ priors for within-site SDs (repeatability, interaction, default between-run) and $\text{Half-}t_4$ for across-item SD, optional **opt-in** informative historical $\text{InverseGamma}(\nu_s/2, \nu_s s_{0,s}^2/2)$ between-run priors for validated sites (and exact marginal $\text{Student-}t$ shift at crossed $R = 1$), symmetric Helmert `all_pairwise` contrast priors, optional **robust Student-$t$ likelihood** ($\nu_{\text{obs}} > 2$), default **Two One-Sided Posterior (Bayesian TOST)** with official **ArviZ** 90% HDI (or optional **Joint ROPE** with 95% HDI), ROPE probabilities, rank-normalized $\widehat{R}$, Bulk/Tail ESS, NUTS divergences, **Posterior Predictive Checks (PPC)**, and 1-click **Prior Sensitivity Analysis** across Baseline, Wider/Skeptical, and Narrower regimes.
- **Residual Variance Toggle:** Choose between **per-site (heteroscedastic)** and **pooled (homoscedastic)** residual variance in both 2-way and 3-way evaluators.
- Interactive Plotly forest plots, item × site profiles, posterior ROPE densities, PPC overlays, MCMC trace & `arviz.summary` tables, residual Q-Q plots, and downloadable **Evaluation Reports (`.md`, `.json`, `.csv`)**.

### 5. Self-Documenting Methods, Guides & FAQ (Tabs 1, 2, 4 & 5)
- Collapsible **Statistical Methods** sections with rendered LaTeX equations and peer-reviewed / regulatory citations.
- Dedicated **Tab 5 (`Guides & FAQ`)** with scenario-based prose walkthroughs for planning under incomplete knowledge (e.g., unknown `Site × Item Interaction`, zero receiving-site data, single-day runs, small historical `df`).

---

## Quick Start

**Requirements:** Python 3.11–3.13 (tested on Python 3.13 / macOS arm64).

```bash
git clone git@github.com:Luk13Mad/MethodTransfer.git
cd MethodTransfer

python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Try the sidebar **Site A Data** or **3-Site Pilot** quick-load buttons (backed by [`sample_data/`](sample_data)) or the **Simulate Equivalent / Biased** buttons in Tab 4 to explore the entire workflow immediately.

---

## Running Tests

```bash
.venv/bin/pytest -v                                        # Full suite (43 tests, incl. PyMC NUTS & AppTest)
.venv/bin/pytest tests/test_app_smoke.py -k "not tab4" -v  # Fast UI smoke tests (~3.5s)
```

---

## Project Structure

```text
method_transfer/
├── app.py                     # Streamlit UI shell (5 workflow tabs)
├── ARCHITECTURE.md            # Module layering, SSOT rules, invariants & agent guide
├── CHANGELOG.md               # Release history
├── LICENSE                    # MIT License
├── requirements.txt           # Python dependencies
├── pyproject.toml             # Pytest configuration
├── sample_data/               # Example historical & multi-site CSV datasets
├── src/
│   ├── models.py              # Domain dataclasses & TransferPlan JSON schema
│   ├── data_ingestion.py      # CSV/Excel loading, scale transforms, ANOVA & data-only combining
│   ├── power_analysis.py      # 2-way TOST & 3-way Bayesian LMM power, variance budget & grid search
│   ├── doe_generator.py       # Randomized run-sheet & Excel/CSV/Markdown exports
│   ├── plotting.py            # Pure Plotly chart builders
│   ├── docs_math.py           # Collapsible LaTeX statistical methods & citations
│   ├── docs_faq.py            # Practical guides (incomplete knowledge) & FAQ
│   └── evaluation/
│       ├── interface.py       # MethodTransferEvaluator & EvaluationResult contracts
│       ├── tost.py            # Two-way hierarchical REML LMM + TOST + MLS precision
│       ├── bayesian_lmm.py    # Three-way PyMC NUTS + ArviZ LMM + PPC + sensitivity
│       └── reporting.py       # Run-sheet loader, demo simulator & Markdown reports
└── tests/                     # Unit, statistical, export & Streamlit AppTest suite
```

For contributors and AI coding agents, please read [`ARCHITECTURE.md`](ARCHITECTURE.md) before modifying code.

---

## Acknowledgments

Built by **Lukas Madenach** (`Luk13Mad`) in collaboration with **Antigravity** (Google DeepMind), which assisted with the statistical architecture, PyMC/ArviZ and REML implementations, Streamlit UI, test suite, and documentation.

---

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE) for details.
