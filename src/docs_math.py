"""Collapsible mathematical reference sections with peer-reviewed and regulatory citations.

ARCHITECTURAL ROLE (UI Documentation Module — Streamlit allowed here):
- Owns the LaTeX mathematical specifications and academic/regulatory citations rendered inside
  collapsible expanders on Tabs 1, 2, and 4.
- MAINTENANCE RULE: Whenever a statistical formula, prior scale, or decision rule changes in
  `data_ingestion.py`, `power_analysis.py`, `tost.py`, or `bayesian_lmm.py`, update the
  corresponding section here so rendered documentation never drifts from code behavior.
"""

from __future__ import annotations

import streamlit as st


def render_tab1_math_methods() -> None:
    """Collapsible mathematical reference for Tab 1 (Variance Components, Scale & Estimation)."""
    with st.expander("📐 Statistical Methods: Variance Model, Scale & Estimation", expanded=False):
        st.markdown(
            r"""
#### 1. Hierarchical Measurement Model
Consistent with analytical procedure transfer and gauge R&R guidance (USP \<1224\>; ICH Q2(R2); Burdick, Borror & Montgomery, 2005), each measurement $y_{sijk}$ at site $s$, item/lot $i$, run $j$, and replicate $k$ is modeled as:

$$y_{sijk} = \mu_s + u_i + w_{si} + v_{sj} + \varepsilon_{sijk}$$

where the random effects are mutually independent:
- $u_i \sim \mathcal{N}(0, \sigma_{\text{item}}^2)$ — **across-item (lot-to-lot)** variability
- $w_{si} \sim \mathcal{N}(0, \sigma_{\text{site}\times\text{item}}^2)$ — **site × item interaction** (matrix effect)
- $v_{sj} \sim \mathcal{N}(0, \sigma_{\text{run}, s}^2)$ — **between-run** (day / analyst / calibration) variability at site $s$
- $\varepsilon_{sijk} \sim \mathcal{N}(0, \sigma_{\text{rep}, s}^2)$ — **within-run repeatability** at site $s$

**Site Intermediate Precision (within-site reproducibility):**

$$\sigma_{\text{IP}, s} = \sqrt{\sigma_{\text{run}, s}^2 + \sigma_{\text{rep}, s}^2}$$

For independent manual estimates, effective degrees of freedom follow Welch–Satterthwaite (Satterthwaite, 1946):

$$\nu_{\text{IP}, s} = \frac{\left(\sigma_{\text{run}, s}^2 + \sigma_{\text{rep}, s}^2\right)^2}{\frac{\sigma_{\text{run}, s}^4}{\nu_{\text{run}, s}} + \frac{\sigma_{\text{rep}, s}^4}{\nu_{\text{rep}, s}}}$$

When estimated jointly from a single dataset via ANOVA or REML, $\hat{\sigma}_{\text{run}, s}^2$ and $\hat{\sigma}_{\text{rep}, s}^2$ are negatively correlated; effective $\nu_{\text{IP}, s}$ is therefore computed directly from independent orthogonal Mean Squares $\frac{1}{k}MS_{\text{run}} + (1 - \frac{1}{k})MS_{\text{rep}}$ or from the REML Fisher information matrix.

#### 2. Absolute vs. Relative (Log) Scale
- **Absolute scale:** Analysis is performed directly in native units with equivalence margins $[L, U]$ (Chatfield & Borman, 2009).
- **Relative / % scale:** Measurements are natural-log transformed, $y^* = \ln(y)$ (requires $y > 0$), following standard bioanalytical and FDA equivalence guidance (FDA, 2001). Percent CV converts to log-scale SD via:

$$\sigma_{\ln} = \sqrt{\ln\!\left(1 + \text{CV}^2\right)}, \qquad \text{CV} = \sqrt{\exp\!\left(\sigma_{\ln}^2\right) - 1}$$

A mean difference $\delta = \mu_B^* - \mu_A^*$ on the log scale corresponds to a **Geometric Mean Ratio (GMR)** of $\exp(\delta)$, or relative percent shift $100 \times (\exp(\delta) - 1)\%$.

#### 3. Estimation from Uploaded Data
- **Multi-Factor Unbalanced-Safe ANOVA (Searle, Casella & McCulloch, 1992):**
  - *Crossed `item × run` data:* Estimated via **Henderson Method III** (orthogonal fitting-constants sums of squares $R(\text{run} \mid \text{item})$, $R(\text{item} \mid \text{run})$, and residual $df_e = N - \text{rank}([Z_I, Z_R])$), cleanly separating run, item, and repeatability variance even at $K = 1$ replicate per cell.
  - *Nested `run(item)` data:* Estimated via exact two-stage unbalanced nested ANOVA ($df_{\text{item}} = I - 1$, $df_{\text{run}} = C - I$, $df_{\text{rep}} = N - C$) with exact expected mean square coefficients $(k_1, k_2, k_3)$.
  - *Multi-site shared items:* Site × Item interaction subtracts exact per-cell harmonic error ($\overline{\sigma_{\text{rep}}^2}/n_h$ for crossed runs; $\overline{\sigma_{\text{run}}^2}/R_h + \overline{\sigma_{\text{rep}}^2}/n_h$ for nested runs), and across-item variance uses $(MS_{\text{item, multi}} - MS_{\text{int}})/S$ so $\sigma_{\text{site}\times\text{item}}^2$ is never double-counted.
  - *Satterthwaite degrees of freedom:* Applied strictly to orthogonal/independent linear combinations of mean squares $\sum_k c_k MS_k$ (Satterthwaite, 1946).
- **Multi-Site Data-Only Combining (Burdick & Graybill, 1992):** When uploaded data spans multiple sites without shared items, per-site across-item estimates $(s_m, \nu_m)$ are combined via df-weighted sums of squares $s_{\text{pool}} = \sqrt{\sum_m \nu_m s_m^2 / \sum_m \nu_m}$.

---
##### References
- **USP \<1224\>**, *Transfer of Analytical Procedures*, United States Pharmacopeia–National Formulary (USP–NF).
- **ICH Q2(R2)** (2023). *Validation of Analytical Procedures*, International Council for Harmonisation.
- **FDA** (2001). *Guidance for Industry: Statistical Approaches to Establishing Bioequivalence*, U.S. Food and Drug Administration.
- **Satterthwaite, F. E.** (1946). An approximate distribution of estimates of variance components. *Biometrics Bulletin*, 2(6), 110–114.
- **Searle, S. R., Casella, G., & McCulloch, C. E.** (1992). *Variance Components*. John Wiley & Sons.
- **Burdick, R. K., & Graybill, F. A.** (1992). *Confidence Intervals on Variance Components*. Marcel Dekker.
- **Burdick, R. K., Borror, C. M., & Montgomery, D. C.** (2005). *Design and Analysis of Gauge R&R Studies: Making Decisions with Confidence Intervals in Random and Mixed ANOVA Models*. ASA–SIAM.
- **Chatfield, M. J., & Borman, P. J.** (2009). Acceptance criteria for method equivalency assessments. *Analytical Chemistry*, 81(24), 9841–9848.
            """
        )


def render_tab2_math_methods() -> None:
    """Collapsible mathematical reference for Tab 2 (Power Analysis, REML/SNIS & MLS)."""
    with st.expander("📐 Statistical Methods: Power Analysis, Contrast Variance & MLS", expanded=False):
        st.markdown(
            r"""
#### 1. Contrast Variance for Balanced Paired Designs
All planned transfers are balanced and paired across sites with $(I, R, K)$ shared items, runs, and replicates ($N = IRK$ measurements per site). Because the same $I$ lots are measured at every site, across-item variance $\sigma_{\text{item}}^2$ cancels out identically in site mean contrasts $\hat{\delta} = \hat{\mu}_B - \hat{\mu}_A$:
- **Crossed runs** (each run measures all $I$ items):
  $$\text{Var}(\hat{\delta}) = \frac{2\sigma_{\text{si}}^2}{I} + \frac{\sigma_{\text{run}, A}^2 + \sigma_{\text{run}, B}^2}{R} + \frac{\sigma_{\text{rep}, A}^2 + \sigma_{\text{rep}, B}^2}{IRK}$$
- **Nested runs** (independent runs per item):
  $$\text{Var}(\hat{\delta}) = \frac{2\sigma_{\text{si}}^2}{I} + \frac{\sigma_{\text{run}, A}^2 + \sigma_{\text{run}, B}^2}{IR} + \frac{\sigma_{\text{rep}, A}^2 + \sigma_{\text{rep}, B}^2}{IRK}$$

#### 2. Two-Way TOST Power (Exact Owen's Q & REML-Analog MS Simulation)
TOST (Schuirmann, 1987) declares equivalence at one-sided level $\alpha$ iff both $(\hat{\delta} - L)/\widehat{\text{SE}} > t_{1-\alpha,\nu}$ and $(U - \hat{\delta})/\widehat{\text{SE}} > t_{1-\alpha,\nu}$.
- For **pure single-component / paired-$t$ designs** ($R = K = 1$, $I \ge 2$ on exact $df = I - 1$), exact TOST power is evaluated via 64-point Gauss–Legendre quadrature directly in $w = \widehat{\text{SE}}/\text{SE} = \sqrt{\chi^2_\nu/\nu}$-space (Owen, 1965; Phillips, 1990):

$$\text{Power}_{\text{TOST}}(\delta) = \int_0^{W_{\max}} \left[\Phi\!\left(\frac{U - \delta}{\text{SE}} - t_{1-\alpha, \nu}\, w\right) - \Phi\!\left(\frac{L - \delta}{\text{SE}} + t_{1-\alpha, \nu}\, w\right)\right] f_W(w)\, dw$$

- For **multi-component hierarchical designs** ($R \ge 2$ or replicated interactions), independent orthogonal ANOVA mean squares $(MS_{\text{run},s}, MS_{\text{rep},s}, MS_{\text{si}})$ are simulated vectorially with Tab 4 REML's boundary zero-clamping and random Satterthwaite $\hat{\nu}_{\text{Satt}}$, matching empirical Tab 4 REML pass rates even at $R = 2$ and continuously as $\sigma_{\text{run}} \to 0$.
- **Unidentifiability guards:** Standalone 2-way frequentist TOST cannot pass ($0\%$ power) if $R = 1$ crossed with $\sigma_{\text{run}} > 0$ (run drift confounded with bias) or $I = 1$ with $\sigma_{\text{si}} > 0$ (matrix bias confounded with site bias).

#### 3. Three-Way Bayesian LMM ROPE Power (Sufficient-Statistic SNIS)
For each simulated dataset $m = 1, \dots, M$, exact orthogonal sufficient statistics $(\hat{\boldsymbol{\delta}}_m, SS_{\text{run},s}, SS_{\text{rep},s}, W_{\text{si}})$ are integrated against the **exact same prior and likelihood model** as Tab 4 PyMC NUTS using Self-Normalized Importance Sampling (SNIS):
- **Site contrasts:** For `vs Reference`, $\delta_{BA}, \delta_{CA} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \tau^2)$. For `All Pairwise`, a permutation-symmetric zero-sum Helmert prior guarantees equal marginal prior variance $\tau^2$ on all three contrasts $(\delta_{BA}, \delta_{CA}, \delta_{CB})$.
- **Variance priors:** By default, **all** within-site SDs ($\sigma_{\text{run},s}$, $\sigma_{\text{rep},s}$, $\sigma_{\text{si}}$) use weakly informative, physically anchored $\text{Half-}t_7(0, s_0)$ priors where $s_0 = 2.5 \max(\sigma_{\text{IP},s}, \sigma_{\text{si}})$ (independent of the acceptance margin $\Delta$), preventing margin-coupled tail inflation at $R = 2$ ($\text{df} = 1$) while letting transfer data drive equivalence and precision verdicts. When a user explicitly opts into an informative historical run prior for a validated site, $\sigma_{\text{run},s}^2 \sim \text{InverseGamma}(\nu_s/2,\, \nu_s s_{0,s}^2/2)$ (reducing analytically to a $\text{Student-}t(\nu_s, 0, s_{0,s})$ single-run shift at crossed $R=1$).
- **Hard unidentifiability guards:** Standalone 3-way equivalence is blocked (`Power = 0%`) if $I = 1$ with $\sigma_{\text{si}} > 0$, or if crossed $R = 1$ with $\sigma_{\text{run}} > 0$ and no opted-in historical run prior. Precision certification is blocked (`0%`) at crossed $R = 1$ ($\sigma_{\text{run}} > 0$), nested $R = 1$ ($\sigma_{\text{run}} > 0$ or $\sigma_{\text{si}} > 0$), or if a receiving site's opted-in prior $\nu_s$ exceeds the transfer's experimental run df.
- **Rao–Blackwellized equivalence & precision:** Conditional on each importance-weighted variance vector $\boldsymbol{\theta}^{(q)}$, $(\delta_{BA}, \delta_{CA}) \mid \mathbf{y}_m, \boldsymbol{\theta}^{(q)}$ is bivariate Normal; trial $m$ passes iff every required contrast satisfies either $\min\{P(c_k^\top \boldsymbol{\delta} > L \mid \mathbf{y}_m), P(c_k^\top \boldsymbol{\delta} < U \mid \mathbf{y}_m)\} \ge p_{\text{thresh}}$ (*Two One-Sided Posterior* default, matching TOST) or $P(L < c_k^\top \boldsymbol{\delta} < U \mid \mathbf{y}_m) \ge p_{\text{thresh}}$ (*Joint ROPE*), and (when enabled and identifiable) $P(\sigma_{\text{IP},s}/\sigma_{\text{IP},A} < R_{\max} \mid \mathbf{y}_m) \ge 1 - \alpha_{\text{prec}}$.

#### 4. Two-Way Precision Comparability Power (Burdick–Graybill MLS)
For multi-component linear combinations of orthogonal mean squares $\hat{\sigma}_{\text{IP},s}^2 = \sum_k c_{s,k} MS_{s,k}$, simple Satterthwaite $F$-tests break down in the left tail at small $R$ (because $\frac{1}{m}MS_{\text{run}} + (1-\frac{1}{m})MS_{\text{rep}}$ is bounded away from $0$ by $MS_{\text{rep}}$). Both planning and evaluation therefore use the exact **Burdick–Graybill / Ting et al. (1990) Modified Large Sample (MLS)** upper confidence bound on $\sigma_{\text{IP},\text{rec}}^2 / \sigma_{\text{IP},\text{ref}}^2$, evaluated simultaneously on the simulated mean squares so **Joint Power** captures exact mean–precision correlation (nested $R=1$ with $\sigma_{\text{run}} > 0$ is blocked as unidentifiable for per-site precision).

---
##### References
- **Schuirmann, D. J.** (1987). A comparison of the Two One-Sided Tests procedure and the Power Approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*, 15(6), 657–680.
- **Owen, D. B.** (1965). A special case of a bivariate non-central $t$-distribution. *Biometrika*, 52(3/4), 437–446.
- **Phillips, K. F.** (1990). Power of the Two One-Sided Tests procedure in bioequivalence. *Journal of Pharmacokinetics and Biopharmaceutics*, 18(2), 137–144.
- **Ting, N., Burdick, R. K., Graybill, F. A., Jeyaratnam, S., & Lu, T.-F. C.** (1990). Confidence intervals on linear combinations of variance components that are unrestricted in sign. *Journal of Statistical Computation and Simulation*, 35(3–4), 135–143.
- **Kruschke, J. K.** (2018). Rejecting or accepting parameter values in Bayesian estimation. *Advances in Methods and Practices in Psychological Science*, 1(2), 270–280.
- **Chatfield, M. J., & Borman, P. J.** (2009). Acceptance criteria for method equivalency assessments. *Analytical Chemistry*, 81(24), 9841–9848.
            """
        )


def render_tab4_math_methods() -> None:
    """Collapsible mathematical reference for Tab 4 (Hierarchical REML TOST & PyMC Bayesian LMM)."""
    with st.expander("📐 Statistical Methods: Hierarchical REML TOST & PyMC Bayesian LMM", expanded=False):
        st.markdown(
            r"""
#### A. Two-Way Evaluation — Hierarchical REML LMM + TOST

1. **REML Estimation (Patterson & Thompson, 1971; Searle et al., 1992):**
   Let $\mathbf{y} = X\boldsymbol{\beta} + \mathbf{e}$ with $\boldsymbol{\beta} = (\mu_A, \delta_B)^\top$ and heteroscedastic covariance matrix

   $$V(\boldsymbol{\theta}) = \sigma_{\text{item}}^2 Z_I Z_I^\top + \sigma_{\text{si}}^2 Z_{SI} Z_{SI}^\top + \sum_{s \in \{A, B\}} \sigma_{\text{run}, s}^2 Z_{R,s} Z_{R,s}^\top + \text{diag}\!\left(\sigma_{\text{rep}, s(n)}^2\right)$$

   REML is chosen over standard ML to eliminate downward small-sample bias in variance component estimates by minimizing:

   $$-2\ell_{\text{REML}}(\boldsymbol{\theta}) = \log|V| + \log|X^\top V^{-1} X| + (\mathbf{y} - X\hat{\boldsymbol{\beta}})^\top V^{-1} (\mathbf{y} - X\hat{\boldsymbol{\beta}})$$

   solved in component-normalized coordinates (within-cell variance scaling for within-site terms and between-item scaling for $\sigma_{\text{item}}^2$) using the exact analytic gradient $\frac{1}{2}[\text{tr}(P G_a) - \mathbf{y}^\top P G_a P \mathbf{y}]$ so large lot-to-lot spread never distorts repeatability convergence, with GLS estimate $\hat{\boldsymbol{\beta}} = (X^\top \hat{V}^{-1} X)^{-1} X^\top \hat{V}^{-1} \mathbf{y}$ and $\hat{C}_\beta = (X^\top \hat{V}^{-1} X)^{-1}$. (In the 1-observation-per-item paired case with negligible between-run variance, this reduces identically to the exact paired $t$-test.) Unidentifiable cases ($R=1$ crossed with planned $\sigma_{\text{run}} > 0$, or $I=1$ with planned $\sigma_{\text{si}} > 0$) are explicitly blocked from passing.

2. **Exact REML Satterthwaite Degrees of Freedom (Fai & Cornelius, 1996; Kuznetsova et al., 2017):**
   Rather than relying on anti-conservative asymptotic Wald $z$-intervals, small-sample degrees of freedom are computed from the REML projection matrix $P = \hat{V}^{-1} - \hat{V}^{-1} X \hat{C}_\beta X^\top \hat{V}^{-1}$ and REML Fisher information $\mathcal{I}_{\text{REML}}[a, b] = \frac{1}{2}\text{tr}(P G_a P G_b)$:

   $$\nu_{\text{Satt}} = \frac{2 \left(\mathbf{c}^\top \hat{C}_\beta \mathbf{c}\right)^2}{\mathbf{g}^\top \mathcal{I}_{\text{REML}}^{-1} \mathbf{g}}, \qquad g_a = \frac{\partial(\mathbf{c}^\top C_\beta \mathbf{c})}{\partial \theta_a}$$

3. **TOST Decision Rule (Schuirmann, 1987; FDA, 2001):**
   With $\hat{\delta} = \hat{\beta}_1$ and $\text{SE} = \sqrt{\mathbf{c}^\top \hat{C}_\beta \mathbf{c}}$:

   $$t_L = \frac{\hat{\delta} - L}{\text{SE}}, \quad p_L = 1 - F_{t, \nu_{\text{Satt}}}(t_L), \qquad t_U = \frac{U - \hat{\delta}}{\text{SE}}, \quad p_U = 1 - F_{t, \nu_{\text{Satt}}}(t_U)$$

   Equivalence is declared iff $p_{\text{TOST}} = \max(p_L, p_U) < \alpha$ (equivalently, the $100(1 - 2\alpha)\%$ confidence interval $\hat{\delta} \pm t_{1-\alpha, \nu_{\text{Satt}}}\text{SE}$ lies strictly inside $[L, U]$).

4. **Precision Comparability (Burdick–Graybill MLS Bound; Ting et al., 1990; Chatfield & Borman, 2009):**
   Using the orthogonal ANOVA mean squares $c_1 MS_{\text{run},s} + c_2 MS_{\text{rep},s}$ on `_y` (including exact Henderson III / unbalanced nested ANOVA decompositions when observations are missing), the one-sided $(1 - \alpha_{\text{prec}})$ **Modified Large Sample (MLS)** upper confidence bound $r_{\text{UCB}}$ on $\sigma_{\text{IP}, B} / \sigma_{\text{IP}, A}$ preserves nominal Type I error at small run counts $R$ (avoiding the left-tail bias of Satterthwaite $F$-tests) and reduces to the exact single $F$-test when only one residual component exists. Even when mean TOST uses pooled residuals, precision comparability is evaluated on unconstrained per-site orthogonal MS terms to preserve test independence. Precision passes iff $r_{\text{UCB}} < R_{\max}$. (Single-obs-per-item and nested $R=1$ with planned $\sigma_{\text{run}} > 0$ are marked unidentifiable.)

---

#### B. Three-Way Evaluation — Bayesian LMM (PyMC NUTS + ArviZ)

1. **Prior & Likelihood Specification:**
   - **Fixed Effects:** $\mu_A \sim \mathcal{N}(\bar{y},\, (10 \max(A_{\text{item}}, s_y))^2)$. In `vs Reference`, $\delta_{BA}, \delta_{CA} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0,\, \tau_{\text{prior}}^2)$ with $\delta_{CB} = \delta_{CA} - \delta_{BA}$. In `All Pairwise`, a permutation-symmetric zero-sum Helmert contrast prior gives all three contrasts $(\delta_{BA}, \delta_{CA}, \delta_{CB})$ identical marginal prior variance $\tau_{\text{prior}}^2$.
   - **Physically Anchored $\text{Half-}t_7$ Priors, Opt-In Historical $\text{InverseGamma}$ Run Priors, & Non-Centered Parameterization:**
     Non-centered parameterizations decouple random-effect scale and location to avoid Neal's funnel geometry. Across-item SD $\sigma_{\text{item}}$ uses a data-independent $\text{Half-}t_4(0, A_{\text{item}})$ prior ($A_{\text{item}} = \max(5\Delta, 2 s_{\text{item, plan}})$); by default, interaction $\sigma_{\text{si}}$, repeatability $\sigma_{\text{rep},s}$, and between-run $\sigma_{\text{run},s}$ all use weakly informative, physically anchored $\text{Half-}t_7(0, s_0)$ priors ($s_0 = 2.5 \max(\sigma_{\text{IP},s}, \sigma_{\text{si}})$, independent of $\Delta$). When a user explicitly opts into a historical between-run prior for a validated site ($s_{0,s} > 0$), $\sigma_{\text{run},s}^2 \sim \text{InverseGamma}(\nu_s/2, \nu_s s_{0,s}^2/2)$ across $R \ge 2$ (and exact marginal $\text{Student-}t(\nu_s, 0, s_{0,s})$ shift at crossed $R = 1$). Standalone equivalence is blocked if $I = 1$ with planned $\sigma_{\text{si}} > 0$ or crossed $R = 1$ with planned $\sigma_{\text{run}} > 0$ and no opted-in prior.
   - **Site Intermediate Precision:** $\sigma_{\text{IP}, s} = \sqrt{\sigma_{\text{run}, s}^2 + \text{Var}(\varepsilon_s)}$, where $\text{Var}(\varepsilon_s) = \sigma_{\text{rep}, s}^2$ for Normal errors and $\sigma_{\text{rep}, s}^2 \cdot \nu_{\text{obs}} / (\nu_{\text{obs}} - 2)$ under Student-$t$ likelihood ($\nu_{\text{obs}} > 2$). Precision certification requires $\ge 2$ experimental runs per site (blocked as unidentifiable FAIL at crossed $R = 1$ with $\sigma_{\text{run}} > 0$, nested $R = 1$ with $\sigma_{\text{run}} > 0$ or $\sigma_{\text{si}} > 0$, or if an opted-in receiving-site prior df exceeds experimental run df).
   - **Likelihood:**
     - *Default Normal:* $y_n \sim \mathcal{N}(\mu_n, \sigma_{\text{rep}, s(n)}^2)$
     - *Optional Robust Student-$t$ (Lange, Little & Taylor, 1989; Kruschke, 2013):* $y_n \sim \text{Student-}t(\nu_{\text{obs}}, \mu_n, \sigma_{\text{rep}, s(n)})$ with shifted exponential prior $(\nu_{\text{obs}} - 2) \sim \text{Exp}(1/28)$ ($\mathbb{E}[\nu_{\text{obs}}] = 30$, guaranteed finite variance), down-weighting anomalous observations without ad-hoc outlier deletion.

2. **Posterior Inference, Sampler & Convergence Verification (Hoffman & Gelman, 2014; Abril-Pla et al., 2023; Vehtari et al., 2021; Kumar et al., 2019):**
   - Sampled via **PyMC NUTS** and summarized via **ArviZ**.
   - **Mean Equivalence (Bayesian TOST / ROPE; Kruschke, 2018):** Computed directly from NUTS posterior draws $\{\delta_k^{(t)}\}_{t=1}^S$:

     $$\min\!\Big(P(\delta_k > L \mid \mathbf{y}),\; P(\delta_k < U \mid \mathbf{y})\Big) \ge p_{\text{thresh}} \quad (\text{Bayesian TOST default}), \qquad\text{or}\qquad P(L < \delta_k < U \mid \mathbf{y}) \ge p_{\text{thresh}} \quad (\text{Joint ROPE})$$

     Must hold simultaneously for `B vs A` and `C vs A` (plus `C vs B` when *All Pairwise* is selected — Bayesian Intersection–Union rule). The joint posterior probability $P(\forall k, L < \delta_k < U \mid \mathbf{y})$ is also reported for transparency. Reported intervals are exact **ArviZ Highest Density Intervals (HDI)**.
   - **Bayesian Precision Check:** For each receiving site $s \in \{B, C\}$:

     $$P\!\left(\frac{\sigma_{\text{IP}, s}}{\sigma_{\text{IP}, A}} < R_{\max} \;\middle|\; \mathbf{y}\right) \ge 1 - \alpha_{\text{prec}}$$

   - **Convergence Criteria (Vehtari et al., 2021):** Rank-normalized $\widehat{R} < 1.05$, Bulk/Tail $\text{ESS} \ge 400$, and $0$ NUTS divergent transitions.

---
##### References
- **Patterson, H. D., & Thompson, R.** (1971). Recovery of inter-block information when block sizes are unequal. *Biometrika*, 58(3), 545–554.
- **Fai, A. H.-T., & Cornelius, P. L.** (1996). Approximate $F$-tests of multiple degree of freedom hypotheses in generalized least squares analyses of unbalanced split-plot experiments. *Journal of Statistical Computation and Simulation*, 54(4), 363–378.
- **Kuznetsova, A., Brockhoff, P. B., & Christensen, R. H. B.** (2017). `lmerTest` Package: Tests in Linear Mixed Effects Models. *Journal of Statistical Software*, 82(13), 1–26.
- **Schuirmann, D. J.** (1987). A comparison of the Two One-Sided Tests procedure and the Power Approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*, 15(6), 657–680.
- **Gelman, A.** (2006). Prior distributions for variance parameters in hierarchical models. *Bayesian Analysis*, 1(3), 515–534.
- **Papaspiliopoulos, O., Roberts, G. O., & Sköld, M.** (2007). A general framework for the parametrization of hierarchical models. *Statistical Science*, 22(1), 59–73.
- **Betancourt, M., & Girolami, M.** (2015). Hamiltonian Monte Carlo for hierarchical models. In *Current Trends in Bayesian Methodology with Applications* (pp. 79–101). CRC Press.
- **Lange, K. L., Little, R. J. A., & Taylor, J. M. G.** (1989). Robust statistical modeling using the $t$ distribution. *Journal of the American Statistical Association*, 84(408), 881–896.
- **Kruschke, J. K.** (2013). Bayesian estimation supersedes the $t$ test. *Journal of Experimental Psychology: General*, 142(2), 573–603.
- **Kruschke, J. K.** (2018). Rejecting or accepting parameter values in Bayesian estimation. *Advances in Methods and Practices in Psychological Science*, 1(2), 270–280.
- **Hoffman, M. D., & Gelman, A.** (2014). The No-U-Turn Sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15(47), 1593–1623.
- **Abril-Pla, O., Andreani, V., Carroll, C., Dong, L., Fonnesbeck, C. J., Kochurov, M., Kumar, R., Lao, J., Luhmann, C. C., Martin, O. A., Osthege, M., Vieira, R., Wiecki, T., & Zinkov, R.** (2023). PyMC: a modern, and comprehensive probabilistic programming framework in Python. *PeerJ Computer Science*, 9, e1516.
- **Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C.** (2021). Rank-normalization, folding, and localization: An improved $\widehat{R}$ for assessing convergence of MCMC (with discussion). *Bayesian Analysis*, 16(2), 667–718.
- **Kumar, R., Carroll, C., Hartikainen, A., & Martin, O.** (2019). ArviZ a unified library for exploratory analysis of Bayesian models in Python. *Journal of Open Source Software*, 4(33), 1143.
            """
        )
