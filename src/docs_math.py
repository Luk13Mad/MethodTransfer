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
    """Collapsible mathematical reference for Tab 1 (Variance Components, Scale & Pooling)."""
    with st.expander("📐 Statistical Methods: Variance Model, Scale & Pooling", expanded=False):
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

#### 3. Estimation from Uploaded Data & df-Weighted Pooling
- **Multi-Factor Unbalanced-Safe ANOVA (Searle, Casella & McCulloch, 1992):**
  - *Crossed `item × run` data:* Estimated via **Henderson Method III** (orthogonal fitting-constants sums of squares $R(\text{run} \mid \text{item})$, $R(\text{item} \mid \text{run})$, and residual $df_e = N - \text{rank}([Z_I, Z_R])$), cleanly separating run, item, and repeatability variance even at $K = 1$ replicate per cell.
  - *Nested `run(item)` data:* Estimated via exact two-stage unbalanced nested ANOVA ($df_{\text{item}} = I - 1$, $df_{\text{run}} = C - I$, $df_{\text{rep}} = N - C$) with exact expected mean square coefficients $(k_1, k_2, k_3)$.
  - *Multi-site shared items:* Site × Item interaction subtracts exact per-cell harmonic error ($\overline{\sigma_{\text{rep}}^2}/n_h$ for crossed runs; $\overline{\sigma_{\text{run}}^2}/R_h + \overline{\sigma_{\text{rep}}^2}/n_h$ for nested runs), and across-item variance uses $(MS_{\text{item, multi}} - MS_{\text{int}})/S$ so $\sigma_{\text{site}\times\text{item}}^2$ is never double-counted.
  - *Satterthwaite degrees of freedom:* Applied strictly to orthogonal/independent linear combinations of mean squares $\sum_k c_k MS_k$ (Satterthwaite, 1946).

- **Mixing / Pooling Data + Manual Inputs (Burdick & Graybill, 1992):** Multiple independent variance estimates $(s_m, \nu_m)$ are combined via df-weighted sums of squares:

$$s_{\text{pool}} = \sqrt{\frac{\sum_m \nu_m s_m^2}{\sum_m \nu_m}}, \qquad \nu_{\text{pool}} = \sum_m \nu_m$$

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
    """Collapsible mathematical reference for Tab 2 (Power Analysis, GLS & Assurance)."""
    with st.expander("📐 Statistical Methods: Power Analysis, GLS Variance & Assurance", expanded=False):
        st.markdown(
            r"""
#### 1. Contrast Variance for Balanced, Unbalanced & Partially Paired Designs
For site $s$ with $(I_s, R_s, K_s)$ items, runs, and replicates, define the within-item average variance $d_s$ and crossed-run variance $D_{\text{run}, s}$:
- **Crossed runs** (each run measures all $I_s$ items):
  $$d_s = \sigma_{\text{si}}^2 + \frac{\sigma_{\text{rep}, s}^2}{R_s K_s}, \qquad D_{\text{run}, s} = \frac{\sigma_{\text{run}, s}^2}{R_s}$$
- **Nested runs** (independent runs per item):
  $$d_s = \sigma_{\text{si}}^2 + \frac{\sigma_{\text{run}, s}^2}{R_s} + \frac{\sigma_{\text{rep}, s}^2}{R_s K_s}, \qquad D_{\text{run}, s} = 0$$

Under Generalized Least Squares for linear mixed models (Laird & Ware, 1982; Searle et al., 1992), applying the Woodbury matrix identity gives the exact covariance of the GLS site mean estimates $\hat{\boldsymbol{\mu}}$:

$$\text{Cov}(\hat{\boldsymbol{\mu}}) = \left(X^\top V_{\text{items}}^{-1} X\right)^{-1} + \text{diag}(D_{\text{run}})$$

Special cases for comparing Site $B$ vs. Site $A$:
- **Fully Paired ($I_A = I_B = I$):** Across-item SD $\sigma_{\text{item}}$ cancels completely:
  $$\text{Var}(\hat{\delta}) = \frac{d_A + d_B}{I} + D_{\text{run}, A} + D_{\text{run}, B}$$
- **Unpaired:** Independent items at each site include $\sigma_{\text{item}}^2$:
  $$\text{Var}(\hat{\delta}) = \frac{\sigma_{\text{item}}^2 + d_A}{I_A} + \frac{\sigma_{\text{item}}^2 + d_B}{I_B} + D_{\text{run}, A} + D_{\text{run}, B}$$
- **Partially Paired ($I_A \neq I_B$):** The $2\times 2$ (or $3\times 3$) GLS Fisher information matrix combines exact within-item precision from the shared lots with inverse-variance-weighted information from extra lots.

#### 2. Two-Way TOST Exact Power (Owen's Q Quadrature)
TOST (Schuirmann, 1987) declares equivalence at one-sided level $\alpha$ iff both $(\hat{\delta} - L)/\widehat{\text{SE}} > t_{1-\alpha,\nu}$ and $(U - \hat{\delta})/\widehat{\text{SE}} > t_{1-\alpha,\nu}$. Writing $W = \widehat{\text{SE}}/\text{SE} = \sqrt{\chi^2_\nu / \nu}$, exact TOST power follows the bivariate noncentral $t$ / Owen's $Q$ formulation (Owen, 1965; Phillips, 1990), evaluated here via 64-point Gauss–Legendre quadrature directly in $w$-space (eliminating the $x^{-1/2}$ singularity at $\nu < 2$):

$$\text{Power}_{\text{TOST}}(\delta) = \int_0^{W_{\max}} \left[\Phi\!\left(\frac{U - \delta}{\text{SE}} - t_{1-\alpha, \nu}\, w\right) - \Phi\!\left(\frac{L - \delta}{\text{SE}} + t_{1-\alpha, \nu}\, w\right)\right] f_W(w)\, dw$$

where $W_{\max} = \frac{U - L}{2\, t_{1-\alpha, \nu}\, \text{SE}}$ and $\nu$ is computed from exact orthogonal-MS Satterthwaite formulas (per draw in Assurance Power). Standalone 2-way frequentist TOST requires $R \ge 2$ runs whenever $\sigma_{\text{run}} > 0$, because a single run's shift is confounded with site bias and unidentifiable without external priors.

#### 3. Three-Way Bayesian LMM ROPE Power (Hierarchical Monte Carlo)
For each simulated experiment $m = 1, \dots, M$, full hierarchical data are generated for Sites $A, B, C$ (using exact two-way within-site residual $df = IRK - I - R + 1$ for crossed runs, including $K = 1$). The estimated contrast vector $\hat{\boldsymbol{\delta}}_m = (\hat{\delta}_{BA}, \hat{\delta}_{CA})^\top$ and correlated $2\times 2$ covariance $\hat{\Sigma}_m$ (preserving the positive correlation induced by shared Reference Site $A$) are updated with the weakly informative prior $\boldsymbol{\delta} \sim \mathcal{N}(\mathbf{0}, \tau^2 I_2)$:

$$\Sigma_{\text{post}} = \left(\hat{\Sigma}_m^{-1} + \tau^{-2} I_2\right)^{-1}, \qquad \boldsymbol{\mu}_{\text{post}} = \Sigma_{\text{post}} \hat{\Sigma}_m^{-1} \hat{\boldsymbol{\delta}}_m$$

Trial $m$ succeeds iff every required contrast $\mathbf{c}_k^\top \boldsymbol{\delta}$ satisfies the Region of Practical Equivalence (ROPE) decision criterion (Kruschke, 2018) using contrast-specific per-trial Satterthwaite Student-$t$ marginal posteriors:

$$P\!\left(L < \mathbf{c}_k^\top \boldsymbol{\delta} < U \mid \mathbf{y}_m\right) \ge p_{\text{ROPE}}$$

For single-run designs ($R = 1$ with $\sigma_{\text{run}} > 0$), both planning and Tab 4 PyMC inject the historical $\text{Student-}t(\nu_{\text{run}}, 0, s_{\text{run}})$ single-run shift prior so intervals remain calibrated. Boundary false equivalence is checked across all worst-case null vertices (including $(U,0)$, $(L,0)$, $(0,U)$, $(0,L)$, and $(-U/2, +U/2)$ in All Pairwise mode).

#### 4. Assurance (Predictive) Power
Standard plug-in power treats historical SDs as known constants, overstating success probability when historical df $\nu_c$ is small. Following the Bayesian assurance framework (O'Hagan, Stevens & Campbell, 2005), true variances are drawn from their Scaled-Inverse-$\chi^2$ posterior:

$$\sigma_c^2 \sim \frac{\nu_c s_c^2}{\chi^2_{\nu_c}}$$

Receiving sites copied from Reference Site A share Site A's method-level variance draw (scaled by the inflation factor) plus independent receiving-site prior certainty spread so epistemic uncertainty is neither artificially averaged away nor blindly inherited from Site A's df.

#### 5. Precision Comparability Power
For testing $H_0: \sigma_{\text{IP}, \text{rec}} / \sigma_{\text{IP}, \text{ref}} \ge R_{\max}$ vs. $H_1: \sigma_{\text{IP}, \text{rec}} / \sigma_{\text{IP}, \text{ref}} < R_{\max}$ at true ratio $r$ (Chatfield & Borman, 2009; Burdick & Graybill, 1992):

$$\text{Power}_{\text{prec}} = F_{\nu_{\text{rec}}, \nu_{\text{ref}}}\!\left(\frac{R_{\max}^2}{r^2}\, F_{\alpha_{\text{prec}}, \nu_{\text{rec}}, \nu_{\text{ref}}}\right)$$

---
##### References
- **Schuirmann, D. J.** (1987). A comparison of the Two One-Sided Tests procedure and the Power Approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*, 15(6), 657–680.
- **Owen, D. B.** (1965). A special case of a bivariate non-central $t$-distribution. *Biometrika*, 52(3/4), 437–446.
- **Phillips, K. F.** (1990). Power of the Two One-Sided Tests procedure in bioequivalence. *Journal of Pharmacokinetics and Biopharmaceutics*, 18(2), 137–144.
- **Laird, N. M., & Ware, J. H.** (1982). Random-effects models for longitudinal data. *Biometrics*, 38(4), 963–974.
- **O'Hagan, A., Stevens, J. W., & Campbell, M. J.** (2005). Assurance in clinical trial design. *Pharmaceutical Statistics*, 4(3), 187–201.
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

   with GLS estimate $\hat{\boldsymbol{\beta}} = (X^\top \hat{V}^{-1} X)^{-1} X^\top \hat{V}^{-1} \mathbf{y}$ and $\hat{C}_\beta = (X^\top \hat{V}^{-1} X)^{-1}$. (In the 1-observation-per-item paired case, this reduces identically to the exact paired $t$-test.)

2. **Exact REML Satterthwaite Degrees of Freedom (Fai & Cornelius, 1996; Kuznetsova et al., 2017):**
   Rather than relying on anti-conservative asymptotic Wald $z$-intervals, small-sample degrees of freedom are computed from the REML projection matrix $P = \hat{V}^{-1} - \hat{V}^{-1} X \hat{C}_\beta X^\top \hat{V}^{-1}$ and REML Fisher information $\mathcal{I}_{\text{REML}}[a, b] = \frac{1}{2}\text{tr}(P G_a P G_b)$:

   $$\nu_{\text{Satt}} = \frac{2 \left(\mathbf{c}^\top \hat{C}_\beta \mathbf{c}\right)^2}{\mathbf{g}^\top \mathcal{I}_{\text{REML}}^{-1} \mathbf{g}}, \qquad g_a = \frac{\partial(\mathbf{c}^\top C_\beta \mathbf{c})}{\partial \theta_a}$$

3. **TOST Decision Rule (Schuirmann, 1987; FDA, 2001):**
   With $\hat{\delta} = \hat{\beta}_1$ and $\text{SE} = \sqrt{\mathbf{c}^\top \hat{C}_\beta \mathbf{c}}$:

   $$t_L = \frac{\hat{\delta} - L}{\text{SE}}, \quad p_L = 1 - F_{t, \nu_{\text{Satt}}}(t_L), \qquad t_U = \frac{U - \hat{\delta}}{\text{SE}}, \quad p_U = 1 - F_{t, \nu_{\text{Satt}}}(t_U)$$

   Equivalence is declared iff $p_{\text{TOST}} = \max(p_L, p_U) < \alpha$ (equivalently, the $100(1 - 2\alpha)\%$ confidence interval $\hat{\delta} \pm t_{1-\alpha, \nu_{\text{Satt}}}\text{SE}$ lies strictly inside $[L, U]$).

4. **Precision Comparability ($F$-Test; Burdick & Graybill, 1992; Chatfield & Borman, 2009):**
   With REML-estimated site intermediate precision SDs $\hat{s}_{\text{IP}, A}, \hat{s}_{\text{IP}, B}$ and REML Fisher-information Satterthwaite df $\nu_A, \nu_B$ computed strictly on the analysis scale (guarded by independent-MS ANOVA df when a run component hits the zero boundary), the one-sided $(1 - \alpha_{\text{prec}})$ upper confidence bound on $\sigma_{\text{IP}, B} / \sigma_{\text{IP}, A}$ is:

   $$r_{\text{UCB}} = \frac{\hat{s}_{\text{IP}, B}}{\hat{s}_{\text{IP}, A}} \sqrt{F_{1-\alpha_{\text{prec}}, \nu_A, \nu_B}}$$

   Precision passes iff $r_{\text{UCB}} < R_{\max}$.

---

#### B. Three-Way Evaluation — Bayesian LMM (PyMC NUTS + ArviZ)

1. **Prior & Likelihood Specification:**
   - **Fixed Effects:** $\mu_A \sim \mathcal{N}(\bar{y},\, (10 s_y)^2)$, $\delta_{BA}, \delta_{CA} \sim \mathcal{N}(0,\, \tau_{\text{prior}}^2)$, with deterministic contrast $\delta_{CB} = \delta_{CA} - \delta_{BA}$.
   - **Weakly Informative Half-$t_4$ SD Priors (Gelman, 2006) & Non-Centered Parameterization (Papaspiliopoulos, Roberts & Sköld, 2007; Betancourt & Girolami, 2015):**
     Non-centered parameterizations decouple random-effect scale and location to prevent Neal's funnel geometry and NUTS divergences in small hierarchical studies. For each identifiable group $g \in \{\text{item},\, \text{site}\times\text{item},\, \text{run}_s\}$:
     $$\sigma_g \sim \text{Half-}t_4(0, A_g), \qquad \mathbf{z}_g \sim \mathcal{N}(\mathbf{0}, I), \qquad \mathbf{u}_g = \sigma_g \mathbf{z}_g$$
     where $A_{\text{item}} = 1.5 s_y$ and $A_{\text{within}} = 1.5 \max(s_{\text{within}}, 0.1 s_y)$. When a site has only 1 observed run ($R = 1$) while planned $\sigma_{\text{run}, s} > 0$, an analytical $\text{Student-}t(\nu_{\text{run}, s}, 0, s_{\text{run}, s})$ shift is injected to account for the unidentifiable single-run confounding.
   - **Site Residual SDs & Intermediate Precision:** $\sigma_{\text{rep}, s} \sim \text{Half-}t_4(0, A_{\text{within}})$ per site $s \in \{A, B, C\}$, and deterministic $\sigma_{\text{IP}, s} = \sqrt{\sigma_{\text{run}, s}^2 + \sigma_{\text{rep}, s}^2}$.
   - **Likelihood:**
     - *Default Normal:* $y_n \sim \mathcal{N}(\mu_n, \sigma_{\text{rep}, s(n)}^2)$
     - *Optional Robust Student-$t$ (Lange, Little & Taylor, 1989; Kruschke, 2013):* $y_n \sim \text{Student-}t(\nu_{\text{obs}}, \mu_n, \sigma_{\text{rep}, s(n)})$ with shifted exponential prior $(\nu_{\text{obs}} - 1) \sim \text{Exp}(1/29)$, down-weighting anomalous observations without ad-hoc outlier deletion.

2. **Posterior Inference, Sampler & Convergence Verification (Hoffman & Gelman, 2014; Abril-Pla et al., 2023; Vehtari et al., 2021; Kumar et al., 2019):**
   - Sampled via **PyMC NUTS** and summarized via **ArviZ**.
   - **Mean Equivalence (ROPE; Kruschke, 2018):** Computed directly from NUTS posterior draws $\{\delta_k^{(t)}\}_{t=1}^S$:

     $$P(L < \delta_k < U \mid \mathbf{y}) = \frac{1}{S}\sum_{t=1}^{S} \mathbb{I}\!\left(L < \delta_k^{(t)} < U\right) \ge p_{\text{ROPE}}$$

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
