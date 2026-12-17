"""Practical situation guides (especially under incomplete knowledge) and FAQ for Tab 5.

ARCHITECTURAL ROLE (UI Documentation Module — Streamlit allowed here):
- Owns Tab 5 (`5. Guides & FAQ`) scenario walkthroughs and FAQs.
- Keep statistical guidance consistent with actual behavior in `power_analysis.py` and `src/evaluation/`.
"""

from __future__ import annotations

import streamlit as st


def render_guides_and_faq() -> None:
    """Render Tab 5: Practical Situation Guides & Frequently Asked Questions."""
    st.markdown("### Practical Guides & Frequently Asked Questions")
    st.caption(
        "Scenario-based walkthroughs for planning and evaluating method transfers—especially when "
        "historical data are incomplete or logistics constrain your experiment."
    )

    # ------------------------------------------------------------------
    # PART A: PRACTICAL SITUATION GUIDES
    # ------------------------------------------------------------------
    st.markdown("## Part 1 — Situation Guides (Dealing with Incomplete Knowledge & Real-World Constraints)")

    with st.expander(
        "🧭 Guide 1: \"I have no idea how to set Site × Item Interaction — should I leave it at 0?\"",
        expanded=True,
    ):
        st.markdown(
            """
**What Site × Item Interaction actually means:**  
Even when the *same* lots are sent to Site A and Site B (a paired design), the difference between Site B and Site A might not be identical on every lot. For instance, Site B might read `+0.6` higher than Site A on Lot 1, `-0.5` lower on Lot 2, and `+0.1` on Lot 3—perhaps due to subtle sample-matrix effects, column-batch differences, or reagent/fixture sensitivity across lots. That lot-to-lot wobble in the site difference is the **Site × Item Interaction SD** ($\\sigma_{\\text{site}\\times\\text{item}}$).

**What happens if you leave it at `0` (empty)?**
- **During Planning (Tab 2):** Setting it to `0` assumes the site offset is strictly constant across all lots. If a real interaction actually exists in the lab, your planned power calculation will be **too optimistic**. Crucially, interaction noise scales as $2\\sigma_{\\text{si}}^2 / n_{\\text{items}}$—meaning **adding more runs or replicates on the same 2–3 lots cannot fix it**. Only testing **more distinct items/lots** reduces interaction error.
- **During Evaluation (Tab 4):** Leaving it at `0` during planning does **not** blind the final statistical analysis. As long as your completed dataset has at least 2 shared items with replicated observations per `(site, item)` cell, both the **Two-Way REML TOST** and the **Three-Way PyMC Bayesian LMM** automatically estimate `site_by_item_sd` from the actual lab data and widen the CI / HDI accordingly. The risk of leaving it at `0` is therefore a **planning risk**: you may run too few lots and end up with a wider-than-expected interval that fails to clear equivalence.

**What you should do when you have no prior multi-site data:**
1. **Simple, well-behaved matrices** (e.g., purified reference solutions, clean small-molecule assays): Leaving `Site × Item SD = 0` as your baseline is reasonable, *provided* you still plan at least **3–5 distinct lots** so the evaluation can detect any surprise interaction.
2. **Complex or biological matrices** (e.g., cell-based bioassays, ELISA, formulated products, multi-component parts): **Do a 30-second sensitivity check.** Temporarily set `Site × Item SD` to **25%–50% of your Repeatability SD** (or roughly **10%–15% of your equivalence margin $\\Delta$**) with `df = 10` in Tab 1, and inspect Joint Power in Tab 2.
   - If power barely moves, your design is already resilient.
   - If power drops sharply (which happens when `n_items` is only 2 or 3), add 1–2 extra lots rather than piling more replicates onto the same lots.
3. **If you have multi-site pilot data:** Upload it in Tab 1 with both `site` and `item` columns mapped—the app automatically estimates `Site × Item SD` and its df from the shared items.
            """
        )

    with st.expander(
        "🧭 Guide 2: \"I have validation data for Sending Site A, but zero data for Receiving Site B (and C)\"",
        expanded=False,
    ):
        st.markdown(
            """
This is the single most common method transfer situation: the sending lab has months of method validation or QC history, while the receiving lab(s) are running the method for the very first time.

**Recommended setup in Tab 1:**
1. Upload Site A's historical CSV/Excel file (with `lot`/`item` and `run`/`day` columns mapped if available) and set **Site A** to **`From Uploaded Data`**.
2. For **Site B** (and **Site C** in a 3-way transfer), choose **`Copy from Site A (+ optional inflation)`**.
3. Set the **Conservative SD Inflation Factor** to **`1.15×` to `1.25×`** (i.e., assume 15%–25% higher variability at the receiving lab).

**Why not just leave the inflation factor at `1.00×`?**  
Receiving labs typically experience slightly higher initial variability due to new operators, unfamiliar instruments, fresh column lots, or environmental differences. Planning at `1.00×` leaves zero buffer if Site B is even modestly noisier than Site A—and if you also enable the **Precision Comparability Check**, planning at `1.15×–1.20×` gives you a realistic view of whether your run count can actually pass the SD-ratio limit.

**What to check in Tab 2:**
- Keep **Propagate Historical df Uncertainty (Assurance Power)** turned **ON**. If Site A's uploaded file only had 3–4 historical runs (`df = 2–3`), Assurance Power will honestly reflect the risk that Site A's true between-run SD is larger than that small sample suggested.
- Check the **Operating Characteristic Curve (Power vs. True Bias)**: verify that your design still retains reasonable power (e.g., $\\ge 75\\%$) even if the receiving site has a small realistic offset such as **20%–30% of $\\Delta$**, rather than only working at an idealized zero bias.
            """
        )

    with st.expander(
        "🧭 Guide 3: \"I only know total Intermediate Precision (or %CV) — I don't know the Run vs. Repeatability split\"",
        expanded=False,
    ):
        st.markdown(
            """
Many method validation reports summarize precision with a single number—for example, *"Intermediate Precision = 2.0% CV (df = 15)"*—without breaking out how much came from day-to-day / analyst-to-analyst differences (`Between-Run SD`) versus within-run duplicates (`Repeatability SD`).

**Recommended setup in Tab 1:**
1. Switch the site's **Parameterization** radio to **`Combined Intermediate Precision`**.
2. Enter your known Intermediate Precision SD (or `%CV` on the Relative scale) and its approximate `df`.
3. Set **`Between-Run Share of Variance (%)`** carefully—do **not** leave it at `0%` unless you are truly certain there is zero day/calibration/analyst drift!

**What are the consequences of guessing the split wrong?**
- **Underestimating the Between-Run share (e.g., setting `0%` when true share is `50%`):** The planner treats all measurements as independent replicates, so it may recommend *1 run × 6 replicates*. In reality, 6 replicates inside 1 run do not average out day-to-day drift at all—your real transfer will be severely underpowered.
- **Overestimating the Between-Run share (e.g., setting `80%` when true share is `20%`):** The planner shifts effort toward *more runs* and *fewer replicates per run* (e.g., 4 runs × 1 replicate instead of 2 runs × 2 replicates). Notice this asymmetry: **spreading the same total measurements across more runs is almost always statistically safer** (it protects against run drift AND still reduces repeatability noise by the same total $N$!), costing only scheduling effort rather than statistical validity.

**Practical rule of thumb:**  
Start with **`50%` Between-Run Share** (a balanced split between run and repeatability variance), then run a quick check at **`70%`**. Choose a design (usually $\\ge 3$ runs) that hits your target power under both settings.
            """
        )

    with st.expander(
        "🧭 Guide 4: \"I only have rough expert estimates — what should I enter for Degrees of Freedom (df)?\"",
        expanded=False,
    ):
        st.markdown(
            """
The `df` fields in **Tab 1** do **not** represent how many samples you plan to run in the transfer—they represent **how much historical evidence backs your prior SD guess**. When **Assurance Power** is enabled in Tab 2, the app draws plausible true variances from a Scaled-Inverse-$\\chi^2(\\text{df}, s^2)$ distribution around your entered SD.

**How to choose `df` under incomplete knowledge:**
- **Pure expert guess / no data ("probably around 1.5% CV"):** Use **`df = 5` to `8`**. This tells the planner your SD is uncertain (roughly $\\pm 40\\%$–$60\\%$ uncertainty), so Assurance Power automatically adds a safety margin to your DoE.
- **Tiny feasibility / pilot study (e.g., 3 runs or 4 lots):** Use the actual grouping df, **`n - 1`** (e.g., `df = 2` or `3`). Expect Assurance Power to be noticeably lower than Conditional Power—that gap is a real warning that your pilot SD could easily be an underestimate.
- **Established QC method with long control-chart history:** Use **`df = 30` to `100+`**. At high `df`, Assurance Power and Conditional Power virtually coincide.

**What happens if you ignore `df` (or turn Assurance Power OFF)?**  
You only see **Conditional Power**—the probability of passing *if the true unknown SDs happen to equal your exact point guesses*. When historical `df` is small (say `df = 4`), there is a substantial chance the true SD is 1.3–1.5× higher than your estimate; ignoring that uncertainty is one of the most common reasons real method transfers fail despite looking "85% powered" on paper.
            """
        )

    with st.expander(
        "🧭 Guide 5: \"Logistics constrains our experiment (1 day only, scarce lots, or unequal site capacities)\"",
        expanded=False,
    ):
        st.markdown(
            """
Real labs rarely have unlimited material, instruments, or analyst time. Here is how to configure the planner for the three most common logistical bottlenecks:

**Scenario A — "We only have 1 day at the receiving lab (`Runs = 1`)"**
- You *can* enter `Runs = 1` in Tab 2.
- If `Between-Run SD = 0`, everything works smoothly.
- If `Between-Run SD > 0`, a single run's calibration/day shift moves every sample at that site together and is **confounded with fixed site bias** (not within-site residual noise):
  - In **Two-Way Frequentist TOST**, standalone equivalence is **unidentifiable** (`Power = 0%`) because a single run cannot estimate or bound between-run drift; you must run `Runs >= 2` (or justify `Between-Run SD = 0`).
  - In **Three-Way Bayesian LMM**, both Tab 2 Planning and Tab 4 PyMC explicitly inject your historical `Between-Run SD` prior as a `Student-t` shift so posterior intervals remain calibrated—but conclusions then rely directly on that historical prior rather than standalone run evidence.
- *Lab workaround:* If you must finish in one calendar day, consider executing **2 independent calibrations, 2 instruments, or 2 analysts** on that day and logging them as `Run-01` and `Run-02` (`Runs = 2`).

**Scenario B — "We only have 2 or 3 lots available to ship"**
- Always select **Paired / Crossed (same lots at all sites)** so across-item variability cancels out.
- In Tab 2's **DoE Sample Size Search**, pin the **Items Range** slider to your exact cap (e.g., `3` to `3`) and sweep only **Runs** and **Replicates**.
- Be cautious about `Site × Item Interaction`: with only 2–3 lots, any lot-dependent matrix effect will strongly limit power (see Guide 1).

**Scenario C — "Site A already has plenty of capacity (or existing runs), while Site B/C is tightly constrained"**
- Check **`Unbalanced / Site-Specific Design`** in Tab 2 and enter each site's exact logistical `(Items, Runs, Reps)`.
- In **Paired** mode, if Site A tests 6 lots and Site B tests 4, `Lot-01` through `Lot-04` are paired across both sites and Site A's extra 2 lots are incorporated via exact GLS.
- In the **DoE Sample Size Search**, select **`Optimize Receiving Site(s) only (keep Site A fixed)`** to find the smallest effort needed at Site B (and C) given Site A's fixed capacity.
            """
        )

    with st.expander(
        "🧭 Guide 6: \"Should I plan with Assumed True Bias = 0? And should I enable the Precision Check?\"",
        expanded=False,
    ):
        st.markdown(
            """
**Setting Assumed True Bias ($\\delta_{\\text{true}}$):**  
Planning strictly at $\\delta = 0$ assumes both sites have *literally identical* long-run means. In practice, tiny calibration differences, reference-standard lot shifts, or instrument tolerances often create a small real offset (say, 15%–30% of the equivalence margin $\\Delta$) that is still practically equivalent—yet large enough to collapse power if your design was sized tightly at $\\delta = 0$.
- *Best practice:* Aim for $\\ge 80\\%$–$90\\%$ power at a **small non-zero assumed bias** (e.g., `20%–25%` of $\\Delta$), or inspect the **Operating Characteristic Curve** in Tab 2 to confirm the curve has a wide, flat plateau inside the equivalence region rather than a sharp peak right at `0`.

**Enabling the Precision / SD Comparability Check:**  
Mean equivalence alone does *not* guarantee the receiving lab is as precise as the sending lab—a noisy receiving lab can occasionally pass mean equivalence if its sample average happens to land near zero.
- Turn **ON** `Include Precision / SD Ratio Comparability Check` whenever your SOP/protocol requires demonstrating that receiving-site intermediate precision is no worse than $R_{\\max}\\times$ the sending site (common choices: `1.5×` to `2.0×`).
- *Expect a larger DoE:* Bounding a variance ratio statistically requires noticeably more degrees of freedom (more runs and replicates) than bounding a mean difference. If Joint Power drops steeply when you toggle it on, check the **Criterion Breakdown** chart in Tab 2 to see whether mean equivalence or precision comparability is the bottleneck.
            """
        )

    with st.expander(
        "🧭 Guide 7: \"How do I choose 3-Way criteria and troubleshoot Tab 4 Evaluation (PyMC & TOST)?\"",
        expanded=False,
    ):
        st.markdown(
            """
**Choosing `vs Reference` vs. `All Pairwise` in a 3-Way Transfer (A → B & C):**
- Choose **`vs Reference only (B vs A, C vs A)`** when Site A is the established master/reference lab and you simply need to qualify Site B and Site C independently against Site A in one parallel study.
- Choose **`All Pairwise (B vs A, C vs A, and C vs B)`** when Sites B and C must also be mutually interchangeable (for example, commercial release labs or stability sites where a batch might be tested at Site B at $t=0$ and Site C at $t=12$ months). Note that because B could drift slightly positive and C slightly negative, `All Pairwise` requires higher precision (slightly more runs/lots) to keep joint power high.

**Troubleshooting Tab 4 Evaluation Results:**
- **Mean PASS, Precision FAIL:** The receiving lab is unbiased on average, but its scatter/run-to-run noise is too high (or too few runs were executed to bound the SD ratio tightly). Inspect the **Data Profile (Item × Site)** and **Variance Components** tabs to see whether the excess scatter is within-run repeatability or between-run drift.
- **PyMC NUTS Divergences > 0 or ArviZ $\\widehat{R} > 1.05$:** Open **PyMC NUTS Sampler & Likelihood Settings** in Tab 4, raise **`NUTS target_accept`** from `0.92` to **`0.96–0.98`**, and increase **`Tune / Chain`** to `1200–1500`. Small datasets with near-zero random-effect variance occasionally need a higher `target_accept` to navigate tight posterior geometry cleanly.
- **Suspected outlier in the Residual / Q-Q Plot:** Never delete a lab measurement without an assignable laboratory root cause. Instead, in a 3-way transfer you can re-run Tab 4 with **`Use Robust Student-t Likelihood`** checked as a **sensitivity analysis**—if both Normal and Student-$t$ models agree on PASS/FAIL, your conclusion is robust to the extreme point.
            """
        )

    # ------------------------------------------------------------------
    # PART B: FREQUENTLY ASKED QUESTIONS (FAQ)
    # ------------------------------------------------------------------
    st.divider()
    st.markdown("## Part 2 — Frequently Asked Questions (FAQ)")

    faqs: list[tuple[str, str]] = [
        (
            "Why use Equivalence Testing (TOST / Bayesian ROPE) instead of a standard t-test or ANOVA?",
            "A standard difference test ($H_0: \\mu_B = \\mu_A$) asks whether sites are *detectably different*. "
            "If you run a sloppy, underpowered experiment with huge noise, a standard t-test gives $p > 0.05$—falsely "
            "rewarding poor precision with a 'no significant difference' verdict! Equivalence testing flips the burden of proof: "
            "you must actively prove with high confidence that the true difference lies *inside* $[-\\Delta, +\\Delta]$.",
        ),
        (
            "Why does Paired mode give much higher power than Unpaired—and when must I use Unpaired?",
            "In a **Paired** design, the exact same lots (`Lot-01`, `Lot-02`, …) are split and measured at every site, "
            "so true lot-to-lot differences ($\\sigma_{\\text{item}}$) cancel out when subtracting Site A from Site B. "
            "Use **Unpaired** only when samples cannot be shared across sites (e.g., destructive single-unit testing, "
            "unstable samples that cannot be shipped, or independently manufactured local batches).",
        ),
        (
            "What is the difference between Crossed runs and Nested runs?",
            "- **Crossed runs:** Each analytical run/day at a site tests *all* planned items (e.g., Day 1 runs Lots 1–4; Day 2 runs Lots 1–4). "
            "Between-run variance is divided by $n_{\\text{runs}}$.\n"
            "- **Nested runs:** Each item gets its own completely separate runs (e.g., Lot 1 is run on Days 1 & 2; Lot 2 is run on Days 3 & 4). "
            "That creates $n_{\\text{items}} \\times n_{\\text{runs}}$ distinct runs per site, so between-run variance is divided by $n_{\\text{items}} \\times n_{\\text{runs}}$. "
            "Only pick *Nested* if your lab will genuinely execute separate independent runs for every item.",
        ),
        (
            "Should I use Absolute scale (±Δ) or Relative / % (Log) scale?",
            "- Choose **Absolute** when your acceptance criterion is stated in fixed native units (e.g., $\\pm 2.0\\%$ Label Claim, $\\pm 0.15$ pH units, $\\pm 0.5\\text{ mm}$) "
            "and measurement SD is roughly constant across the range.\n"
            "- Choose **Relative / % (Log)** when measurement noise scales proportionally with concentration/magnitude (constant `%CV`, typical for potency/bioassays, trace impurities, or multi-decade concentrations) "
            "and acceptance is defined as a ratio or percentage (e.g., 95%–105% GMR).",
        ),
        (
            "What is the difference between Conditional Power, Assurance Power, and Joint Power?",
            "- **Conditional Power:** Mean equivalence power assuming the true SDs equal your exact entered point estimates.\n"
            "- **Assurance Power:** Mean equivalence power averaged over the uncertainty in your historical SDs given their degrees of freedom (`df`).\n"
            "- **Joint Power:** Overall probability that *every* active criterion passes simultaneously—including all pairwise contrasts (in 3-way) AND the precision SD-ratio check (if enabled). Use **Joint Power** to size your study.",
        ),
        (
            "What is 'Boundary False Equivalence Rate' in Tab 2, and what value should I expect?",
            "It checks the probability of wrongly declaring equivalence when the true site bias sits right on the edge of the unacceptable zone ($\\delta = U$). "
            "For Two-Way TOST at $\\alpha = 0.05$, this should be $\\le 5.0\\%$. For Three-Way Bayesian LMM with `ROPE threshold = 0.95` and a weakly informative prior, it is typically $\\le 5\\%$ (often lower under `All Pairwise` or when sample size is small).",
        ),
        (
            "Why does Two-Way TOST use a 90% CI at α = 0.05, while Three-Way Bayesian LMM shows a 95% HDI and P(ROPE) ≥ 95%?",
            "In frequentist TOST, testing two one-sided hypotheses each at $\\alpha = 0.05$ is algebraically equivalent to checking whether a two-sided $100(1 - 2\\alpha)\\% = 90\\%$ confidence interval sits completely inside $[L, U]$—while still capping the overall Type I error rate at $5\\%$. "
            "In Bayesian estimation, the decision rule is directly the posterior probability inside the ROPE ($P(L < \\delta < U \\mid \\text{data}) \\ge 95\\%$), and the 95% HDI summarizes the central 95% of the posterior distribution.",
        ),
        (
            "Can Tab 4 still evaluate my experiment if a few measurements failed or went missing in the lab?",
            "**Yes.** Both the Two-Way REML Linear Mixed Model and the Three-Way PyMC Bayesian LMM natively handle unbalanced and missing cells without dropping entire lots or runs. "
            "Tab 4 automatically excludes blank/`NaN` rows in `observed_value`, logs a transparent warning with the count excluded, and fits the exact mixed model on all valid measurements.",
        ),
        (
            "Why did the planner use a fast Monte Carlo approximation for 3-Way power, while Tab 4 uses full PyMC NUTS?",
            "During planning (Tab 2), moving a slider or running a DoE grid search evaluates tens of thousands of simulated trials—running full PyMC NUTS inside a grid search would take hours. "
            "The vectorized hierarchical Monte Carlo engine preserves the exact correlation structure, prior shrinkage, and Student-$t$ posterior tails in milliseconds for planning; once your actual data arrive in Tab 4, **PyMC NUTS + ArviZ** performs the exact, full-Bayesian posterior inference.",
        ),
        (
            "Does this tool only apply to pharma/biotech, or also to industrial manufacturing (automotive, tech, defense)?",
            "The math is completely domain-agnostic. You can rename sites, units, and prefixes (`Part`, `DUT`, `Unit`, `Operator`, `Test Station`) in the sidebar and Tab 3 to run automotive MSA / plant-to-plant gauge transfers, semiconductor tool-to-tool / ATE matching, or aerospace/defense test-stand qualifications.",
        ),
    ]

    for question, answer in faqs:
        with st.expander(f"❓ {question}", expanded=False):
            st.markdown(answer)
