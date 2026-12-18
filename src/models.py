"""Core domain models and serialization schemas for Method Transfer Planning & Evaluation.

ARCHITECTURAL ROLE (Leaf Layer — stdlib only):
- Single Source of Truth (SSOT) for all data structures passed between Step 1 (Planning & DoE)
  and Step 2 (Evaluation: 2-way TOST & 3-way PyMC Bayesian LMM).
- MUST NOT import numpy, pandas, scipy, pymc, plotly, or streamlit so any layer can import
  these contracts cheaply without triggering heavy dependencies.

KEY INVARIANTS FOR HUMANS & AI AGENTS:
1. Scale convention: When `EquivalenceCriteria.scale == "relative_log"`, all SDs (`run_sd`,
   `rep_sd`, `item_sd`, `site_by_item_sd`), margins (`lower_margin`, `upper_margin`), and
   biases (`expected_bias_b`, `expected_bias_c`) are stored on the natural-log scale.
   `SiteUncertainty.mean` is ALWAYS stored in native units for display and demo simulation.
2. Balanced paired design invariant: All planned method transfer designs are paired (shared items
   across all participating sites) and balanced (identical `n_items`, `n_runs`, and `n_reps`
   per site).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Iterable, Literal

TransferType = Literal["two_way", "three_way"]
RunStructure = Literal["crossed", "nested"]
ScaleType = Literal["absolute", "relative_log"]
ThreeWayComparisonMode = Literal["vs_reference", "all_pairwise"]
BayesianEquivalenceRule = Literal["two_one_sided", "joint_rope"]
SourceKind = Literal["manual", "data", "copied"]


@dataclass
class VarianceComponent:
    """An uncertainty component with SD estimate and degrees of freedom."""

    sd: float
    df: float = 30.0
    source: SourceKind = "manual"
    notes: str = ""
    df_is_synthetic: bool = False

    def validate(self, name: str) -> None:
        if self.sd < 0:
            raise ValueError(f"{name} SD must be non-negative (got {self.sd}).")
        if self.df <= 0:
            raise ValueError(f"{name} df must be positive (got {self.df}).")


@dataclass
class SiteUncertainty:
    """Uncertainty parameters for a single site (on the analysis scale).

    Note:
        - On `absolute` scale: mean and SDs are in native measurement units.
        - On `relative_log` scale: `mean` is the native reference mean (for display/CV
          conversion) while `run_sd` and `rep_sd` are stored on the natural-log scale
          (where sd_ln ≈ CV for small CVs, exact: sqrt(ln(1 + CV^2))).
    """

    site_name: str
    mean: float
    run_sd: VarianceComponent
    rep_sd: VarianceComponent
    source: SourceKind = "manual"
    n_observations: int | None = None
    ip_df_override: float | None = None
    use_informative_run_prior: bool = False
    prior_run_sd: float | None = None
    prior_run_df: float | None = None
    run_rep_confounded: bool = False

    def effective_run_prior(self) -> tuple[float, float] | None:
        """Return explicit historical (sd, df) prior when opted in, else None (weakly informative)."""
        if not self.use_informative_run_prior:
            return None
        if self.run_sd.df_is_synthetic or self.run_rep_confounded:
            return None
        sd = (
            float(self.prior_run_sd)
            if (self.prior_run_sd is not None and self.prior_run_sd > 0)
            else float(self.run_sd.sd)
        )
        if sd <= 0:
            return None
        df = (
            float(self.prior_run_df)
            if (self.prior_run_df is not None and self.prior_run_df > 0)
            else float(self.run_sd.df)
        )
        return (sd, float(max(df, 2.0)))

    @property
    def intermediate_precision_sd(self) -> float:
        """Combined within-site intermediate precision SD: sqrt(sd_run^2 + sd_rep^2)."""
        return float((self.run_sd.sd ** 2 + self.rep_sd.sd ** 2) ** 0.5)

    @property
    def intermediate_precision_df(self) -> float:
        """Welch-Satterthwaite effective degrees of freedom for intermediate precision.

        Uses `ip_df_override` when available (e.g., exact independent-MS ANOVA/REML df
        or combined-IP manual entry) so negatively-correlated ANOVA components or split
        manual IP inputs never distort the effective degrees of freedom.
        """
        if self.ip_df_override is not None and self.ip_df_override > 0:
            return float(self.ip_df_override)
        v_run = self.run_sd.sd ** 2
        v_rep = self.rep_sd.sd ** 2
        total_v = v_run + v_rep
        if total_v <= 0:
            return max(self.run_sd.df, self.rep_sd.df)
        denom = 0.0
        if v_run > 0:
            denom += (v_run ** 2) / self.run_sd.df
        if v_rep > 0:
            denom += (v_rep ** 2) / self.rep_sd.df
        return float((total_v ** 2) / denom) if denom > 0 else max(self.run_sd.df, self.rep_sd.df)


@dataclass
class SharedUncertainty:
    """Across-item and site-by-item uncertainty components (on the analysis scale)."""

    item_sd: VarianceComponent
    site_by_item_sd: VarianceComponent = field(
        default_factory=lambda: VarianceComponent(sd=0.0, df=100.0, source="manual")
    )


@dataclass
class DesignSpec:
    """Experimental design dimensions for a balanced paired method transfer DoE."""

    n_items: int = 3
    n_runs: int = 2
    n_reps: int = 2
    run_structure: RunStructure = "crossed"
    item_prefix: str = "Lot"
    run_prefix: str = "Run"
    analyst_names: list[str] = field(default_factory=list)

    @property
    def runs_per_site(self) -> int:
        if self.run_structure == "crossed":
            return self.n_runs
        return self.n_items * self.n_runs

    @property
    def observations_per_site(self) -> int:
        return self.n_items * self.n_runs * self.n_reps

    def total_observations(self, n_sites: int) -> int:
        return self.observations_per_site * n_sites

    def total_unique_items(self) -> int:
        return self.n_items

    def validate(self) -> None:
        if self.n_items < 1:
            raise ValueError("n_items must be >= 1.")
        if self.n_runs < 1:
            raise ValueError("n_runs must be >= 1.")
        if self.n_reps < 1:
            raise ValueError("n_reps must be >= 1.")


@dataclass
class EquivalenceCriteria:
    """Statistical acceptance criteria & hyperparameters for power and evaluation."""

    transfer_type: TransferType = "two_way"
    scale: ScaleType = "absolute"

    # Equivalence margins:
    # - For absolute scale: lower_bound (negative, e.g. -2.0), upper_bound (positive, e.g. +2.0)
    # - For relative_log scale: stored on natural-log scale, e.g. ln(0.95) and ln(1.0526)
    lower_margin: float = -2.0
    upper_margin: float = 2.0

    # Expected true bias (for power calculation) on the analysis scale:
    # 2-way uses expected_bias_b; 3-way uses both expected_bias_b and expected_bias_c.
    expected_bias_b: float = 0.0
    expected_bias_c: float = 0.0

    # Power & error rates
    target_power: float = 0.80
    alpha: float = 0.05  # One-sided alpha for TOST (0.05 -> 90% CI)

    # 3-way Bayesian LMM settings
    three_way_mode: ThreeWayComparisonMode = "vs_reference"
    bayesian_equivalence_rule: BayesianEquivalenceRule = "two_one_sided"
    rope_prob_threshold: float = 0.95  # P(delta in [L, U]) or min(P(delta>L), P(delta<U)) >= threshold
    prior_bias_sd: float | None = None  # Weakly informative N(0, tau^2); None -> auto 2 * max(|L|, |U|)

    # Optional precision / SD comparability criterion
    include_precision_check: bool = False
    max_sd_ratio: float = 1.5  # Upper bound on sigma_receiving / sigma_reference
    precision_alpha: float = 0.05  # One-sided alpha (or 1 - posterior prob threshold for 3-way)

    n_mc_sims: int = 2000
    random_seed: int = 42

    def effective_prior_bias_sd(self) -> float:
        if self.prior_bias_sd is not None and self.prior_bias_sd > 0:
            return float(self.prior_bias_sd)
        half_width = max(abs(self.lower_margin), abs(self.upper_margin))
        return float(max(2.0 * half_width, 1e-6))


def compute_within_prior_scale(
    sites: Iterable[SiteUncertainty],
    shared: SharedUncertainty,
    margin_half_width: float,
) -> float:
    """Physical, margin-independent weakly informative SD prior scale.

    Anchors to 2.5 * max(site IP SDs, site_by_item_sd) so widening the equivalence
    margin Delta never artificially inflates assumed measurement noise (which broke
    monotonicity at R = 2 / df_run = 1). Falls back to margin_half_width only when
    all planned within-site SDs are 0.
    """
    max_phys_sd = max(
        [s.intermediate_precision_sd for s in sites] + [shared.site_by_item_sd.sd],
        default=0.0,
    )
    if max_phys_sd > 0.0:
        return float(max(2.5 * max_phys_sd, 1e-6))
    return float(max(margin_half_width, 1e-6))


@dataclass
class PowerResult:
    """Output summary of a power analysis for a specific DesignSpec."""

    design: DesignSpec
    transfer_type: TransferType
    conditional_power: float
    precision_power: float | None
    joint_power: float
    se_by_comparison: dict[str, float]
    df_by_comparison: dict[str, float]
    power_by_comparison: dict[str, float]
    boundary_false_equiv_rate: float | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class TransferPlan:
    """Complete serializable method transfer plan (bridge from Step 1 to Step 2)."""

    plan_id: str
    title: str
    method_name: str
    analyte_unit: str
    created_at_utc: str
    transfer_type: TransferType
    sites: dict[str, SiteUncertainty]
    shared_uncertainty: SharedUncertainty
    criteria: EquivalenceCriteria
    design: DesignSpec
    power_result: PowerResult | None = None
    notes: str = ""

    @classmethod
    def create(
        cls,
        title: str,
        method_name: str,
        analyte_unit: str,
        transfer_type: TransferType,
        sites: dict[str, SiteUncertainty],
        shared_uncertainty: SharedUncertainty,
        criteria: EquivalenceCriteria,
        design: DesignSpec,
        power_result: PowerResult | None = None,
        notes: str = "",
    ) -> "TransferPlan":
        ts = datetime.now(timezone.utc)
        plan_id = f"MT-{ts.strftime('%Y%m%d-%H%M%S')}"
        return cls(
            plan_id=plan_id,
            title=title,
            method_name=method_name,
            analyte_unit=analyte_unit,
            created_at_utc=ts.isoformat(),
            transfer_type=transfer_type,
            sites=sites,
            shared_uncertainty=shared_uncertainty,
            criteria=criteria,
            design=design,
            power_result=power_result,
            notes=notes,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransferPlan":
        sites = {
            k: SiteUncertainty(
                site_name=v["site_name"],
                mean=float(v["mean"]),
                run_sd=VarianceComponent(**v["run_sd"]),
                rep_sd=VarianceComponent(**v["rep_sd"]),
                source=v["source"],
                n_observations=v["n_observations"],
                ip_df_override=v["ip_df_override"],
                use_informative_run_prior=bool(v["use_informative_run_prior"]),
                prior_run_sd=v["prior_run_sd"],
                prior_run_df=v["prior_run_df"],
                run_rep_confounded=bool(v["run_rep_confounded"]),
            )
            for k, v in data["sites"].items()
        }
        shared = SharedUncertainty(
            item_sd=VarianceComponent(**data["shared_uncertainty"]["item_sd"]),
            site_by_item_sd=VarianceComponent(**data["shared_uncertainty"]["site_by_item_sd"]),
        )
        criteria = EquivalenceCriteria(**data["criteria"])
        design = DesignSpec(**data["design"])
        pr_raw = data.get("power_result")
        power_result = None
        if pr_raw is not None:
            pr_copy = dict(pr_raw)
            pr_copy["design"] = DesignSpec(**pr_copy["design"])
            power_result = PowerResult(**pr_copy)
        return cls(
            plan_id=data["plan_id"],
            title=data["title"],
            method_name=data["method_name"],
            analyte_unit=data["analyte_unit"],
            created_at_utc=data["created_at_utc"],
            transfer_type=data["transfer_type"],
            sites=sites,
            shared_uncertainty=shared,
            criteria=criteria,
            design=design,
            power_result=power_result,
            notes=data["notes"],
        )

    @classmethod
    def from_json(cls, raw: str) -> "TransferPlan":
        return cls.from_dict(json.loads(raw))
