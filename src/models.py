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
2. Unbalanced design access: NEVER read `design.n_items`, `design.n_runs`, or `design.n_reps`
   directly in per-site math or run-sheet loops. Always call `design.for_site(site_name)` so
   balanced and unbalanced modes share one code path.
3. Serialization compatibility: When adding new fields to any dataclass below, always give them
   safe defaults and handle missing keys in `TransferPlan.from_dict()` so previously exported
   `.json` transfer plans keep loading cleanly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Literal

TransferType = Literal["two_way", "three_way"]
DesignPairing = Literal["paired", "unpaired"]
RunStructure = Literal["crossed", "nested"]
ScaleType = Literal["absolute", "relative_log"]
ThreeWayComparisonMode = Literal["vs_reference", "all_pairwise"]
SourceKind = Literal["manual", "data", "pooled", "copied"]


@dataclass
class VarianceComponent:
    """An uncertainty component with SD estimate and degrees of freedom."""

    sd: float
    df: float = 30.0
    source: SourceKind = "manual"
    notes: str = ""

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
    copied_from_site: str | None = None
    copied_inflation: float = 1.0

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
class SiteDesignSpec:
    """Per-site experimental dimensions used in unbalanced method transfer designs."""

    n_items: int = 3
    n_runs: int = 2
    n_reps: int = 2

    def runs_count(self, run_structure: RunStructure) -> int:
        return self.n_runs if run_structure == "crossed" else self.n_items * self.n_runs

    @property
    def observations(self) -> int:
        return self.n_items * self.n_runs * self.n_reps

    def validate(self, label: str = "Site") -> None:
        if self.n_items < 1:
            raise ValueError(f"{label}: n_items must be >= 1.")
        if self.n_runs < 1:
            raise ValueError(f"{label}: n_runs must be >= 1.")
        if self.n_reps < 1:
            raise ValueError(f"{label}: n_reps must be >= 1.")


@dataclass
class DesignSpec:
    """Experimental design dimensions for a method transfer DoE (balanced or unbalanced)."""

    n_items: int = 3
    n_runs: int = 2
    n_reps: int = 2
    pairing: DesignPairing = "paired"
    run_structure: RunStructure = "crossed"
    item_prefix: str = "Lot"
    run_prefix: str = "Run"
    analyst_names: list[str] = field(default_factory=list)
    unbalanced: bool = False
    site_designs: dict[str, SiteDesignSpec] = field(default_factory=dict)

    def for_site(self, site_name: str) -> SiteDesignSpec:
        """Return effective (n_items, n_runs, n_reps) for a specific site.

        INVARIANT: All per-site calculations in `power_analysis.py` and `doe_generator.py`
        must call this accessor instead of reading top-level `n_items`/`n_runs`/`n_reps`
        directly, ensuring balanced and unbalanced designs follow one unified code path.
        """
        if self.unbalanced and site_name in self.site_designs:
            return self.site_designs[site_name]
        return SiteDesignSpec(n_items=self.n_items, n_runs=self.n_runs, n_reps=self.n_reps)

    @property
    def runs_per_site(self) -> int:
        if self.run_structure == "crossed":
            return self.n_runs
        return self.n_items * self.n_runs

    @property
    def observations_per_site(self) -> int:
        return self.n_items * self.n_runs * self.n_reps

    def observations_by_site(self, site_names: list[str]) -> dict[str, int]:
        return {s: self.for_site(s).observations for s in site_names}

    def total_observations(self, n_sites: int, site_names: list[str] | None = None) -> int:
        if self.unbalanced and site_names:
            return sum(self.for_site(s).observations for s in site_names)
        if self.unbalanced and self.site_designs:
            return sum(sd.observations for sd in self.site_designs.values())
        return self.observations_per_site * n_sites

    def total_unique_items(self, n_sites: int, site_names: list[str] | None = None) -> int:
        if self.unbalanced and site_names:
            counts = [self.for_site(s).n_items for s in site_names]
            return max(counts) if self.pairing == "paired" else sum(counts)
        if self.unbalanced and self.site_designs:
            counts = [sd.n_items for sd in self.site_designs.values()]
            return max(counts) if self.pairing == "paired" else sum(counts)
        return self.n_items if self.pairing == "paired" else self.n_items * n_sites

    def shared_items_count(self, site_names: list[str]) -> int:
        """Number of items measured at ALL listed sites (0 if unpaired)."""
        if self.pairing != "paired" or not site_names:
            return 0
        return min(self.for_site(s).n_items for s in site_names)

    def validate(self, site_names: list[str] | None = None) -> None:
        if self.n_items < 1:
            raise ValueError("n_items must be >= 1.")
        if self.n_runs < 1:
            raise ValueError("n_runs must be >= 1.")
        if self.n_reps < 1:
            raise ValueError("n_reps must be >= 1.")
        if self.unbalanced:
            names_to_check = site_names if site_names else list(self.site_designs.keys())
            for s in names_to_check:
                self.for_site(s).validate(label=s)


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
    rope_prob_threshold: float = 0.95  # P(delta in [L, U] | data) >= threshold
    prior_bias_sd: float | None = None  # Weakly informative N(0, tau^2); None -> auto 2 * max(|L|, |U|)

    # Optional precision / SD comparability criterion
    include_precision_check: bool = False
    max_sd_ratio: float = 1.5  # Upper bound on sigma_receiving / sigma_reference
    precision_alpha: float = 0.05  # One-sided alpha (or 1 - posterior prob threshold for 3-way)

    # Prior SD uncertainty propagation (assurance / predictive power)
    use_assurance_power: bool = True
    n_mc_sims: int = 2000
    random_seed: int = 42

    def effective_prior_bias_sd(self) -> float:
        if self.prior_bias_sd is not None and self.prior_bias_sd > 0:
            return float(self.prior_bias_sd)
        half_width = max(abs(self.lower_margin), abs(self.upper_margin))
        return float(max(2.0 * half_width, 1e-6))


@dataclass
class PowerResult:
    """Output summary of a power analysis for a specific DesignSpec."""

    design: DesignSpec
    transfer_type: TransferType
    conditional_power: float
    assurance_power: float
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
    schema_version: str = "1.0"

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
                source=v.get("source", "manual"),
                n_observations=v.get("n_observations"),
                ip_df_override=v.get("ip_df_override"),
                copied_from_site=v.get("copied_from_site"),
                copied_inflation=float(v.get("copied_inflation", 1.0)),
            )
            for k, v in data["sites"].items()
        }
        shared = SharedUncertainty(
            item_sd=VarianceComponent(**data["shared_uncertainty"]["item_sd"]),
            site_by_item_sd=VarianceComponent(**data["shared_uncertainty"]["site_by_item_sd"]),
        )
        def _parse_design(raw_d: dict[str, Any]) -> DesignSpec:
            d_copy = dict(raw_d)
            sd_raw = d_copy.get("site_designs") or {}
            d_copy["site_designs"] = {
                sk: SiteDesignSpec(**sv) for sk, sv in sd_raw.items()
            }
            return DesignSpec(**d_copy)

        criteria = EquivalenceCriteria(**data["criteria"])
        design = _parse_design(data["design"])
        pr_raw = data.get("power_result")
        power_result = None
        if pr_raw is not None:
            pr_copy = dict(pr_raw)
            pr_copy["design"] = _parse_design(pr_copy["design"])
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
            notes=data.get("notes", ""),
            schema_version=data.get("schema_version", "1.0"),
        )

    @classmethod
    def from_json(cls, raw: str) -> "TransferPlan":
        return cls.from_dict(json.loads(raw))
