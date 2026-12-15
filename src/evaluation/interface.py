"""Typed contracts for Step 2 (Evaluation) consuming a saved TransferPlan + observed run-sheet.

ARCHITECTURAL ROLE (Evaluation Boundary Contract — no Streamlit/PyMC/SciPy imports):
- Defines the uniform output dataclasses (`ComparisonOutcome`, `EvaluationResult`) and abstract
  base class (`MethodTransferEvaluator`) implemented by both `TwoWayTOSTEvaluator` and
  `ThreeWayBayesianLMMEvaluator`.
- EXTENSION RULE: Any new evaluation backend (e.g., Bambi, Stan, R/lme4 bridge, or TOST variant)
  must subclass `MethodTransferEvaluator` and populate `EvaluationResult` so Tab 4 UI, Plotly
  charts (`src/plotting.py`), and Markdown exports (`src/evaluation/reporting.py`) work automatically.
- Keep `to_summary_dict()` stripping bulky raw arrays (`posterior_draws`, `posterior_chains`,
  `residuals`, `fitted_values`, `ppc.y_obs`, `ppc.y_rep_sample_draws`) so JSON exports stay lightweight.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from typing import Any

import pandas as pd

from src.models import TransferPlan


@dataclass
class ComparisonOutcome:
    """Statistical outcome for a single pairwise site comparison (e.g. Site B vs Site A)."""

    comparison: str
    estimate: float  # Mean difference on analysis scale (native or log)
    se_or_sd: float  # Frequentist SE (TOST) or Posterior SD (Bayesian LMM)
    df: float | None  # Satterthwaite df (TOST) or None (Bayesian)
    lower_bound: float  # 100(1-2*alpha)% CI lower (TOST) or 95% HDI lower (Bayesian)
    upper_bound: float  # 100(1-2*alpha)% CI upper (TOST) or 95% HDI upper (Bayesian)
    equivalence_lower: float
    equivalence_upper: float
    passed_mean: bool
    p_value_or_rope_prob: float  # max TOST p-value OR posterior P(delta in ROPE | data)
    metric_label: str  # "TOST max p-value" or "P(delta in ROPE | data)"
    threshold: float  # alpha (for TOST) or rope_prob_threshold (for Bayesian)

    # Extra frequentist / Bayesian details
    t_lower: float | None = None
    t_upper: float | None = None
    p_lower: float | None = None
    p_upper: float | None = None
    r_hat: float | None = None
    ess: float | None = None

    # Optional precision comparability check
    sd_ratio_estimate: float | None = None
    sd_ratio_upper_bound: float | None = None  # One-sided UCB (TOST) or 95% upper CrI (Bayesian)
    precision_metric: float | None = None  # F-test p-value (TOST) or P(ratio < R_max | data) (Bayesian)
    max_sd_ratio: float | None = None
    passed_precision: bool | None = None


@dataclass
class EvaluationResult:
    """Full evaluation output for a completed method transfer experiment."""

    plan_id: str
    method: str  # "Two-Way Hierarchical TOST" or "Three-Way Bayesian LMM"
    scale: str  # "absolute" or "relative_log"
    overall_pass: bool
    passed_mean_all: bool
    passed_precision_all: bool | None
    comparisons: list[ComparisonOutcome]
    site_summaries: list[dict[str, Any]] = field(default_factory=list)
    variance_components: dict[str, float] = field(default_factory=dict)
    variance_component_intervals: dict[str, tuple[float, float]] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    residuals: list[float] = field(default_factory=list)
    fitted_values: list[float] = field(default_factory=list)
    posterior_draws: dict[str, list[float]] = field(default_factory=dict)
    posterior_chains: dict[str, list[list[float]]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    evaluated_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_summary_dict(self) -> dict[str, Any]:
        """Serializable summary dict (excluding bulky raw posterior draw arrays)."""
        d = asdict(self)
        d.pop("posterior_draws", None)
        d.pop("posterior_chains", None)
        d.pop("residuals", None)
        d.pop("fitted_values", None)
        if isinstance(d.get("diagnostics"), dict) and isinstance(d["diagnostics"].get("ppc"), dict):
            ppc_clean = dict(d["diagnostics"]["ppc"])
            ppc_clean.pop("y_obs", None)
            ppc_clean.pop("y_rep_sample_draws", None)
            d["diagnostics"]["ppc"] = ppc_clean
        return d

    def to_summary_json(self) -> str:
        return json.dumps(self.to_summary_dict(), indent=2)


class MethodTransferEvaluator(ABC):
    """Abstract base evaluator implemented by 2-way TOST and 3-way Bayesian LMM."""

    @abstractmethod
    def validate_data(self, plan: TransferPlan, data: pd.DataFrame) -> list[str]:
        """Return list of validation errors (empty if valid)."""

    @abstractmethod
    def evaluate(self, plan: TransferPlan, data: pd.DataFrame) -> EvaluationResult:
        """Execute the pre-specified method transfer evaluation."""
