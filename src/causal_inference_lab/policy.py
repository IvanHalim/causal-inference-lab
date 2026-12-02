"""Learn a fixed score threshold on training data, then evaluate on independent units."""
from dataclasses import dataclass
import numpy as np
from .models import fit_tlearner, propensity_model, probabilities, validate_clip
from .estimators import aipw_scores, ASSUMPTIONS
from .diagnostics import overlap_summary
from .results import score_result


@dataclass
class Policy:
    model: object
    propensity_model: object
    threshold: float
    max_fraction: float
    additional_cost: float
    training_ids: frozenset
    unit_id: str
    outcome: str
    treatment: str
    seed: int

    def scores(self, x):
        return self.model.predict(x)-self.additional_cost

    def decisions(self, x):
        return (self.scores(x) > self.threshold).astype(int)


def fit_policy(train, *, max_fraction=0.3, additional_cost=0.0, learner="forest", seed=42):
    """max_fraction is a training-population capacity target, not a hard test-batch budget.

    When outcome is already net profit, additional_cost should normally be zero.
    """
    if not np.isfinite([max_fraction, additional_cost]).all() or not 0 <= max_fraction <= 1 or additional_cost < 0:
        raise ValueError("Capacity must be in [0,1]; additional cost must be nonnegative.")
    if not train.unit_id:
        raise ValueError("Provide a unit ID so training/evaluation overlap can be detected.")
    model = fit_tlearner(train, learner, seed)
    scores = model.predict(train.x)-additional_cost
    if max_fraction == 0:
        threshold = float("inf")
    elif max_fraction == 1:
        threshold = 0.0
    else:
        threshold = float(max(0, np.quantile(scores, 1-max_fraction, method="higher")))
    pm = propensity_model(train.x).fit(train.x, train.a)
    return Policy(model, pm, threshold, max_fraction, additional_cost,
                  frozenset(train.data[train.unit_id]), train.unit_id, train.outcome, train.treatment, seed)


def evaluate_policy(policy, test, *, known_propensity=None, clip=0.02, alpha=0.05, strategy="learned"):
    """Doubly robust incremental value relative to treating nobody; policy is frozen."""
    validate_clip(clip)
    if test.unit_id != policy.unit_id or test.outcome != policy.outcome or test.treatment != policy.treatment:
        raise ValueError("Evaluation must use the same ID, treatment, and outcome roles as training.")
    if test.covariates != policy.model.covariates:
        raise ValueError("Evaluation covariates must match training covariates in order.")
    if policy.training_ids.intersection(test.data[test.unit_id]):
        raise ValueError("Training and evaluation unit IDs overlap. Use a held-out dataset.")
    if strategy not in {"learned", "all", "none"}:
        raise ValueError("strategy must be learned, all, or none.")
    decision = policy.decisions(test.x) if strategy == "learned" else np.full(test.n, strategy == "all", dtype=int)
    raw = (policy.propensity_model.predict_proba(test.x)[:, 1] if known_propensity is None
           else probabilities(known_propensity, test.n))
    m0, m1 = policy.model.zero.predict(test.x), policy.model.one.predict(test.x)
    effect_scores = aipw_scores(test.y, test.a, raw, m0, m1, clip=clip)
    scores = decision*(effect_scores-policy.additional_cost)
    overlap = overlap_summary(test.a, raw, clip=clip)
    result = score_result(f"Held-out policy: {strategy}", scores, alpha=alpha,
                          estimand="Incremental outcome per eligible unit vs treat nobody",
                          warnings=[ASSUMPTIONS, *overlap["warnings"],
                                    "Interval is conditional on the trained policy; evaluation outcomes must not guide policy selection.",
                                    "Capacity is calibrated on training data. New-population selection rates may differ."],
                          details={"selected": int(decision.sum()), "selection_rate": float(decision.mean()),
                                   "training_capacity_target": policy.max_fraction,
                                   "additional_cost": policy.additional_cost,
                                   "interval": "Held-out doubly robust score normal", "overlap": overlap})
    return result
