from dataclasses import dataclass, field, asdict
import numpy as np
from scipy import stats


def validate_alpha(alpha):
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1.")


@dataclass
class Estimate:
    method: str
    estimate: float
    standard_error: float
    ci_low: float
    ci_high: float
    p_value: float | None
    n: int
    estimand: str = "ATE"
    confidence_level: float = 0.95
    warnings: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def normal_result(method, estimate, se, n, *, alpha=0.05, estimand="ATE", warnings=None, details=None):
    validate_alpha(alpha)
    estimate, se = float(estimate), float(se)
    if not np.isfinite([estimate, se]).all() or se < 0:
        raise ValueError("Estimate and nonnegative standard error must be finite.")
    z = stats.norm.ppf(1 - alpha / 2)
    p = float(2 * stats.norm.sf(abs(estimate / se))) if se else float(estimate == 0)
    return Estimate(method, estimate, se, estimate-z*se, estimate+z*se, p, int(n),
                    estimand, 1-alpha, warnings or [], details or {})


def score_result(method, scores, **kwargs):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or len(scores) < 2 or not np.isfinite(scores).all():
        raise ValueError("At least two finite, one-dimensional scores are required.")
    return normal_result(method, scores.mean(), scores.std(ddof=1)/np.sqrt(len(scores)), len(scores), **kwargs)
