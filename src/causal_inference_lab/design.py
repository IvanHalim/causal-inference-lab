"""Fixed-horizon planning and assignment monitoring; no sequential stopping claims."""
import math
import numpy as np
from scipy import stats
from .results import validate_alpha


def _plan(alpha, power):
    validate_alpha(alpha)
    if not np.isfinite(power) or not 0.5 < power < 1:
        raise ValueError("power must be between 0.5 and 1.")
    return stats.norm.ppf(1-alpha/2), stats.norm.ppf(power)


def continuous_sample_size(std, minimum_effect, *, alpha=0.05, power=0.8):
    """Equal allocation, two-sided normal approximation, iid units, common SD."""
    za, zb = _plan(alpha, power)
    if not np.isfinite([std, minimum_effect]).all() or std <= 0 or minimum_effect <= 0:
        raise ValueError("Standard deviation and minimum effect must be positive and finite.")
    per_arm = math.ceil(2*(za+zb)**2*std**2/minimum_effect**2)
    return {"per_arm": per_arm, "total": 2*per_arm, "alpha": alpha, "power": power,
            "minimum_effect": minimum_effect, "assumptions": "Equal allocation; iid units; fixed horizon; normal approximation."}


def binary_sample_size(baseline_rate, absolute_lift, *, alpha=0.05, power=0.8):
    za, zb = _plan(alpha, power)
    p0, p1 = baseline_rate, baseline_rate+absolute_lift
    if not np.isfinite([p0, p1]).all() or not 0 < p0 < 1 or not 0 < p1 < 1 or absolute_lift == 0:
        raise ValueError("Both rates must be in (0,1), with a nonzero absolute lift.")
    mean = (p0+p1)/2
    per_arm = math.ceil((za*np.sqrt(2*mean*(1-mean))+zb*np.sqrt(p0*(1-p0)+p1*(1-p1)))**2/absolute_lift**2)
    return {"per_arm": per_arm, "total": 2*per_arm, "alpha": alpha, "power": power,
            "baseline_rate": p0, "treatment_rate": p1,
            "assumptions": "Equal allocation; iid units; fixed horizon; two-proportion normal approximation."}


def sample_ratio_mismatch(a, *, expected_treated=0.5, alpha=0.001):
    validate_alpha(alpha)
    a = np.asarray(a)
    if a.ndim != 1 or len(a) < 10 or not np.isin(a, [0, 1]).all():
        raise ValueError("Use at least ten binary assignments.")
    if not np.isfinite(expected_treated) or not 0 < expected_treated < 1:
        raise ValueError("Expected treatment probability must be in (0,1).")
    expected = len(a)*np.array([1-expected_treated, expected_treated])
    if expected.min() < 5:
        raise ValueError("Chi-square approximation requires at least 5 expected observations in each arm.")
    counts = np.array([(a == 0).sum(), (a == 1).sum()])
    result = stats.chisquare(counts, expected)
    return {"control": int(counts[0]), "treated": int(counts[1]),
            "expected_treated": expected_treated, "p_value": float(result.pvalue),
            "flagged": bool(result.pvalue < alpha), "alpha": alpha,
            "interpretation": "Assignment-ratio diagnostic; requires the actual design probability. Does not test treatment effectiveness."}
