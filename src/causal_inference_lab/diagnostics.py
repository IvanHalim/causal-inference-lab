import numpy as np
import pandas as pd
from .models import bounded_propensity, validate_clip


def effective_sample_size(weights):
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or not len(w) or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Weights must be a nonempty finite, nonnegative vector with positive sum.")
    return float(w.sum()**2/np.square(w).sum())


def overlap_summary(a, propensity, *, clip=0.02):
    validate_clip(clip)
    a = np.asarray(a)
    if a.ndim != 1 or set(np.unique(a)) != {0, 1}:
        raise ValueError("Treatment must contain both 0 and 1.")
    # Fitted logistic models can numerically reach exactly 0 or 1. Report before clipping.
    raw = np.asarray(propensity, dtype=float)
    if raw.shape != a.shape or not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("Propensity must be finite, in [0,1], and match treatment rows.")
    e = bounded_propensity(raw, clip)
    w = np.where(a == 1, 1/e, 1/(1-e))
    fraction = float(np.mean(raw != e))
    ess0, ess1 = effective_sample_size(w[a == 0]), effective_sample_size(w[a == 1])
    messages = []
    if fraction > 0:
        messages.append(f"{fraction:.1%} of propensities were clipped; clipping limits weights but can introduce bias.")
    if min(ess0/(a == 0).sum(), ess1/(a == 1).sum()) < 0.5:
        messages.append("Weighting loses more than half the effective sample size in at least one arm.")
    if raw.min() < 0.05 or raw.max() > 0.95:
        messages.append("Limited overlap: inspect distributions and target population before interpreting the ATE.")
    arms = {}
    for code, label in [(0, "control"), (1, "treated")]:
        scores, weights = raw[a == code], w[a == code]
        k = int(np.ceil(0.01*len(weights)))
        arms[label] = {"n": len(weights), "p05": float(np.quantile(scores, 0.05)),
                       "median": float(np.median(scores)), "p95": float(np.quantile(scores, 0.95)),
                       "top_1pct_weight_share": float(np.sort(weights)[-k:].sum()/weights.sum()),
                       "outside_other_arm_range": int(np.sum((scores < raw[a != code].min()) |
                                                              (scores > raw[a != code].max())))}
    # Endpoints belong to the outer bands. Show empty bands as well.
    bands = pd.cut(raw, [0, 0.05, 0.25, 0.75, 0.95, 1], include_lowest=True,
                   labels=["[0,.05]", "(.05,.25]", "(.25,.75]", "(.75,.95]", "(.95,1]"])
    counts = pd.crosstab(bands, a, dropna=False).rename(columns={0: "control", 1: "treated"})
    return {"propensity_min": float(raw.min()), "propensity_max": float(raw.max()),
            "clipped_fraction": fraction, "clip": float(clip), "max_weight": float(w.max()),
            "ess_control": ess0, "ess_treated": ess1, "arms": arms,
            "support_counts": counts.rename_axis("raw_propensity").reset_index().to_dict("records"),
            "warnings": messages}


def balance_table(study, propensity=None, *, clip=0.02):
    """SMD denominator is fixed to the *unweighted* pooled arm SD, before/after weighting."""
    validate_clip(clip)
    if not study.covariates:
        return pd.DataFrame(columns=["feature", "smd_before", "smd_after"])
    x = pd.get_dummies(study.x, dtype=float)
    a = study.a
    if propensity is None:
        weights = np.ones(study.n)
    else:
        overlap_summary(a, propensity, clip=clip)
        e = bounded_propensity(np.asarray(propensity), clip)
        weights = np.where(a == 1, 1/e, 1/(1-e))
    rows = []
    for name in x:
        v = x[name].to_numpy(dtype=float)
        v0, v1 = v[a == 0], v[a == 1]
        denominator = np.sqrt((v0.var(ddof=1)+v1.var(ddof=1))/2)
        before = v1.mean()-v0.mean()
        after = np.average(v1, weights=weights[a == 1])-np.average(v0, weights=weights[a == 0])
        def standardized(delta):
            return float(delta/denominator) if denominator else (0.0 if delta == 0 else float(np.copysign(np.inf, delta)))
        rows.append({"feature": name, "smd_before": standardized(before), "smd_after": standardized(after)})
    return pd.DataFrame(rows)


def support_profile(study, propensity):
    """Pretreatment means and category proportions in raw-score tails and the middle region."""
    raw = np.asarray(propensity, dtype=float)
    if raw.shape != (study.n,) or not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("Supply one finite propensity in [0,1] per study row.")
    features = pd.get_dummies(study.x, dtype=float)
    rows = []
    for region, keep in [("below .10", raw < .1), (".10 to .90", (raw >= .1) & (raw <= .9)),
                         ("above .90", raw > .9)]:
        if keep.any():
            a = study.a[keep]
            for name, mean in features.loc[keep].mean().items():
                rows.append(dict(region=region, control=int(sum(a == 0)), treated=int(sum(a == 1)),
                                 feature=name, mean_or_proportion=float(mean)))
    return pd.DataFrame(rows)


def bias_sensitivity(result, imbalances=(-0.2, 0, 0.2), outcome_effects=(0, 5, 10)):
    """Hypothetical additive bias: gamma * residual imbalance. NOT an identified correction."""
    imbalances, outcome_effects = tuple(imbalances), tuple(outcome_effects)
    if not np.isfinite(imbalances+outcome_effects).all():
        raise ValueError("Sensitivity inputs must be finite.")
    rows = []
    for d in imbalances:
        for gamma in outcome_effects:
            b = float(d*gamma)
            rows.append({"unmeasured_imbalance": d, "outcome_effect": gamma, "assumed_bias": b,
                         "adjusted_estimate": result.estimate-b, "adjusted_ci_low": result.ci_low-b,
                         "adjusted_ci_high": result.ci_high-b})
    return pd.DataFrame(rows)
