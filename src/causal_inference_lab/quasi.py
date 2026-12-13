"""Restricted teaching designs: one adoption date DiD and sharp, fixed-bandwidth RDD."""
import numpy as np
import pandas as pd
from .study import Study
from .estimators import difference_in_means
from .results import normal_result


def _panel(data, unit, time, group, outcome):
    columns = [unit, time, group, outcome]
    if len(set(columns)) != 4 or not set(columns).issubset(data.columns):
        raise ValueError("Specify four distinct, existing panel columns.")
    d = data[columns].copy()
    if d.isna().any().any() or d.duplicated([unit, time]).any():
        raise ValueError("Panel must have no missing cells and one row per unit/time.")
    if not pd.api.types.is_numeric_dtype(d[outcome]) or not np.isfinite(d[outcome]).all():
        raise ValueError("Outcome must be finite numeric values.")
    if set(d[group].unique()) != {0, 1} or d.groupby(unit)[group].nunique().max() != 1:
        raise ValueError("Group must be fixed within each unit and contain 0 and 1.")
    if (d.groupby(unit)[time].nunique() != d[time].nunique()).any():
        raise ValueError("Use a balanced panel with every time observed for every unit.")
    return d


def difference_in_differences(data, *, unit="unit", time="time", group="group",
                             outcome="outcome", intervention_time=3, alpha=0.05):
    d = _panel(data, unit, time, group, outcome)
    post = d[time] >= intervention_time
    if post.nunique() != 2:
        raise ValueError("At least one pre and one post period are required.")
    # Collapse to a change per independent unit; repeated rows are never treated as iid.
    means = d.groupby([d[unit], post.rename("_post_period")])[outcome].mean().unstack()
    changes = pd.DataFrame({"unit_id": means.index, "change": (means[True]-means[False]).to_numpy(),
                            "group": d.groupby(unit)[group].first().reindex(means.index).to_numpy()})
    result = difference_in_means(Study(changes, "group", "change", [], "unit_id"), alpha=alpha)
    result.method = "Difference in differences"
    result.estimand = "ATT averaged over post periods"
    result.warnings = ["Requires parallel untreated trends, no anticipation, no spillovers, and a common adoption date.",
                       "Inference uses independent units. If treatment is assigned by region/store, use that cluster as the unit."]
    result.details.update({"pre_periods": int(d.loc[~post, time].nunique()),
                           "post_periods": int(d.loc[post, time].nunique()),
                           "interval": "Welch t on unit-level pre/post changes"})
    return result


def pretrend_placebo(data, *, unit="unit", time="time", group="group", outcome="outcome", intervention_time=3, alpha=0.05):
    d = _panel(data, unit, time, group, outcome)
    times = sorted(t for t in d[time].unique() if t < intervention_time)
    if len(times) < 2:
        raise ValueError("At least two pre periods are required for a placebo comparison.")
    result = difference_in_differences(d[d[time].isin(times[-2:])], unit=unit, time=time,
                                      group=group, outcome=outcome, intervention_time=times[-1], alpha=alpha)
    result.method = "Pretrend placebo (last two pre periods)"
    result.estimand = "Pretreatment differential change"
    result.warnings = ["Descriptive contrast of unit-level changes between the last two pre-periods.",
                       "A nonsignificant placebo can reflect low power. A post-adoption trend break can occur even with identical pretrends."]
    return result


def did_trend_sensitivity(data, slopes, *, unit="unit", time="time", group="group",
                          outcome="outcome", intervention_time=3, alpha=0.05):
    """ATT scenarios if untreated treated-minus-control means drift by delta per time unit."""
    d = _panel(data, unit, time, group, outcome)
    times = d[time].unique()
    if not pd.api.types.is_numeric_dtype(times) or not np.isfinite(times).all():
        raise ValueError("Trend sensitivity needs finite numeric times with meaningful spacing.")
    estimate = difference_in_differences(d, unit=unit, time=time, group=group, outcome=outcome,
                                         intervention_time=intervention_time, alpha=alpha)
    distance = times[times >= intervention_time].mean() - times[times < intervention_time].mean()
    slopes = np.asarray(slopes, dtype=float)
    if slopes.ndim != 1 or not len(slopes) or not np.isfinite(slopes).all():
        raise ValueError("Supply a finite vector of assumed differential untreated slopes.")
    bias = slopes*distance
    return pd.DataFrame({"untreated_slope_gap": slopes, "time_gap": distance, "assumed_bias": bias,
                         "att": estimate.estimate-bias, "ci_low": estimate.ci_low-bias,
                         "ci_high": estimate.ci_high-bias})


def regression_discontinuity(data, *, running="score", outcome="outcome", cutoff=0.0,
                            bandwidth=0.3, treatment=None, alpha=0.05):
    if not np.isfinite([cutoff, bandwidth]).all() or bandwidth <= 0:
        raise ValueError("Use a finite cutoff and positive finite bandwidth.")
    if running == outcome or not {running, outcome}.issubset(data.columns):
        raise ValueError("Running variable and outcome must be distinct existing columns.")
    try:
        x, y = data[running].to_numpy(float)-cutoff, data[outcome].to_numpy(float)
    except (ValueError, TypeError) as exc:
        raise ValueError("RDD requires numeric running variable and outcome.") from exc
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("RDD inputs must be finite with no missing values.")
    if treatment in (running, outcome):
        raise ValueError("Use distinct treatment, running variable and outcome columns.")
    if treatment is not None:
        if treatment not in data or not np.array_equal(data[treatment].to_numpy(), (x >= 0).astype(int)):
            raise ValueError("Sharp RDD requires treatment exactly at or above the cutoff.")
    keep = np.abs(x) < bandwidth
    x, y = x[keep], y[keep]
    a = (x >= 0).astype(int)
    if min((a == 0).sum(), (a == 1).sum()) < 10:
        raise ValueError("At least ten observations on each side within the bandwidth are required.")
    design = np.column_stack([np.ones(len(x)), a, x, a*x])
    w = 1-np.abs(x)/bandwidth
    z = design*np.sqrt(w)[:, None]
    if np.linalg.matrix_rank(z) < 4:
        raise ValueError("Running variable lacks enough distinct values for local linear fits.")
    bread = np.linalg.inv(z.T@z)
    beta = bread@(design.T@(w*y))
    residual = (y-design@beta)*np.sqrt(w)
    leverage = np.sum((z@bread)*z, axis=1)
    if np.any(leverage >= 1-1e-10):
        raise ValueError("Local fit is saturated; increase bandwidth or sample size.")
    adjusted = residual/(1-leverage)
    covariance = bread@((z.T*adjusted**2)@z)@bread
    return normal_result("Sharp local linear RDD", beta[1], np.sqrt(covariance[1, 1]), len(x),
                         alpha=alpha, estimand="Local treatment effect at cutoff",
                         warnings=["Requires continuity of both potential-outcome means, no precise manipulation, and no other discontinuous intervention.",
                                   "HC3 interval at a fixed bandwidth; no bias correction or automatic bandwidth selection. Compare bandwidths."],
                         details={"interval": "Local WLS HC3 normal (not bias corrected)",
                                  "bandwidth": bandwidth, "cutoff": cutoff,
                                  "n_left": int((a == 0).sum()), "n_right": int((a == 1).sum())})
