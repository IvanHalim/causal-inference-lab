"""Repeated seeded simulation experiments; includes intentional identification failures."""
import numpy as np
import pandas as pd
from .simulation import simulate_discount, FEATURES
from .study import Study
from .estimators import aipw, difference_in_means


SCENARIOS = {
    "Randomized": dict(randomized=True),
    "Observed confounding": dict(randomized=False),
    "Hidden confounding": dict(randomized=False, hidden_confounding=2.0),
    "Limited overlap": dict(randomized=False, overlap_strength=3.0),
}


def benchmark(repetitions=30, n=1200, seed=200):
    if not isinstance(repetitions, int) or repetitions < 2:
        raise ValueError("Use at least two simulation repetitions.")
    rows = []
    for label, settings in SCENARIOS.items():
        for repeat in range(repetitions):
            sim = simulate_discount(n, seed=seed+repeat, **settings)
            study = Study(sim.observed, "offered", "profit", FEATURES, "customer_id")
            truth = float(sim.truth.tau_profit.mean())
            methods = [difference_in_means(study),
                       aipw(study, seed=seed+repeat, folds=3,
                            known_propensity=0.5 if settings["randomized"] else None)]
            for result in methods:
                rows.append({"scenario": label, "repeat": repeat, "seed": seed+repeat,
                             "n": n, "method": result.method, "truth": truth,
                             "estimate": result.estimate, "standard_error": result.standard_error,
                             "ci_low": result.ci_low, "ci_high": result.ci_high,
                             "error": result.estimate-truth,
                             "covered": result.ci_low <= truth <= result.ci_high})
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["scenario", "method"], sort=False).agg(
        bias=("error", "mean"), rmse=("error", lambda v: np.sqrt(np.mean(v**2))),
        coverage=("covered", "mean"), repetitions=("repeat", "count"),
        mean_reported_se=("standard_error", "mean"),
    ).reset_index()
    summary["coverage_mcse"] = np.sqrt(summary.coverage*(1-summary.coverage)/summary.repetitions)
    return raw, summary
