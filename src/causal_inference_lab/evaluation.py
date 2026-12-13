"""Campaign-scale operating characteristics with a fixed population profit reference."""
import numpy as np
import pandas as pd
from .simulation import simulate_discount, population_discount_effect, FEATURES
from .study import Study
from .estimators import aipw, difference_in_means
from .calibration import summarize_repetitions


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
    # Assignment varies across these scenarios. The potential-outcome distribution is shared.
    truth = population_discount_effect(simulate_discount(20, seed=seed).config)
    for label, settings in SCENARIOS.items():
        for repeat in range(repetitions):
            run_seed = seed + repeat
            sim = simulate_discount(n, seed=run_seed, **settings)
            for method in ("Unadjusted difference", "Cross-fitted AIPW"):
                row = dict(scenario=label, repeat=repeat, seed=run_seed, n=n, method=method, truth=truth,
                           sample_expected=sim.truth.tau_profit.mean(),
                           sample_realized=(sim.truth.profit1-sim.truth.profit0).mean())
                try:
                    study = Study(sim.observed, "offered", "profit", FEATURES, "customer_id")
                    result = (difference_in_means(study) if method == "Unadjusted difference" else
                              aipw(study, seed=run_seed, folds=3, known_propensity=0.5 if settings["randomized"] else None))
                    row.update(status="ok", reason="", estimate=result.estimate, standard_error=result.standard_error,
                               ci_low=result.ci_low, ci_high=result.ci_high, error=result.estimate-truth,
                               covered=result.ci_low <= truth <= result.ci_high)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    row.update(status="failed", reason=str(exc), estimate=np.nan, standard_error=np.nan,
                               ci_low=np.nan, ci_high=np.nan, error=np.nan, covered=False)
                rows.append(row)
    raw = pd.DataFrame(rows)
    summary = summarize_repetitions(raw)
    summary["repetitions"] = summary.attempted
    summary["coverage_mcse"] = np.sqrt(summary.coverage*(1-summary.coverage)/summary.successful)
    return raw, summary
