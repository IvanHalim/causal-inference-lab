"""Monte Carlo calibration against an analytic superpopulation ATE."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import binomtest

from .estimators import aipw, difference_in_means, g_computation, ipw
from .simulation import Simulation
from .study import Study


@dataclass(frozen=True)
class Scenario:
    name: str
    n: int = 800
    outcome_curve: float = 0.0
    assignment_curve: float = 0.0
    concentration: float = 1.0
    heterogeneity: float = 0.8
    hidden: float = 0.0
    randomized: bool = False


SCENARIOS = (
    Scenario("randomized", randomized=True, outcome_curve=2),
    Scenario("both_correct"),
    Scenario("propensity_correct", outcome_curve=2),
    Scenario("outcome_correct", assignment_curve=1.3),
    Scenario("both_misspecified", outcome_curve=2, assignment_curve=1.3),
    Scenario("small_sample", n=200),
    Scenario("limited_overlap", concentration=4, outcome_curve=2),
    Scenario("constant_effect", heterogeneity=0),
    Scenario("hidden_confounding", hidden=1.4),
)
PROFILES = {"smoke": 5, "study": 300}
POPULATION_ATE = 1.0


def simulate_calibration(scenario, seed):
    """Linear working models use X alone. Curvature is observed through X, U is latent."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, scenario.n)
    u, noise0, noise1 = rng.normal(size=(3, scenario.n))
    curved = 3*x*x - 1  # mean zero for X ~ Uniform(-1,1)
    m0 = 2*x + scenario.outcome_curve*curved + u
    tau = POPULATION_ATE + scenario.heterogeneity*x
    y0, y1 = m0 + noise0, m0 + tau + noise1
    logit = scenario.concentration*(1.2*x + scenario.assignment_curve*curved) + scenario.hidden*u
    e = np.full(scenario.n, 0.5) if scenario.randomized else expit(logit)
    a = rng.binomial(1, e)
    observed = pd.DataFrame({"x": x, "a": a, "y": np.where(a, y1, y0)})
    truth = pd.DataFrame({"y0": y0, "y1": y1, "tau": tau, "propensity_given_x_u": e})
    return Simulation(observed, truth, vars(scenario).copy())


def summarize_repetitions(raw, groups=("scenario", "method")):
    """Accuracy conditional on finite fits. Also count failures as misses separately."""
    rows = []
    for keys, trials in raw.groupby(list(groups), sort=False):
        ok = trials.loc[trials.status == "ok"]
        count, attempted = len(ok), len(trials)
        covered = int(ok.covered.sum())
        row = dict(zip(groups, keys if isinstance(keys, tuple) else (keys,)))
        row.update(attempted=attempted, successful=count, failures=attempted-count,
                   failure_rate=1-count/attempted,
                   coverage_all_attempts=covered/attempted)
        failure_ci = binomtest(attempted-count, attempted).proportion_ci(method="wilson")
        row.update(failure_low=failure_ci.low, failure_high=failure_ci.high)
        if not count:
            row.update(dict.fromkeys(("bias", "bias_mcse", "rmse", "rmse_mcse", "coverage",
                                      "coverage_low", "coverage_high", "mean_width", "width_mcse",
                                      "mean_reported_se"), np.nan))
        else:
            error = ok.estimate - ok.truth
            width = ok.ci_high - ok.ci_low
            rmse = np.sqrt(np.mean(error**2))
            interval = binomtest(covered, count).proportion_ci(method="wilson")
            row.update(bias=error.mean(), bias_mcse=error.sem(), rmse=rmse,
                       rmse_mcse=(error**2).sem()/(2*rmse) if rmse else 0.0,
                       coverage=covered/count, coverage_low=interval.low, coverage_high=interval.high,
                       mean_width=width.mean(), width_mcse=width.sem(),
                       mean_reported_se=ok.standard_error.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_study(profile="smoke", *, seed=8200, bootstrap_check=False):
    """Paired seeds across scenarios. Realized and covariate-conditional truths are audit columns."""
    repetitions = PROFILES[profile]
    scenarios = SCENARIOS
    methods = ("Welch", "AIPW")
    if bootstrap_check:
        # A separate, computationally heavier interval experiment in the regular design.
        scenarios = (SCENARIOS[1],)
        methods = ("Outcome regression", "Hajek IPW")
    rows = []
    for scenario in scenarios:
        for run in range(repetitions):
            run_seed = seed + run
            sim = simulate_calibration(scenario, run_seed)
            # Share resamples across the two bootstrap methods, independent of DGP draws.
            bootstrap_seed = int(np.random.SeedSequence([run_seed, 1]).generate_state(1)[0])
            for method in methods:
                row = dict(scenario=scenario.name, seed=run_seed, n=scenario.n, method=method,
                           truth=POPULATION_ATE, sample_expected=sim.truth.tau.mean(),
                           sample_realized=(sim.truth.y1 - sim.truth.y0).mean())
                try:
                    study = Study(sim.observed, "a", "y", ["x"])
                    if method == "Welch":
                        result = difference_in_means(study)
                    elif method == "AIPW":
                        result = aipw(study, folds=3, seed=run_seed, clip=0.02,
                                      known_propensity=0.5 if scenario.randomized else None)
                    elif method == "Outcome regression":
                        result = g_computation(study, bootstrap=199, seed=bootstrap_seed)
                    else:
                        result = ipw(study, bootstrap=199, seed=bootstrap_seed)
                    row.update(status="ok", reason="", estimate=result.estimate,
                               standard_error=result.standard_error, ci_low=result.ci_low, ci_high=result.ci_high,
                               covered=result.ci_low <= POPULATION_ATE <= result.ci_high)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    row.update(status="failed", reason=str(exc), estimate=np.nan, standard_error=np.nan,
                               ci_low=np.nan, ci_high=np.nan, covered=False)
                rows.append(row)
    raw = pd.DataFrame(rows)
    return raw, summarize_repetitions(raw)


def observed_g_formula(scenario, nodes=64):
    """Integrate the exact observed-law contrast E_X[E(Y|1,X)-E(Y|0,X)] in this DGP."""
    x, x_weight = np.polynomial.legendre.leggauss(nodes)
    roots, u_weight = np.polynomial.hermite.hermgauss(nodes)
    u = np.sqrt(2)*roots
    u_weight = u_weight/np.sqrt(np.pi)
    curved = 3*x*x-1
    logit = scenario.concentration*(1.2*x+scenario.assignment_curve*curved)
    e = expit(logit[:, None] + scenario.hidden*u)
    if scenario.randomized:
        e = np.full_like(e, 0.5)
    # Bayes' rule weights the latent factor differently in the two observed arms.
    u1 = (e*u) @ u_weight / (e @ u_weight)
    u0 = ((1-e)*u) @ u_weight / ((1-e) @ u_weight)
    delta = POPULATION_ATE + scenario.heterogeneity*x + u1-u0
    return float(x_weight @ delta/2)
