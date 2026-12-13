"""ATE estimators with explicit uncertainty calculations and nuisance separation."""
from dataclasses import dataclass
import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from .results import Estimate, score_result, validate_alpha
from .study import Study
from .models import fit_tlearner, propensity_model, probabilities, validate_clip, bounded_propensity
from .diagnostics import overlap_summary

ASSUMPTIONS = "Causal interpretation requires consistency, no interference, exchangeability given selected pretreatment covariates, and positivity."


def difference_in_means(study, *, alpha=0.05):
    """Treated minus control with independent-unit Welch uncertainty."""
    y1, y0 = study.y[study.a == 1], study.y[study.a == 0]
    return welch_from_moments(len(y1), y1.mean(), y1.var(ddof=1), len(y0), y0.mean(), y0.var(ddof=1), alpha=alpha)


def welch_from_moments(n1, mean1, variance1, n0, mean0, variance0, *, alpha=0.05):
    """Same comparison from arm sizes, means, and unbiased sample variances."""
    validate_alpha(alpha)
    if min(n0, n1) < 2 or any(int(n) != n for n in (n0, n1)):
        raise ValueError("Each arm needs at least two independent observations.")
    if not np.isfinite([mean0, mean1, variance0, variance1]).all() or min(variance0, variance1) < 0:
        raise ValueError("Supply finite means and nonnegative variances.")
    v1, v0 = variance1/n1, variance0/n0
    se = np.sqrt(v1+v0)
    estimate = float(mean1-mean0)
    df = (v1+v0)**2/(v1*v1/(n1-1)+v0*v0/(n0-1)) if se else np.inf
    q = stats.t.ppf(1-alpha/2, df)
    p = float(2*stats.t.sf(abs(estimate/se), df)) if se else float(estimate == 0)
    return Estimate("Unadjusted difference", estimate, float(se), float(estimate-q*se),
                    float(estimate+q*se), p, int(n1+n0), "Marginal difference (ATE under constant randomization)", 1-alpha,
                    ["A raw arm contrast identifies the ATE under constant-probability randomization, consistency and no interference. Targeted assignment or randomization probabilities varying with X can change the arm composition."],
                    {"interval": "Welch t", "degrees_of_freedom": float(df) if np.isfinite(df) else None,
                     "n_control": int(n0), "n_treated": int(n1)})


@dataclass
class NuisancePredictions:
    propensity: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray
    fold: np.ndarray


def fit_nuisances(study, *, folds=5, learner="linear", seed=42, known_propensity=None):
    """Out-of-fold predictions. Each row is predicted by models that did not train on it."""
    if not study.covariates:
        raise ValueError("Select at least one pretreatment covariate.")
    counts = np.bincount(study.a, minlength=2)
    if not isinstance(folds, int) or folds < 2 or counts.min() < folds or counts.min() < 4:
        raise ValueError("Use >=2 folds, >=4 observations per arm, and at least folds observations per arm.")
    known = None if known_propensity is None else probabilities(known_propensity, study.n)
    e, mu0, mu1 = (np.empty(study.n) for _ in range(3))
    fold_ids = np.empty(study.n, dtype=int)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for k, (train, test) in enumerate(splitter.split(study.x, study.a)):
        train_study = study.subset(train)
        model = fit_tlearner(train_study, learner, seed+k)
        mu0[test], mu1[test] = model.zero.predict(study.x.iloc[test]), model.one.predict(study.x.iloc[test])
        if known is None:
            pm = propensity_model(train_study.x).fit(train_study.x, train_study.a)
            e[test] = pm.predict_proba(study.x.iloc[test])[:, 1]
        else:
            e[test] = known[test]
        fold_ids[test] = k
    return NuisancePredictions(e, mu0, mu1, fold_ids)


def aipw_scores(y, a, propensity, mu0, mu1, *, clip=0.02):
    validate_clip(clip)
    y, a, e, m0, m1 = [np.asarray(v, dtype=float) for v in (y, a, propensity, mu0, mu1)]
    if y.ndim != 1 or any(v.shape != y.shape for v in (a, e, m0, m1)):
        raise ValueError("AIPW inputs must be same-length vectors.")
    if not all(np.isfinite(v).all() for v in (y, a, e, m0, m1)):
        raise ValueError("AIPW inputs must be finite.")
    if not np.isin(a, [0, 1]).all() or np.any((e < 0) | (e > 1)):
        raise ValueError("Treatment must be binary and propensities in [0,1].")
    e = bounded_propensity(e, clip)
    return m1-m0 + a*(y-m1)/e - (1-a)*(y-m0)/(1-e)


def aipw(study, *, folds=5, learner="linear", seed=42, clip=0.02, alpha=0.05,
         known_propensity=None):
    predictions = fit_nuisances(study, folds=folds, learner=learner, seed=seed,
                                known_propensity=known_propensity)
    return _aipw_result(study, predictions, folds, learner, clip, alpha, known_propensity)


def _aipw_result(study, predictions, folds, learner, clip, alpha, known_propensity):
    diagnostics = overlap_summary(study.a, predictions.propensity, clip=clip)
    scores = aipw_scores(study.y, study.a, predictions.propensity, predictions.mu0, predictions.mu1, clip=clip)
    result = score_result("Cross-fitted AIPW", scores, alpha=alpha,
                          warnings=[ASSUMPTIONS, *diagnostics["warnings"],
                                    "Asymptotic interval requires adequate nuisance convergence and overlap; cross-fitting is not a guarantee."],
                          details={"interval": "Cross-fitted influence-score normal", "folds": folds,
                                   "learner": learner, "known_propensity": known_propensity is not None,
                                   "overlap": diagnostics})
    return result


def _bootstrap(study, statistic, *, repetitions, seed, alpha, method, point, warnings, details):
    """IID pairs bootstrap; refit every nuisance model. Rare single-arm samples are redrawn."""
    validate_alpha(alpha)
    if not isinstance(repetitions, int) or repetitions < 30:
        raise ValueError("Use at least 30 bootstrap repetitions (199+ recommended).")
    rng = np.random.default_rng(seed)
    samples, rejected = [], 0
    for _ in range(repetitions*10):
        ix = rng.integers(0, study.n, study.n)
        if np.bincount(study.a[ix], minlength=2).min() < 2:
            rejected += 1
            continue
        # Duplicates are intentional bootstrap replicates, not repeated measurements.
        b = Study(study.data.iloc[ix], study.treatment, study.outcome, study.covariates)
        samples.append(float(statistic(b, ix)))
        if len(samples) == repetitions:
            break
    if len(samples) != repetitions or not np.isfinite(samples).all():
        raise ValueError("Bootstrap failed to produce enough finite two-arm samples.")
    low, high = np.quantile(samples, [alpha/2, 1-alpha/2])
    messages = list(warnings)
    if repetitions < 199:
        messages.append("Fewer than 199 bootstrap draws: interval endpoints have substantial Monte Carlo error.")
    return Estimate(method, float(point), float(np.std(samples, ddof=1)), float(low), float(high),
                    None, study.n, "ATE", 1-alpha, messages,
                    {**details, "interval": "IID pairs percentile bootstrap with nuisance refit",
                     "bootstrap_repetitions": repetitions, "bootstrap_redraws": rejected, "seed": seed})


def g_computation(study, *, learner="linear", bootstrap=199, seed=42, alpha=0.05):
    def statistic(s, _):
        return fit_tlearner(s, learner, seed).predict(s.x).mean()
    point = statistic(study, None)
    return _bootstrap(study, statistic, repetitions=bootstrap, seed=seed, alpha=alpha,
                      method="Outcome regression", point=point, warnings=[ASSUMPTIONS,
                          "Outcome-model misspecification and extrapolation can bias standardization."],
                      details={"learner": learner})


def ipw(study, *, bootstrap=199, seed=42, clip=0.02, alpha=0.05, known_propensity=None):
    """Hájek normalized IPW ATE with a full propensity-refitting pairs bootstrap."""
    validate_clip(clip)
    if not study.covariates and known_propensity is None:
        raise ValueError("Select pretreatment covariates or provide known assignment probabilities.")
    known = None if known_propensity is None else probabilities(known_propensity, study.n)
    def prop(s, ix):
        if known is not None:
            return known if ix is None else known[ix]
        return propensity_model(s.x).fit(s.x, s.a).predict_proba(s.x)[:, 1]
    def contrast(s, raw):
        e = bounded_propensity(raw, clip)
        return np.average(s.y[s.a == 1], weights=1/e[s.a == 1]) - np.average(s.y[s.a == 0], weights=1/(1-e[s.a == 0]))
    def statistic(s, ix):
        return contrast(s, prop(s, ix))
    raw = prop(study, None)
    diagnostics = overlap_summary(study.a, raw, clip=clip)
    return _bootstrap(study, statistic, repetitions=bootstrap, seed=seed, alpha=alpha,
                      method="IPW (Hájek)", point=contrast(study, raw),
                      warnings=[ASSUMPTIONS, *diagnostics["warnings"]],
                      details={"overlap": diagnostics, "known_propensity": known is not None})
