import numpy as np
import pandas as pd
import pytest
from scipy import stats
from causal_inference_lab import Study, aipw, ipw, g_computation, difference_in_means, fit_nuisances
from causal_inference_lab.estimators import aipw_scores
from causal_inference_lab.models import probabilities


def test_welch_matches_scipy(linear_study):
    s = linear_study
    actual = difference_in_means(s)
    oracle = stats.ttest_ind(s.y[s.a == 1], s.y[s.a == 0], equal_var=False)
    assert actual.p_value == pytest.approx(oracle.pvalue)
    interval = oracle.confidence_interval()
    assert actual.ci_low == pytest.approx(interval.low)
    assert actual.ci_high == pytest.approx(interval.high)


@pytest.mark.parametrize("difference", [0, 3])
def test_zero_variance_interval(difference):
    s = Study(pd.DataFrame({"a": [0, 0, 1, 1], "y": [2, 2, 2+difference, 2+difference]}), "a", "y", [])
    r = difference_in_means(s)
    assert r.standard_error == 0
    assert r.estimate == difference
    assert r.p_value == (1 if difference == 0 else 0)


@pytest.mark.parametrize("method", [aipw, ipw, g_computation])
def test_recovers_known_heterogeneous_linear_effect(linear_study, method):
    s = linear_study
    options = {} if method is aipw else {"bootstrap": 39}
    r = method(s, **options)
    truth = 2+0.4*s.x.x.mean()
    assert abs(r.estimate-truth) < 0.18
    # A 95% interval is allowed to miss on a particular draw. Coverage is checked
    # across repeated datasets, not by choosing a seed whose interval contains truth.
    assert r.ci_low < r.ci_high
    assert abs(r.estimate-truth) < 4*r.standard_error
    assert r.standard_error > 0


def test_ipw_constant_probability_equals_raw_means(linear_study):
    a = ipw(linear_study, known_propensity=0.37, bootstrap=30)
    b = difference_in_means(linear_study)
    assert a.estimate == pytest.approx(b.estimate)


def test_bootstrap_is_seeded_and_refits(monkeypatch, linear_study):
    import causal_inference_lab.estimators as module
    original = module.fit_tlearner
    calls = []
    def count(*args, **kwargs):
        calls.append(args[0].data.x.to_numpy().copy())
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "fit_tlearner", count)
    r = g_computation(linear_study, bootstrap=30, seed=8)
    assert len(calls) == 31
    assert not np.array_equal(calls[0], calls[1])
    assert r.to_dict() == g_computation(linear_study, bootstrap=30, seed=8).to_dict()


@pytest.mark.parametrize("correct", ["propensity", "outcome", "both"])
def test_double_robust_score_identity_exact_enumeration(correct):
    # Exact treatment proportions in each stratum remove Monte Carlo error.
    x = np.repeat(np.arange(4), 100)
    e = np.repeat([0.2, 0.4, 0.6, 0.8], 100)
    a = np.concatenate([np.r_[np.ones(k), np.zeros(100-k)] for k in [20, 40, 60, 80]])
    m0, m1 = 3+x*x, 5+x*x+x
    y = np.where(a == 1, m1, m0)
    used_e = e if correct in ["propensity", "both"] else np.full(len(x), 0.4)
    used_m0 = m0 if correct in ["outcome", "both"] else np.full(len(x), -8)
    used_m1 = m1 if correct in ["outcome", "both"] else np.full(len(x), 11)
    assert aipw_scores(y, a, used_e, used_m0, used_m1).mean() == pytest.approx(3.5)


def test_cross_fitting_never_predicts_training_rows(monkeypatch, linear_study):
    import causal_inference_lab.estimators as module
    seen = []
    class Model:
        def __init__(self, training_x):
            self.training_x = set(training_x)
        def predict(self, x):
            assert not self.training_x.intersection(x.x)
            seen.extend(x.x)
            return np.zeros(len(x))
    class Both:
        def __init__(self, x):
            self.zero = Model(x)
            self.one = Model(x)
    monkeypatch.setattr(module, "fit_tlearner", lambda s, *args: Both(s.x.x))
    pred = fit_nuisances(linear_study, folds=5, known_propensity=0.5)
    assert len(seen) == 2*linear_study.n
    assert len(set(seen)) == linear_study.n
    assert set(pred.fold) == set(range(5))
    assert np.all(pred.propensity == 0.5)


@pytest.mark.parametrize("value", [0, 1, -0.1, np.nan, [0.5]])
def test_known_probabilities_reject_bad_input(value):
    with pytest.raises(ValueError):
        probabilities(value, 8)


def test_bad_fold_count_and_small_bootstrap(linear_study):
    with pytest.raises(ValueError):
        fit_nuisances(linear_study, folds=1)
    with pytest.raises(ValueError):
        g_computation(linear_study, bootstrap=29)


def test_unseen_category_is_supported():
    frame = pd.DataFrame({"a": [0, 1]*20, "y": np.arange(40), "x": ["a"]*39+["rare"]})
    r = aipw(Study(frame, "a", "y", ["x"]))
    assert np.isfinite(r.estimate)


def test_no_covariates_allowed_only_for_unadjusted_or_known_ipw(linear_study):
    s = Study(linear_study.data, "a", "y", [])
    assert np.isfinite(difference_in_means(s).estimate)
    assert np.isfinite(ipw(s, known_propensity=0.5, bootstrap=30).estimate)
    with pytest.raises(ValueError):
        aipw(s)


def test_aipw_interval_repeated_sampling_calibration():
    covered = []
    errors = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=600)
        a = rng.binomial(1, 0.5, len(x))
        y = 2*x+3*a+rng.normal(size=len(x))
        r = aipw(Study(pd.DataFrame({"x": x, "a": a, "y": y}), "a", "y", ["x"]),
                 known_propensity=0.5, folds=2, seed=seed)
        covered.append(r.ci_low <= 3 <= r.ci_high)
        errors.append(r.estimate-3)
    assert np.mean(covered) >= 0.85  # Broad regression check, not precise coverage certification.
    assert abs(np.mean(errors)) < 0.05
