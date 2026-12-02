import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from causal_inference_lab import (Study, simulate_panel, simulate_rdd, difference_in_differences,
                                  pretrend_placebo, regression_discontinuity, fit_policy, evaluate_policy)


def test_did_recovers_effect_and_counts_units():
    panel = simulate_panel(n_units=2000)
    result = difference_in_differences(panel)
    assert abs(result.estimate-4) < 0.3
    assert result.n == 2000
    assert abs(pretrend_placebo(panel).estimate) < 0.3


def test_differential_trend_produces_expected_did_bias():
    good = difference_in_differences(simulate_panel(seed=9))
    bad = difference_in_differences(simulate_panel(seed=9, differential_trend=2))
    assert bad.estimate-good.estimate == pytest.approx(6)


@pytest.mark.parametrize("defect", ["duplicate", "unbalanced", "changing_group", "no_pre"])
def test_invalid_panel(defect):
    panel = simulate_panel()
    if defect == "duplicate": panel = pd.concat([panel, panel.iloc[[0]]])
    if defect == "unbalanced": panel = panel.iloc[1:]
    if defect == "changing_group": panel.loc[0, "group"] = 1-panel.loc[0, "group"]
    if defect == "no_pre": panel["time"] += 10
    with pytest.raises(ValueError):
        difference_in_differences(panel)


def test_rdd_exact_piecewise_linear_signal():
    x = np.linspace(-1, 1, 1000)
    y = 7+2*x+(x >= 0)*(4+3*x)
    result = regression_discontinuity(pd.DataFrame({"score": x, "outcome": y}))
    assert result.estimate == pytest.approx(4, abs=1e-10)


def test_rdd_recovers_noisy_discontinuity():
    result = regression_discontinuity(simulate_rdd(n=6000), treatment="treatment")
    assert result.ci_low < 5 < result.ci_high
    assert 0 < result.n < 6000


def test_rdd_rejects_fuzzy_assignment_and_empty_window():
    data = simulate_rdd()
    data.loc[0, "treatment"] = 1-data.loc[0, "treatment"]
    with pytest.raises(ValueError):
        regression_discontinuity(data, treatment="treatment")
    with pytest.raises(ValueError):
        regression_discontinuity(data, bandwidth=0.0001)


def split(study):
    train, test = train_test_split(np.arange(study.n), test_size=0.4, stratify=study.a, random_state=9)
    return study.subset(train), study.subset(test)


def test_policy_rejects_training_units(linear_study):
    policy = fit_policy(linear_study, learner="linear")
    with pytest.raises(ValueError, match="overlap"):
        evaluate_policy(policy, linear_study)


def test_policy_no_treatment_has_exact_zero_incremental_value(linear_study):
    train, test = split(linear_study)
    policy = fit_policy(train, learner="linear", max_fraction=0)
    r = evaluate_policy(policy, test)
    assert r.estimate == r.standard_error == r.ci_low == r.ci_high == 0
    assert r.details["selected"] == 0


def test_policy_known_positive_effect_and_cost_not_double_counted():
    x = np.linspace(-1, 1, 600)
    a = np.tile([0, 1], 300)
    s = Study(pd.DataFrame({"id": range(600), "x": x, "a": a, "y": 5+x+4*a}), "a", "y", ["x"], "id")
    train, test = split(s)
    policy = fit_policy(train, learner="linear", max_fraction=1, additional_cost=1)
    r = evaluate_policy(policy, test, known_propensity=0.5)
    assert r.estimate == pytest.approx(3)
    assert r.details["selection_rate"] == 1


def test_policy_decisions_do_not_use_evaluation_outcomes(linear_study):
    train, test = split(linear_study)
    policy = fit_policy(train, learner="linear")
    decisions = policy.decisions(test.x)
    test.data["y"] += 1000
    assert np.array_equal(policy.decisions(test.x), decisions)
    assert policy.decisions(train.x).mean() <= 0.3
