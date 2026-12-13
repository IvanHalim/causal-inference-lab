import numpy as np
import pandas as pd
import pytest
from scipy import stats

from causal_inference_lab import Study, policy_experiment
from causal_inference_lab.hillstrom import load_email_moments, email_effects, contribution_scenario, ARM_SIZES
from causal_inference_lab.policy import capacity_decisions, select_threshold, evaluate_policy, oracle_policy_values


def test_capacity_and_stable_ties_are_batch_local():
    score = [1,1,2,-2, -1,-2,-3,-4]
    assert list(capacity_decisions(score,4,.5)) == [1,0,1,0, 0,0,0,0]
    assert not capacity_decisions(score,4,0).any()
    assert capacity_decisions(np.ones(100),100,.58).sum() == 58
    assert list(capacity_decisions(score,4,1)) == [1,1,1,0, 0,0,0,0]
    with pytest.raises(ValueError, match="complete"):
        capacity_decisions(score,3,.5)


def test_policy_threshold_selection_ids_stay_out_of_evaluation(linear_study):
    train, val = (linear_study.subset(ix) for ix in np.array_split(np.arange(linear_study.n),2))
    with pytest.raises(ValueError, match="overlap"):
        select_threshold(train, train)
    chosen, selection = select_threshold(train, val, learner="linear")
    assert selection.selected.sum() == 1
    assert selection.loc[selection.selected, "validation_value"].iloc[0] == selection.validation_value.max()
    with pytest.raises(ValueError, match="overlap"):
        evaluate_policy(chosen, val)


def test_policy_mutating_final_outcomes_cannot_select_a_threshold(linear_study):
    rule = lambda x: x.x < 0
    result = policy_experiment(linear_study, rule, learner="linear", batch_size=20, max_fraction=.3)
    altered = linear_study.data.copy()
    altered.loc[result.test_indices, "y"] += 17*altered.loc[result.test_indices, "a"]
    new = policy_experiment(Study(altered,"a","y",["x"],"id"), rule, learner="linear", batch_size=20)
    pd.testing.assert_frame_equal(result.selection, new.selection)
    pd.testing.assert_frame_equal(result.decisions, new.decisions)
    assert result.estimates[1].estimate != new.estimates[1].estimate
    assert np.max(result.decisions.capacity.to_numpy().reshape(-1,20).sum(axis=1)) <= 6


def test_policy_intervals_and_feasible_oracle_have_analytic_reference():
    rng = np.random.default_rng(23)
    x = rng.uniform(-1,1,1000)
    a = rng.binomial(1,.5,1000)
    tau = 1+3*x
    study = Study(pd.DataFrame(dict(id=range(1000),x=x,a=a,y=5+x+tau*a)),"a","y",["x"],"id")
    trial = policy_experiment(study, lambda x: x.x < 0, additional_cost=.6, batch_size=10,
                              max_fraction=.2, known_propensity=np.full(study.n,.5), learner="linear")
    net = tau[trial.test_indices]-.6
    oracle = oracle_policy_values(trial, tau[trial.test_indices]).set_index("policy")
    assert oracle.loc["capacity","regret"] == pytest.approx(0,abs=1e-12)
    assert np.all(oracle.regret >= -1e-12)
    for r in [*trial.estimates,trial.learned_minus_rule]:
        action = (trial.decisions.learned-trial.decisions.predefined if r is trial.learned_minus_rule else trial.decisions[r.method])
        groups = (action.to_numpy()*net).reshape(-1,10).mean(axis=1)
        se = stats.sem(groups)
        assert r.n == trial.design["n_test"]
        assert r.estimate == pytest.approx(groups.mean())
        assert r.standard_error == pytest.approx(se)
        assert r.ci_low == pytest.approx(groups.mean()-stats.t.ppf(.975,len(groups)-1)*se)


def test_hillstrom_offline_summary_matches_scipy_reference_and_rows():
    moments, meta = load_email_moments()
    assert moments.groupby("segment").n.sum().to_dict() == ARM_SIZES
    assert meta["included_rows"] == 42613
    effects = email_effects(moments)
    primary = effects.query("population == 'all' and outcome == 'spend'").iloc[0]
    by_arm = moments.groupby("segment").sum(numeric_only=True)
    summary = []
    for arm in ["Mens E-Mail","No E-Mail"]:
        v = by_arm.loc[arm]
        sd = np.sqrt((v.spend_sumsq-v.spend_sum**2/v.n)/(v.n-1))
        summary.extend([v.spend_sum/v.n,sd,v.n])
    ref = stats.ttest_ind_from_stats(*summary,equal_var=False)
    assert primary.estimate/primary.standard_error == pytest.approx(ref.statistic)
    assert abs(primary.estimate-.769827)<.000001
    case = contribution_scenario(effects, margin=.4, contact_cost=.3)
    assert case["ci_low"] < 0 < case["ci_high"]
    assert case["break_even_contact_cost"] == pytest.approx(.4*primary.estimate)
    with pytest.raises(ValueError):
        contribution_scenario(effects, margin=1.5)
