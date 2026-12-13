import numpy as np
import pandas as pd
import pytest

from causal_inference_lab import Study, difference_in_means, ipw, simulate_discount, simulate_panel
from causal_inference_lab.calibration import SCENARIOS, observed_g_formula, summarize_repetitions, simulate_calibration
from causal_inference_lab.estimators import aipw_scores
from causal_inference_lab.quasi import did_trend_sensitivity, regression_discontinuity
from causal_inference_lab.simulation import discount_references, discount_profit_cate, population_discount_effect
from causal_inference_lab.workflow import compare_methods


def test_hajek_vector_weights_travel_with_bootstrap_rows():
    x = np.repeat([0, 1], 40)
    a = np.r_[np.ones(10), np.zeros(30), np.ones(30), np.zeros(10)].astype(int)
    e = np.where(x, .75, .25)
    y = np.where(x, 10+a, 2+2*a)
    s = Study(pd.DataFrame(dict(a=a, x=x, y=y)), "a", "y", ["x"])
    estimate = ipw(s, known_propensity=e, bootstrap=39, seed=5, clip=0)
    assert estimate.estimate == pytest.approx(1.5)
    assert difference_in_means(s).estimate == pytest.approx(5.25)
    rng = np.random.default_rng(5)
    boot = []
    for _ in range(39):
        ix = rng.integers(len(x), size=len(x))
        w1, w0 = a[ix]/e[ix], (1-a[ix])/(1-e[ix])
        boot.append(w1 @ y[ix]/w1.sum() - w0 @ y[ix]/w0.sum())
    np.testing.assert_allclose([estimate.standard_error, estimate.ci_low, estimate.ci_high],
                               [np.std(boot, ddof=1), *np.quantile(boot, [.025,.975])])
    report = compare_methods(s, bootstrap=30, known_propensity=e, clip=0)
    assert "association" in report.estimates[0].estimand
    assert report.metadata["design_probability"]["min"] == .25


def test_ipw_refits_each_propensity(monkeypatch, linear_study):
    import causal_inference_lab.estimators as estimators
    original = estimators.propensity_model
    fitted_rows = []
    def counted(x):
        fitted_rows.append(x.x.to_numpy().copy())
        return original(x)
    monkeypatch.setattr(estimators, "propensity_model", counted)
    ipw(linear_study, bootstrap=30)
    assert len(fitted_rows) == 31
    assert not np.array_equal(fitted_rows[0], fitted_rows[1])


def test_clipping_can_break_correct_propensity_identity():
    a = np.tile(np.r_[1, np.zeros(9)], 5)
    e = np.full(len(a), .1)
    y = 3*a
    zero = np.zeros(len(a))
    assert np.mean(aipw_scores(y, a, e, zero, zero, clip=0)) == pytest.approx(3)
    assert np.mean(aipw_scores(y, a, e, zero, zero, clip=.2)) == pytest.approx(1.5)
    with pytest.raises(ValueError, match="strictly"):
        aipw_scores(y, a, zero, zero, zero, clip=0)


def test_point_sensitivity_preserves_target_or_states_new_population(linear_study):
    report = compare_methods(linear_study, bootstrap=30, clip=.02)
    table = report.sensitivity.set_index(["operation", "cutoff"])
    assert table.loc[("clip", .02),"aipw"] == pytest.approx(report.estimates[-1].estimate)
    assert set(table.xs("clip").retained) == {linear_study.n}
    trim = table.loc[("trim", .1)]
    assert trim.retained == ((report.propensity >= .1) & (report.propensity <= .9)).sum()
    assert trim.retained == trim.control + trim.treated
    assert sum(r["control"] for r in report.overlap["support_counts"]) == (linear_study.a == 0).sum()


def test_nonfinite_and_all_failed_fits_are_visible():
    trials = pd.DataFrame(dict(scenario="test", method=["a","a","b"], status=["ok","failed","failed"],
                               estimate=[2,np.nan,np.nan], truth=2, covered=[True,False,False],
                               standard_error=.5, ci_low=1, ci_high=3))
    summary = summarize_repetitions(trials).set_index("method")
    assert summary.loc["a","coverage"] == 1
    assert 0 < summary.loc["a","coverage_low"] < 1
    assert summary.loc["a","coverage_all_attempts"] == .5
    assert summary.loc["b","failure_rate"] == 1
    assert np.isnan(summary.loc["b","rmse"])


def test_calibration_observed_law_and_realized_potential_outcomes():
    for s in SCENARIOS:
        sim = simulate_calibration(s, 53)
        assert np.array_equal(sim.observed.y, np.where(sim.observed.a, sim.truth.y1, sim.truth.y0))
        assert set(sim.observed).isdisjoint(sim.truth)
        if not s.hidden:
            assert observed_g_formula(s) == pytest.approx(1)
    assert observed_g_formula(SCENARIOS[-1], 48) == pytest.approx(2.03116643, abs=1e-7)


def test_population_reference_and_deployable_oracle():
    sim = simulate_discount(500, discount=0, contact_cost=.7)
    np.testing.assert_allclose(discount_profit_cate(sim.observed, sim.config), -.7)
    assert population_discount_effect(sim.config) == pytest.approx(-.7)
    for key in ["purchased", "net_revenue", "gross_sales"]:
        assert all(v == pytest.approx(0) for v in discount_references(sim, key).values())
    ordinary = simulate_discount(400, seed=28)
    assert population_discount_effect(ordinary.config, nodes=48) == pytest.approx(population_discount_effect(ordinary.config, nodes=96), abs=2e-5)
    refs = discount_references(ordinary, "net_revenue")
    assert refs["sample_conditional_mean"] == pytest.approx(ordinary.truth.tau_net_revenue.mean())


def test_did_drift_on_irregularly_spaced_panel():
    d = simulate_panel(seed=8)
    d["time"] = d.time.map(dict(enumerate([0, 1, 4, 10, 12, 15])))
    reference = did_trend_sensitivity(d, [0], intervention_time=10).iloc[0]
    d.outcome += .6*d.time*d.group
    changed = did_trend_sensitivity(d, [.6], intervention_time=10).iloc[0]
    assert changed.time_gap == pytest.approx((10+12+15-0-1-4)/3)
    np.testing.assert_allclose(changed[["att","ci_low","ci_high"]], reference[["att","ci_low","ci_high"]])


def test_rdd_hc3_matches_leave_one_unit_out_wls():
    rng = np.random.default_rng(3)
    x = np.linspace(-.9,.9,80)
    a = (x >= 0).astype(int)
    y = 1+3*x+2*a+rng.normal(scale=1+abs(x))
    result = regression_discontinuity(pd.DataFrame(dict(score=x,outcome=y,treat=a)), treatment="treat", bandwidth=1)
    z = np.column_stack([np.ones(len(x)), a, x, a*x])
    def wls(keep):
        w = np.sqrt(1-np.abs(x[keep]))
        return np.linalg.lstsq(z[keep]*w[:,None], y[keep]*w, rcond=None)[0][1]
    ids = np.arange(len(x))
    value = wls(ids)
    # For linear WLS the HC3 sandwich equals the sum of outer products of deletion shifts.
    independent_se = np.linalg.norm([wls(ids[ids != j])-value for j in ids])
    np.testing.assert_allclose([result.estimate, result.standard_error], [value, independent_se])


def test_regression_estimators_match_statsmodels(linear_study):
    import statsmodels.api as sm
    from causal_inference_lab import g_computation, simulate_rdd
    s = linear_study
    x = s.x.x.to_numpy()
    # Saturated treatment interactions reproduce two arm-specific linear regressions.
    design = np.column_stack([np.ones(s.n), x, s.a, s.a*x])
    beta = sm.OLS(s.y, design).fit().params
    assert g_computation(s, bootstrap=30).estimate == pytest.approx(beta[2]+beta[3]*x.mean())
    data = simulate_rdd(900, seed=13)
    window = data.loc[data.score.abs() < .3]
    z, a = window.score, window.treatment
    wls = sm.WLS(window.outcome, np.column_stack([np.ones(len(a)),a,z,z*a]),
                 weights=1-z.abs()/.3).fit(cov_type="HC3", use_t=False)
    fit = regression_discontinuity(data, bandwidth=.3, treatment="treatment")
    np.testing.assert_allclose([fit.estimate,fit.standard_error,fit.ci_low,fit.ci_high],
                               [wls.params.iloc[1],wls.bse.iloc[1],*wls.conf_int().iloc[1]])


def test_did_contrast_and_ci_match_scipy_on_units():
    from scipy import stats
    from causal_inference_lab import difference_in_differences
    panel = simulate_panel(n_units=90, periods=6, seed=32)
    wide = panel.pivot(index=["unit","group"], columns="time", values="outcome")
    change = wide[[3,4,5]].mean(axis=1)-wide[[0,1,2]].mean(axis=1)
    treated, control = change.xs(1,level="group"), change.xs(0,level="group")
    ci = stats.ttest_ind(treated,control,equal_var=False).confidence_interval()
    result = difference_in_differences(panel.sample(frac=1,random_state=4))
    np.testing.assert_allclose([result.estimate,result.ci_low,result.ci_high],
                               [treated.mean()-control.mean(),ci.low,ci.high])
