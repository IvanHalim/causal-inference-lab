import numpy as np
import pandas as pd
import pytest
from causal_inference_lab import simulate_discount, continuous_sample_size, binary_sample_size, sample_ratio_mismatch, FEATURES


def test_sample_size_reference_values():
    assert continuous_sample_size(10, 1)["per_arm"] == 1570
    assert binary_sample_size(0.5, 0.05)["per_arm"] == 1565
    assert continuous_sample_size(10, 2)["per_arm"] < continuous_sample_size(10, 1)["per_arm"]


@pytest.mark.parametrize("args", [(0, 1), (10, 0), (-10, 1), (10, np.nan)])
def test_invalid_power_inputs(args):
    with pytest.raises(ValueError):
        continuous_sample_size(*args)


def test_srm_balanced_and_broken():
    assert not sample_ratio_mismatch([0, 1]*500)["flagged"]
    assert sample_ratio_mismatch([0]*100+[1]*900)["flagged"]
    assert not sample_ratio_mismatch([0]*100+[1]*900, expected_treated=0.9)["flagged"]


def test_synthetic_data_seed_and_oracle_isolation():
    s = simulate_discount(1000, seed=8)
    again = simulate_discount(1000, seed=8)
    pd.testing.assert_frame_equal(s.observed, again.observed)
    assert not set(s.truth.columns).intersection(s.observed.columns)
    assert set(FEATURES).issubset(s.observed.columns)
    a = s.observed.offered
    assert np.allclose(s.observed.profit, np.where(a, s.truth.profit1, s.truth.profit0))
    assert np.array_equal(s.observed.purchased, np.where(a, s.truth.purchase1, s.truth.purchase0))


def test_profit_accounting_and_zero_coupon():
    s = simulate_discount(1000, discount=0, contact_cost=0.7)
    assert np.allclose(s.truth.tau_profit, -0.7)
    assert np.array_equal(s.truth.purchase1, s.truth.purchase0)
    expected = 0.4*s.observed.gross_sales-0.7*s.observed.offered
    assert np.allclose(s.observed.profit, expected)


def test_randomization_ignores_targeting_and_hidden_assignment():
    a = simulate_discount(1000, randomized=True, seed=5, hidden_confounding=0, overlap_strength=1)
    b = simulate_discount(1000, randomized=True, seed=5, hidden_confounding=2, overlap_strength=3)
    pd.testing.assert_frame_equal(a.observed, b.observed)
    assert np.all(a.truth.propensity == 0.5)


def test_default_campaign_sales_can_rise_while_profit_falls():
    s = simulate_discount(5000)
    assert s.truth.tau_purchase.mean() > 0
    assert s.truth.tau_gross_sales.mean() > 0
    assert s.truth.tau_profit.mean() < 0


def test_coupon_never_creates_negative_customer_payment():
    sim = simulate_discount(15000, discount=30, seed=10)
    assert sim.observed.net_revenue.min() >= 0
    assert np.all(sim.truth.tau_purchase >= 0)


def test_zero_coupon_never_changes_conversion_even_in_tails():
    sim = simulate_discount(100000, discount=0, seed=10)
    assert np.all(sim.truth.tau_purchase == 0)
    assert np.array_equal(sim.truth.purchase0, sim.truth.purchase1)
