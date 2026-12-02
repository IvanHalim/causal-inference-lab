import numpy as np
import pandas as pd
import pytest
from causal_inference_lab import Study, balance_table, overlap_summary
from causal_inference_lab.diagnostics import effective_sample_size, bias_sensitivity
from causal_inference_lab.results import normal_result


def base():
    return pd.DataFrame({"id": range(8), "a": [0, 1]*4, "y": range(8), "x": range(8)})


@pytest.mark.parametrize("kind", ["missing", "inf", "missing_column", "duplicate_role", "one_arm", "three_arms", "string_outcome", "duplicate_id", "duplicate_column"])
def test_invalid_study_rejected(kind):
    d = base()
    features = ["x"]
    if kind == "missing": d.loc[0, "x"] = np.nan
    if kind == "inf": d["y"] = np.inf
    if kind == "missing_column": features = ["absent"]
    if kind == "duplicate_role": features = ["y"]
    if kind == "one_arm": d["a"] = 1
    if kind == "three_arms": d.loc[0, "a"] = 2
    if kind == "string_outcome": d["y"] = "bad"
    if kind == "duplicate_id": d.loc[0, "id"] = 1
    if kind == "duplicate_column": d.columns = ["id", "a", "y", "y"]
    with pytest.raises(ValueError):
        Study(d, "a", "y", features, "id")


def test_input_data_not_mutated():
    d = base()
    original = d.copy()
    s = Study(d, "a", "y", ["x"], "id")
    s.data.loc[0, "x"] = 999
    pd.testing.assert_frame_equal(d, original)


def test_ess_known_examples():
    assert effective_sample_size(np.ones(10)) == 10
    assert effective_sample_size([0, 0, 4]) == 1
    assert effective_sample_size([1, 3]) == pytest.approx(1.6)


@pytest.mark.parametrize("weights", [[], [0, 0], [-1, 2], [np.nan, 1]])
def test_ess_bad_weights(weights):
    with pytest.raises(ValueError):
        effective_sample_size(weights)


def test_overlap_reports_clipping_and_never_silently_fixes():
    summary = overlap_summary([0, 0, 1, 1], [0, 0.5, 0.5, 1], clip=0.02)
    assert summary["clipped_fraction"] == 0.5
    assert summary["propensity_min"] == 0
    assert summary["propensity_max"] == 1
    assert summary["warnings"]


def test_weighted_balance_removes_known_imbalance():
    # 4 x=0 controls and 1 x=1 control; reverse for treated. e(x)=0.2 or 0.8.
    x = [0]*4+[1]+[0]+[1]*4
    a = [0]*5+[1]*5
    s = Study(pd.DataFrame({"a": a, "y": range(10), "x": x}), "a", "y", ["x"])
    e = np.where(np.array(x) == 1, 0.8, 0.2)
    table = balance_table(s, e)
    assert table.smd_before.iloc[0] > 1
    assert abs(table.smd_after.iloc[0]) < 1e-12


def test_constant_unbalanced_feature_exposes_infinite_smd():
    d = base(); d["x"] = d.a
    result = balance_table(Study(d, "a", "y", ["x"]))
    assert np.isinf(result.smd_before.iloc[0])


def test_sensitivity_shift_has_explicit_direction():
    r = normal_result("example", 3, 1, 100)
    row = bias_sensitivity(r, [0.2], [10]).iloc[0]
    assert row.adjusted_estimate == 1
    assert row.adjusted_ci_low == pytest.approx(r.ci_low-2)
