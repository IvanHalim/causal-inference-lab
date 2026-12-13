from pathlib import Path
import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1]/"app.py"


def test_dashboard_loads_and_compares():
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    assert not app.exception
    app.select_slider[0].set_value(39).run()
    app.select_slider[1].set_value(500).run()
    app.button[0].click().run()
    assert not app.exception
    assert len(app.dataframe) >= 2


def test_dashboard_real_benchmark_and_targeting():
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.button[1].click().run()
    assert not app.exception
    app.selectbox[0].set_value("Job training benchmark").run()
    assert not app.exception
    assert any("NOT a randomized" in w.value for w in app.warning)


def test_real_email_case_reprices_the_same_spend_contrast():
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.selectbox[0].set_value("Randomized retail email").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 9
    saved_policies = next(w.value for w in app.dataframe if "policy" in w.value.columns)
    assert set(saved_policies.policy) == {"none", "all", "predefined", "learned", "capacity"}
    assert app.metric[0].value == "$0.208"
    cost = next(w for w in app.number_input if "cost per email" in w.label)
    cost.set_value(.50).run()
    assert not app.exception
    assert app.metric[0].value == "$-0.192"


def test_dashboard_shows_all_five_policy_values_and_paired_reference():
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.radio[0].set_value("Randomized experiment").run()
    app.button[1].click().run()
    assert not app.exception
    table = next(w.value for w in app.dataframe if "incremental_profit" in w.value.columns)
    assert set(table.policy) == {"none","all","predefined","learned","capacity"}
    assert table.loc[table.policy=="capacity","selected_fraction"].iloc[0] <= .30


def test_dashboard_uploads_campaign_with_explicit_column_roles():
    from causal_inference_lab import FEATURES
    app = AppTest.from_file(str(APP), default_timeout=90).run()
    app.selectbox[0].set_value("Upload CSV").run()
    csv = (APP.parent/"examples/discount_campaign.csv").read_bytes()
    app.file_uploader[0].set_value(("campaign.csv",csv,"text/csv")).run()
    def select(label, value):
        next(w for w in app.selectbox if w.label == label).set_value(value).run()
    select("Treatment column", "offered")
    select("Outcome column", "profit")
    select("Unit identifier", "customer_id")
    app.multiselect[0].set_value(list(FEATURES)).run()
    app.checkbox[0].check().run()
    app.select_slider[0].set_value(39).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    table = next(w.value for w in app.dataframe if "estimand" in w.value.columns)
    assert len(table) == 4 and table.estimand.iloc[0] == "Assignment ATE"
