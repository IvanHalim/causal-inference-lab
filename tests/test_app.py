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
