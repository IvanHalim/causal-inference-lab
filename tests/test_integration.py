import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from causal_inference_lab.datasets import load_lalonde
from causal_inference_lab import Study, simulate_discount, FEATURES
from causal_inference_lab.workflow import compare_methods, export_analysis, render_report


def test_real_dataset_integrity_and_design():
    s, meta = load_lalonde()
    assert s.n == 614
    assert s.a.sum() == 185
    assert "NOT a randomized" in meta["note"]
    assert len(meta["sha256"]) == 64


def test_analysis_and_offline_export(tmp_path):
    sim = simulate_discount(400, randomized=True)
    s = Study(sim.observed, "offered", "profit", FEATURES, "customer_id")
    analysis = compare_methods(s, bootstrap=30, known_propensity=0.5)
    export_analysis(analysis, s, tmp_path)
    parsed = json.loads((tmp_path/"analysis.json").read_text())
    assert len(parsed["estimates"]) == 4
    assert (tmp_path/"balance.csv").is_file()
    page = (tmp_path/"report.html").read_text()
    assert "data:image/png;base64," in page
    assert "<script" not in page
    assert "NaN" not in (tmp_path/"analysis.json").read_text()
    hostile = render_report(analysis, s.a, title="<script>alert(1)</script>")
    assert "<script>" not in hostile and "&lt;script&gt;" in hostile


def test_cli_demo(tmp_path):
    proc = subprocess.run([sys.executable, "-m", "causal_inference_lab", "demo", "--n", "300",
                           "--bootstrap", "30", "--out", str(tmp_path)], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path/"observed.csv").is_file()
    assert (tmp_path/"report.html").is_file()


def test_cli_bad_csv_gives_actionable_error(tmp_path):
    file = tmp_path/"invalid.csv"
    file.write_text("a,y,x\n1,2,3\n1,2,3\n")
    proc = subprocess.run([sys.executable, "-m", "causal_inference_lab", "analyze", str(file),
                           "--treatment", "a", "--outcome", "y", "--covariates", "x"], text=True, capture_output=True)
    assert proc.returncode != 0
    assert "both 0 and 1" in proc.stderr


def test_cli_imports_valid_csv_with_explicit_roles(tmp_path):
    data = simulate_discount(300, randomized=True, seed=8).observed
    csv = tmp_path/"campaign.csv"
    data.to_csv(csv, index=False)
    out = tmp_path/"result"
    proc = subprocess.run([sys.executable, "-m", "causal_inference_lab", "analyze", str(csv),
                           "--treatment", "offered", "--outcome", "profit", "--covariates", *FEATURES,
                           "--unit-id", "customer_id", "--known-propensity", "0.5", "--bootstrap", "30",
                           "--out", str(out)], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    result = json.loads((out/"analysis.json").read_text())
    assert result["metadata"]["n"] == 300
    assert result["metadata"]["assignment"] == "Known probability supplied"
