"""Offline, checksum-verified real-world teaching data."""
from importlib.resources import files
import hashlib
import io
import json
import pandas as pd
from .study import Study


def load_lalonde():
    root = files("causal_inference_lab").joinpath("data")
    raw = root.joinpath("lalonde.csv").read_bytes()
    metadata = json.loads(root.joinpath("lalonde_provenance.json").read_text())
    if hashlib.sha256(raw).hexdigest() != metadata["sha256"]:
        raise ValueError("Bundled Lalonde data checksum mismatch.")
    data = pd.read_csv(io.BytesIO(raw)).rename(columns={"rownames": "unit_id"})
    if len(data) != 614 or data.treat.sum() != 185:
        raise ValueError("Unexpected Lalonde sample composition.")
    return Study(data, "treat", "re78", ["age", "educ", "race", "married", "nodegree", "re74", "re75"], "unit_id"), metadata
