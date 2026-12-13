"""Randomized email assignment, evaluated offline from additive arm moments."""
from hashlib import sha256
from importlib.resources import files
import io
import json
import numpy as np
import pandas as pd

from .estimators import welch_from_moments

SOURCE = "https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html"
MIRROR = "https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/hillstorm_no_indices.csv.gz"
RAW_HASH = "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f"
ARM_SIZES = {"Mens E-Mail": 21307, "No E-Mail": 21306, "Womens E-Mail": 21387}
BASELINE = ("recency", "history", "mens", "womens", "zip_code", "newbie", "channel")
OUTCOMES = ("spend", "conversion", "visit")


def load_email_moments():
    data = files("causal_inference_lab").joinpath("data")
    raw = data.joinpath("hillstrom_moments.csv").read_bytes()
    meta = json.loads(data.joinpath("hillstrom_provenance.json").read_text())
    if sha256(raw).hexdigest() != meta["moments_sha256"]:
        raise ValueError("Bundled email aggregate checksum mismatch.")
    return pd.read_csv(io.BytesIO(raw)), meta


def email_effects(moments):
    """Welch contrasts after pooling sufficient statistics within each requested population."""
    rows = []
    for subgroup, subset in [("all", moments), ("new", moments[moments.newbie == 1]),
                             ("existing", moments[moments.newbie == 0])]:
        sums = subset.groupby("segment").sum(numeric_only=True)
        for metric in OUTCOMES:
            arms = []
            for arm in ("Mens E-Mail", "No E-Mail"):
                values = sums.loc[arm]
                n, total = int(values["n"]), values[f"{metric}_sum"]
                variance = (values[f"{metric}_sumsq"]-total**2/n)/(n-1)
                arms.extend([n, total/n, variance])
            estimate = welch_from_moments(*arms)
            rows.append(dict(population=subgroup, outcome=metric, n_treated=arms[0], n_control=arms[3],
                             treated_mean=arms[1], control_mean=arms[4], estimate=estimate.estimate,
                             standard_error=estimate.standard_error, ci_low=estimate.ci_low, ci_high=estimate.ci_high))
    return pd.DataFrame(rows)


def contribution_scenario(effects, *, margin=0.4, contact_cost=0.10):
    """Transform a spend ATE into a hypothetical contribution scenario at fixed economics."""
    if not np.isfinite([margin, contact_cost]).all() or not 0 <= margin <= 1 or contact_cost < 0:
        raise ValueError("Use a margin fraction in [0,1] and a finite nonnegative contact cost.")
    row = effects.loc[(effects.population == "all") & (effects.outcome == "spend")].iloc[0]
    return dict(margin=margin, contact_cost=contact_cost,
                estimate=margin*row.estimate-contact_cost, ci_low=margin*row.ci_low-contact_cost,
                ci_high=margin*row.ci_high-contact_cost, break_even_contact_cost=margin*row.estimate)
