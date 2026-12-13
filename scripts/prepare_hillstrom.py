"""Verify the upstream release and reproduce aggregate moments and a row-level adjusted analysis."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from causal_inference_lab import Study, aipw, difference_in_means, policy_experiment
from causal_inference_lab.diagnostics import balance_table
from causal_inference_lab.hillstrom import (ARM_SIZES, BASELINE, MIRROR, OUTCOMES, RAW_HASH, SOURCE,
                                          contribution_scenario, email_effects)
from causal_inference_lab.workflow import json_safe


def prepare(raw, out):
    if hashlib.sha256(raw).hexdigest() != RAW_HASH:
        raise ValueError("Unexpected release SHA-256. Check the source before using another file.")
    frame = pd.read_csv(io.BytesIO(raw), compression="gzip")
    if frame.segment.value_counts().to_dict() != ARM_SIZES or frame.isna().any().any():
        raise ValueError("Unexpected sample composition or missing values.")
    moment_rows = []
    for (arm, newbie), group in frame.groupby(["segment", "newbie"], sort=True):
        row = {"segment": arm, "newbie": newbie, "n": len(group)}
        for outcome in OUTCOMES:
            y = group[outcome]
            row[f"{outcome}_sum"] = y.sum()
            row[f"{outcome}_sumsq"] = y.pow(2).sum()
        moment_rows.append(row)
    moments = pd.DataFrame(moment_rows)
    out.mkdir(parents=True, exist_ok=True)
    moment_file = out/"hillstrom_moments.csv"
    moments.to_csv(moment_file, index=False, float_format="%.6f", lineterminator="\n")
    provenance = dict(name="Hillstrom MineThatData email experiment (2008)", source=SOURCE, release=MIRROR,
                      release_sha256=RAW_HASH, moments_sha256=hashlib.sha256(moment_file.read_bytes()).hexdigest(),
                      group_sizes=ARM_SIZES, original_rows=len(frame), included_rows=42613,
                      treatment="Assignment to men's merchandise email versus no email",
                      population="Customers who purchased within the prior 12 months in this field experiment",
                      assignment="Three equal-probability randomized arms. Conditioning on the two named arms gives p=1/2.",
                      window="Two weeks from the campaign", primary_outcome="spend, USD per assigned customer",
                      pretreatment=list(BASELINE), exclusions="Women's merchandise email arm only")
    effects = email_effects(pd.read_csv(moment_file))
    binary = frame.loc[frame.segment != "Womens E-Mail"].copy()
    binary["email"] = (binary.segment == "Mens E-Mail").astype(int)
    binary["customer_row"] = binary.index  # row key from pinned file, no source customer ID
    study = Study(binary, "email", "spend", BASELINE, "customer_row")
    crude = difference_in_means(study)
    aggregated = effects.query("population == 'all' and outcome == 'spend'").iloc[0]
    np.testing.assert_allclose([crude.estimate, crude.ci_low, crude.ci_high],
                               aggregated[["estimate", "ci_low", "ci_high"]].to_numpy(float), atol=1e-9)
    adjusted = aipw(study, known_propensity=0.5, folds=5, seed=42, clip=0)
    # Freeze the hypothetical economics and baseline rule before fitting any policy.
    margin, expense = 0.40, 0.10
    binary["scenario_profit"] = margin*binary.spend-expense*binary.email
    decision_study = Study(binary, "email", "scenario_profit", BASELINE, "customer_row")
    policies = policy_experiment(decision_study, lambda x: x.newbie == 1,
                                 known_propensity=0.5, clip=0, seed=42)
    policy_record = {"assumed_margin": margin, "assumed_cost_per_email": expense,
                     "predefined_rule": "newbie == 1", "design": policies.design,
                     "threshold_candidates": policies.selection.to_dict("records"),
                     "estimates": [r.to_dict() for r in policies.estimates],
                     "paired_learned_minus_predefined": policies.learned_minus_rule.to_dict()}
    result = {"protocol": provenance, "effects": effects.to_dict("records"),
              "contribution_scenario": contribution_scenario(effects), "adjusted_spend": adjusted.to_dict(),
              "held_out_policy_scenario": policy_record,
              "balance": balance_table(study, np.full(study.n, 0.5)).to_dict("records"),
              "nuisances": "Fold-specific arm linear models, seven baseline variables, five stratified folds, seed 42. Design e=0.5."}
    for name, content in [("hillstrom_provenance.json", provenance), ("row_analysis.json", result)]:
        (out/name).write_text(json.dumps(json_safe(content), indent=2, allow_nan=False)+"\n")
    print(effects.to_string(index=False))
    print("Cross-fitted spend ATE and 95% interval", adjusted.estimate, adjusted.ci_low, adjusted.ci_high)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw", type=Path, help="Path to the pinned .csv.gz release for offline preparation.")
    source.add_argument("--download", action="store_true", help="Download the pinned release in memory.")
    parser.add_argument("--out", type=Path, default=Path("outputs/hillstrom"))
    args = parser.parse_args()
    if args.download:
        with urlopen(MIRROR, timeout=60) as response:
            raw = response.read()
    else:
        raw = args.raw.read_bytes()
    prepare(raw, args.out)
