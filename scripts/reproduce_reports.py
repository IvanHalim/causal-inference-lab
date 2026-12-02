"""Regenerate the delivered examples without relying on their saved results."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from causal_inference_lab import *
from causal_inference_lab.datasets import load_lalonde
from causal_inference_lab.workflow import compare_methods, export_analysis, json_safe
from causal_inference_lab.plots import effect_plot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/reproduced"))
    parser.add_argument("--bootstrap", type=int, default=199)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for randomized, name in [(False, "discount_targeted"), (True, "discount_randomized")]:
        sim = simulate_discount(3000, randomized=randomized, seed=42)
        s = Study(sim.observed, "offered", "profit", FEATURES, "customer_id")
        analysis = compare_methods(s, bootstrap=args.bootstrap, seed=42, known_propensity=0.5 if randomized else None)
        truth = float(sim.truth.tau_profit.mean())
        analysis.metadata.update(simulation=sim.config, simulation_oracle_ate=truth)
        export_analysis(analysis, s, args.out/name, title=name.replace("_", " ").title(), truth=truth)
        print(name, "oracle=", truth)
        print(analysis.table()[["method", "estimate", "ci_low", "ci_high"]].to_string(index=False))
        if not randomized:
            fig = effect_plot(analysis.estimates, truth=truth)
            fig.savefig(args.out/"discount_comparison.png", dpi=140, bbox_inches="tight")
            plt.close(fig)
    real, source = load_lalonde()
    analysis = compare_methods(real, bootstrap=args.bootstrap)
    analysis.metadata["provenance"] = source
    export_analysis(analysis, real, args.out/"lalonde", title="Job training: observational NSW/PSID comparison")
    rct = simulate_discount(5000, randomized=True, seed=42)
    s = Study(rct.observed, "offered", "profit", FEATURES, "customer_id")
    train, test = train_test_split(np.arange(s.n), test_size=0.4, stratify=s.a, random_state=42)
    policy = fit_policy(s.subset(train), max_fraction=0.3, seed=42)
    policy_results = [evaluate_policy(policy, s.subset(test), known_propensity=0.5, strategy=p).to_dict()
                      for p in ["none", "all", "learned"]]
    (args.out/"policy_evaluation.json").write_text(json.dumps(json_safe(policy_results), indent=2)+"\n")
    panel = simulate_panel()
    quasi = [difference_in_differences(panel), pretrend_placebo(panel), regression_discontinuity(simulate_rdd())]
    (args.out/"quasi_examples.json").write_text(json.dumps(json_safe([r.to_dict() for r in quasi]), indent=2)+"\n")


if __name__ == "__main__":
    main()
