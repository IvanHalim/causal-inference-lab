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
from causal_inference_lab.campaign import campaign_policy_report
from causal_inference_lab.simulation import discount_references
from causal_inference_lab.hillstrom import load_email_moments, email_effects, contribution_scenario
from causal_inference_lab.calibration import SCENARIOS, observed_g_formula
from causal_inference_lab.quasi import did_trend_sensitivity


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
        analysis.metadata.update(simulation=sim.config, simulation_oracle_ate=truth,
                                 reference_quantities=discount_references(sim, "profit"),
                                 population="Simulated eligible customers in one campaign period")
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
    analysis.metadata["population"] = "Combined NSW treated and nonexperimental PSID comparison sample"
    export_analysis(analysis, real, args.out/"lalonde", title="Job training: observational NSW/PSID comparison")
    rct = simulate_discount(5000, randomized=True, seed=42)
    s = Study(rct.observed, "offered", "profit", FEATURES, "customer_id")
    train, test = train_test_split(np.arange(s.n), test_size=0.4, stratify=s.a, random_state=42)
    policy = fit_policy(s.subset(train), max_fraction=0.3, seed=42)
    policy_results = [evaluate_policy(policy, s.subset(test), known_propensity=0.5, strategy=p).to_dict()
                      for p in ["none", "all", "learned"]]
    (args.out/"policy_evaluation.json").write_text(json.dumps(json_safe(policy_results), indent=2)+"\n")
    for campaign, assignment in [(rct, "randomized"), (simulate_discount(5000, seed=42), "observational")]:
        record = campaign_policy_report(campaign)
        (args.out/f"policy_{assignment}.json").write_text(json.dumps(json_safe(record), indent=2)+"\n")
    moments, source = load_email_moments()
    effects = email_effects(moments)
    email_dir = args.out/"hillstrom"
    email_dir.mkdir(exist_ok=True)
    effects.to_csv(email_dir/"effects.csv", index=False)
    (email_dir/"analysis.json").write_text(json.dumps(dict(provenance=source, contribution_scenario=contribution_scenario(effects)), indent=2)+"\n")
    exact = [{"scenario": s.name, "causal_ate": 1.0, "observed_law_g_formula": observed_g_formula(s)} for s in SCENARIOS]
    pd.DataFrame(exact).to_csv(args.out/"identification.csv", index=False)
    panel = simulate_panel()
    quasi = [difference_in_differences(panel), pretrend_placebo(panel), regression_discontinuity(simulate_rdd())]
    (args.out/"quasi_examples.json").write_text(json.dumps(json_safe([r.to_dict() for r in quasi]), indent=2)+"\n")
    did_trend_sensitivity(panel, [-1, 0, 0.5, 1, 1.5]).to_csv(args.out/"did_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
