import argparse
import json
from pathlib import Path
import pandas as pd
from .simulation import simulate_discount, discount_references, FEATURES
from .study import Study
from .workflow import compare_methods, export_analysis
from .datasets import load_lalonde
from .hillstrom import load_email_moments, email_effects, contribution_scenario


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local causal-inference experiments and reproducible reports.")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="Generate and analyze a synthetic discount campaign.")
    demo.add_argument("--n", type=int, default=3000)
    demo.add_argument("--randomized", action="store_true")
    demo.add_argument("--discount", type=float, default=12)
    demo.add_argument("--outcome", choices=["profit", "purchased", "gross_sales", "net_revenue"], default="profit")
    real = sub.add_parser("lalonde", help="Analyze the bundled real-world NSW/PSID comparison.")
    email = sub.add_parser("hillstrom", help="Recompute the randomized email ITT from verified aggregate moments.")
    email.add_argument("--out", type=Path, default=Path("outputs/hillstrom"))
    analyze = sub.add_parser("analyze", help="Analyze a local CSV after specifying column roles.")
    analyze.add_argument("csv", type=Path)
    analyze.add_argument("--treatment", required=True)
    analyze.add_argument("--outcome", required=True)
    analyze.add_argument("--covariates", nargs="+", required=True, help="Pretreatment columns only.")
    analyze.add_argument("--unit-id")
    analyze.add_argument("--known-propensity", type=float, help="Actual constant randomization probability; omit for observational data.")
    for p in (demo, real, analyze):
        p.add_argument("--out", type=Path, default=Path("outputs/analysis"))
        p.add_argument("--bootstrap", type=int, default=199)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--clip", type=float, default=0.02)
    args = parser.parse_args(argv)
    try:
        if args.command == "hillstrom":
            moments, source = load_email_moments()
            effects = email_effects(moments)
            args.out.mkdir(parents=True, exist_ok=True)
            effects.to_csv(args.out/"effects.csv", index=False)
            info = dict(provenance=source, contribution_scenario=contribution_scenario(effects))
            (args.out/"analysis.json").write_text(json.dumps(info, indent=2) + "\n")
            print(effects.to_string(index=False))
            return 0
        truth, known, sim = None, None, None
        if args.command == "demo":
            sim = simulate_discount(args.n, randomized=args.randomized, seed=args.seed, discount=args.discount)
            study = Study(sim.observed, "offered", args.outcome, FEATURES, "customer_id")
            known = 0.5 if args.randomized else None
            references = discount_references(sim, args.outcome)
            truth = references["sample_conditional_mean"]
            title = "Discount effectiveness · " + ("randomized" if args.randomized else "targeted assignment")
        elif args.command == "lalonde":
            study, provenance = load_lalonde()
            title = "Job training · observational NSW/PSID comparison"
        else:
            study = Study(pd.read_csv(args.csv), args.treatment, args.outcome, args.covariates, args.unit_id)
            known = args.known_propensity
            title = f"Causal analysis · {args.outcome}"
        analysis = compare_methods(study, bootstrap=args.bootstrap, seed=args.seed, clip=args.clip, known_propensity=known)
        if sim is not None:
            analysis.metadata["simulation"] = sim.config
            analysis.metadata["simulation_oracle_ate"] = truth
            analysis.metadata["reference_quantities"] = references
            analysis.metadata["population"] = "Simulated eligible customers in one campaign period"
        if args.command == "lalonde":
            analysis.metadata["provenance"] = provenance
            analysis.metadata["population"] = "Combined NSW treated and nonexperimental PSID comparison sample"
        export_analysis(analysis, study, args.out, title=title, truth=truth)
        if sim is not None:
            sim.observed.to_csv(args.out/"observed.csv", index=False)
            sim.truth.to_csv(args.out/"simulation_truth_DO_NOT_USE_AS_FEATURES.csv", index=False)
        print(analysis.table().to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print(f"\nSaved report: {(args.out/'report.html').resolve()}")
        return 0
    except (ValueError, FileNotFoundError, pd.errors.ParserError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
