"""Run the controlled simulation study. Raw rows include every attempted estimate."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from causal_inference_lab.calibration import PROFILES, SCENARIOS, calibration_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--seed", type=int, default=8200)
    parser.add_argument("--bootstrap-check", action="store_true",
                        help="Run the two full-refit bootstrap methods in the both-correct design.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw, summary = calibration_study(args.profile, seed=args.seed, bootstrap_check=args.bootstrap_check)
    args.out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out / "raw.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    settings = {"profile": args.profile, "replications_per_scenario": PROFILES[args.profile],
                "seed_start": args.seed, "population_ate": 1.0, "confidence_level": 0.95,
                "folds": 3, "clip": 0.02, "bootstrap_draws": 199 if args.bootstrap_check else None,
                "bootstrap_seed": "SeedSequence([data_seed, 1]).generate_state(1)[0]" if args.bootstrap_check else None,
                "scenarios": [asdict(s) for s in SCENARIOS if s.name in set(raw.scenario)]}
    (args.out / "configuration.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
