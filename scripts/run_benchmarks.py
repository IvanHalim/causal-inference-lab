import argparse
from pathlib import Path
from causal_inference_lab.evaluation import benchmark

parser = argparse.ArgumentParser()
parser.add_argument("--repetitions", type=int, default=30)
parser.add_argument("--n", type=int, default=1200)
parser.add_argument("--seed", type=int, default=200)
parser.add_argument("--out", type=Path, default=Path("outputs/benchmarks"))
args = parser.parse_args()
raw, summary = benchmark(args.repetitions, args.n, args.seed)
args.out.mkdir(parents=True, exist_ok=True)
raw.to_csv(args.out/"raw.csv", index=False)
summary.to_csv(args.out/"summary.csv", index=False)
print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
