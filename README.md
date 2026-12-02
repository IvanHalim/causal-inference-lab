# Causal Inference Lab

**Did an intervention change outcomes, for whom, and was it worth its cost?**

A Python learning project and local analysis workbench. Discount effectiveness is the main end-to-end case: an offer can raise conversion and sales while reducing profit. The lab compares randomized evidence with observational adjustment, shows failure cases, and evaluates a frozen targeting policy on held-out customers.

![Method comparison](docs/discount_comparison.png)

## Start here

Python **3.10+** is required; the delivered version was validated on Python 3.12. Unzip the entire project first. Run commands from the folder containing this README and `pyproject.toml`.

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the package and the notebook, dashboard, and test dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[learn,app,dev]"
```

If PowerShell blocks activation, use `.venv\Scripts\python.exe` instead of `python` in the remaining commands. You do not need to change machine-wide execution policy.

### Learn step by step

```bash
python -m jupyterlab notebooks/Build_Causal_Inference_Lab_Step_by_Step.ipynb
```

The notebook includes saved execution outputs and plots. It derives the estimators, checks manual calculations against package functions, compares methods, exposes failure cases, evaluates targeting, and works through real data and quasi-experiments. It uses the package in this ZIP; it is not a standalone notebook detached from the project.

### Open the dashboard

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Explore synthetic campaigns, the real benchmark, or your own CSV; compare methods; inspect overlap; plan experiments; evaluate targeting; export JSON and self-contained HTML reports. Calculations run locally. No API keys, external model downloads, or network access are needed after installation.

For a zero-install preview, open **`reports/discount_targeted/report.html`** in your browser. This is a saved report, not the interactive dashboard.

### Reproduce an analysis

```bash
python -m causal_inference_lab demo --out outputs/discount --seed 42 --n 3000
python -m causal_inference_lab demo --randomized --out outputs/randomized
python -m causal_inference_lab lalonde --out outputs/lalonde
```

These commands generate a report, estimates, balance diagnostics, and JSON reproduction metadata. The demo additionally exports observed data and a separate oracle file. Never use the oracle file as modeling input.

## What is implemented

| Area | Working implementation |
|---|---|
| Study design | Potential outcomes, explicit estimand and column roles, pre/post-treatment guidance, continuous and binary sample-size planning |
| Randomized evidence | Intention-to-treat mean differences, Welch intervals, known assignment probabilities, sample-ratio mismatch check |
| Observational effects | Outcome standardization, normalized IPW, cross-fitted AIPW; numeric and categorical covariates |
| Uncertainty | Pairs bootstrap with full nuisance refitting for standardization and IPW; influence-score intervals for AIPW |
| Diagnostics | Propensity distributions, clipping disclosure, weighted effective sample sizes, before/after standardized balance |
| Sensitivity | Clipping comparison, hypothetical hidden-bias scenarios, simulated hidden confounding and overlap failures |
| Heterogeneity and targeting | Linear/forest T-learners, frozen training threshold, independent held-out doubly robust policy evaluation |
| Quasi-experiments | Common-adoption balanced-panel DiD; pretrend placebo; sharp local-linear RDD with triangular weights and HC3 intervals |
| Real data | Bundled, checksummed Lalonde NSW/PSID observational comparison and documented provenance |
| Reproducibility | Seeded simulations, Monte Carlo benchmark, tested source package, executed notebook, CLI, dashboard, offline reports |

## A minimal Python example

```python
from causal_inference_lab import Study, FEATURES, simulate_discount, aipw

simulation = simulate_discount(n=4000, randomized=True, seed=42)
study = Study(simulation.observed, "offered", "profit", FEATURES, "customer_id")
result = aipw(study, known_propensity=0.5)
print(result.estimate, (result.ci_low, result.ci_high))
```

For observational data, omit `known_propensity`; the propensity is estimated from the selected pretreatment covariates. Specifying `0.5` does not make a dataset randomized.

## Use your own CSV

```bash
python -m causal_inference_lab analyze campaign.csv --treatment offered --outcome profit --covariates prior_spend prior_visits channel --unit-id customer_id --out outputs/my_campaign
```

One row must represent one independent assignment unit; treatment must be numeric 0/1; outcome must be finite numeric; categories must be strings; selected columns cannot contain missing values. Supply `--known-propensity 0.5` only when that was the actual constant assignment probability. The Python API also accepts row-specific known probabilities; the guided CLI/UI support constant probabilities.

Include eligible nonbuyers with zero purchase outcome. Use assignment to an offer, rather than redemption, as the treatment for intention-to-treat analysis. For **total effects**, do not adjust for purchase, redemption, or post-offer engagement. See [the data contract](docs/DATA_CONTRACT.md).

## Validation and reproducibility

```bash
python -m pytest -q
python scripts/execute_notebook.py
python scripts/run_benchmarks.py --repetitions 30 --n 1200 --out outputs/benchmarks
python scripts/reproduce_reports.py --out outputs/reproduced
```

`VALIDATION_REPORT.md` records the actual delivery checks, including clean-environment execution. `requirements-tested.txt` records direct package versions used for those checks; `requirements-lock.txt` records the full tested environment. The `pyproject.toml` ranges are the normal installation path; the tested lock is an optional reproducibility aid for Python 3.12, not a promise of compatibility on every operating system.

The delivery workspace blocks local kernel sockets. All notebook code cells were therefore executed in order in a fresh Python process using IPython, with their outputs saved; external Jupyter kernel transport could not be validated here. On a similarly restricted Unix host, `python scripts/execute_notebook.py --engine inprocess` reproduces that socketless execution. Normal laptop usage uses JupyterLab or the default kernel executor above.

## How to navigate

```text
app.py                 Local Streamlit dashboard
src/causal_inference_lab/
  study.py             Explicit data validation
  simulation.py        Synthetic campaigns, panels, and cutoff designs
  estimators.py        Mean difference, standardization, IPW, AIPW
  models.py            Preprocessing and nuisance models
  diagnostics.py       Balance, overlap, and bias scenarios
  design.py            Power planning and assignment monitoring
  policy.py            Frozen targeting and held-out evaluation
  quasi.py             Restricted DiD and RDD designs
  datasets.py          Real-data loading and checksum validation
  evaluation.py        Monte Carlo comparisons
  workflow.py          Shared analysis and report exports
notebooks/             Executed learning walkthrough
tests/                 Statistical, integration, and dashboard checks
reports/               Reproducible saved examples and validation evidence
docs/                  Methods, assumptions, data contract, and references
```

## Practical boundaries

This v1 is a transparent educational workbench, not an automatic causal-discovery or production decision system. Statistical adjustment cannot prove that all confounders were measured. Confidence intervals do not include model-design uncertainty or unspecified hidden bias. A positive estimate alone is not a rollout recommendation.

The implementation assumes independent cross-sectional units. It does not implement cluster-robust cross-sectional inference, missing-data imputation, sequential testing, multiple-testing correction, instrumental variables, staggered-adoption DiD, fuzzy RDD, automated adjustment-set discovery, continuous/multi-arm treatments, or spillover models. RDD intervals are not bias corrected. Targeting uses a training-population capacity target, not a hard future-batch budget or a general constrained optimizer. Monitoring is limited to assignment integrity and diagnostics; there is no production monitoring service.

The real benchmark is job training rather than a live retail campaign. The retail data are intentionally synthetic so the true effects and failure mechanisms can be inspected. Sensitive historical benchmark covariates are used for methodological comparison; the guided app does not target individuals in that dataset.

See [methods](docs/METHODS.md), [project design](docs/PROJECT_GUIDE.md), [references](docs/REFERENCES.md), and [third-party notices](THIRD_PARTY_NOTICES.md). Original code and synthetic data are MIT licensed; bundled third-party data retain the source terms.
