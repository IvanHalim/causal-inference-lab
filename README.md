# Causal Inference Lab

A coupon can increase purchases and still lose money. This Python lab follows the decision from assignment to outcomes, contribution profit, and the value of a targeting rule on new customers. The same estimators work with other binary treatments and numeric outcomes.

![Profit estimates in the targeted campaign](docs/discount_comparison.png)

## Start locally

Use Python 3.10 or newer. The recorded validation used Python 3.12.16. Extract the full project, open a terminal in the directory containing this README, and create an environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[learn,app,dev]"
```

On Windows PowerShell activate with `.venv\Scripts\Activate.ps1` or use `.venv\Scripts\python.exe` directly. The package, notebooks, application, and bundled cases work offline after installation. Fetching the original email experiment is optional.

| To explore | Open or run |
|---|---|
| Build up the estimators, bootstrap, cross-fitting, DiD and cutoff designs | [Step-by-step notebook](notebooks/Build_Causal_Inference_Lab_Step_by_Step.ipynb) |
| Work an eight-person example, diagnose hidden confounding, assess hard capacity, and price an email experiment | [Decisions and identification notebook](notebooks/Decisions_and_Identification.ipynb) |
| Start JupyterLab | `python -m jupyterlab notebooks` |
| Use the interactive campaign, randomized email, job-training or CSV workflow | `python -m streamlit run app.py` |
| Inspect a completed analysis without Python | [Offline targeted campaign report](reports/discount_targeted/report.html) |
| Inspect executed runs, conclusions and validation commands | [Improvement report](IMPROVEMENT_REPORT.md) |

## From an effect to a decision

* **Choose the contrast.** For the campaign, treatment is assignment to one coupon offer. The primary target is the average change in one-period contribution profit across all eligible customers. Purchase and redemption are downstream. Customers who spend zero still count.
* **Use the assignment design.** A constant-probability experiment supports a treated-minus-control contrast. For targeted assignment, choose pretreatment causes of assignment and outcome. The package implements standardization, normalized IPW and cross-fitted AIPW. Each relies on overlap and assumptions about what was measured.
* **Account for each expense once.** Contribution equals gross margin times list-price sales, less redeemed discounts and per-offer contact cost. In the 5,000-customer simulation, the expected sales gain contributed 4.04 units of margin per eligible customer. The coupon cost 4.44 and contact cost 0.50, for a profit change of −0.91.
* **Evaluate the rule you would deploy.** Fit the profit model on training customers, select a threshold on validation customers, then compare five fixed strategies on the same test customers. A separate hard-capacity rule limits contacts within each batch. The randomized example gives the learned rule +0.37 profit units per eligible customer, with a 95% interval from −0.10 to +0.84. The predefined price-sensitivity rule gives +0.87 [−0.07, 1.80]. The paired difference is inconclusive. [Policy results](reports/policy_randomized.json)

### Run an analysis

```bash
python -m causal_inference_lab demo --out outputs/discount --seed 42 --n 3000
python -m causal_inference_lab demo --randomized --out outputs/randomized
python -m causal_inference_lab lalonde --out outputs/lalonde
python -m causal_inference_lab hillstrom --out outputs/hillstrom
python examples/analyze_campaign.py
```

The first three commands write HTML, JSON, estimates, balance, and clipping/trimming sensitivity. The simulated reports distinguish the population reference, the expected effect for the sampled customers, and the realized paired effect. The separate oracle CSV is for scoring simulations. Hillstrom recomputes the randomized contrasts from verified arm-level sufficient statistics and exports a fixed-margin profit scenario.

```python
from causal_inference_lab import FEATURES, Study, aipw, policy_experiment, simulate_discount

sim = simulate_discount(n=5000, randomized=True, seed=42)
study = Study(sim.observed, "offered", "profit", FEATURES, "customer_id")
effect = aipw(study, known_propensity=0.5)
policies = policy_experiment(study, lambda x: x.price_sensitive == 1,
                             known_propensity=0.5, max_fraction=0.3, seed=42)
print(effect.estimate, effect.ci_low, effect.ci_high)
print(policies.learned_minus_rule.to_dict())
```

For a CSV, select the roles and outcome window explicitly. Use the actual assignment probability for a randomized design. Omit it for the observational workflow. The Python API accepts row-aligned design probabilities for designs that vary assignment with baseline characteristics.

```bash
python -m causal_inference_lab analyze examples/discount_campaign.csv --treatment offered --outcome profit --covariates log_prior_spend prior_visits loyal price_sensitive channel --unit-id customer_id --known-propensity 0.5 --out outputs/import_example
```

### Two historical datasets

**Hillstrom retail experiment.** The source assigned 64,000 recent buyers to three email arms. The lab's primary contrast compares men's merchandise email with no email among 42,613 customers. Two-week spend rose by $0.770 [0.485, 1.055] per assigned customer. Any profit estimate requires supplied economics. The compact included moments reproduce the unadjusted contrasts offline. The acquisition script verifies the public release, rebuilds the moments from individual rows, checks them against the raw analysis, fits adjusted AIPW, and evaluates the five policies on an untouched test split at stated margins and costs. [Experiment description](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [Raw-row analysis evidence](reports/hillstrom/row_analysis.json)

```bash
python scripts/prepare_hillstrom.py --download --out outputs/hillstrom-prepared
# For an existing copy of the pinned release
python scripts/prepare_hillstrom.py --raw path/to/hillstorm_no_indices.csv.gz --out outputs/hillstrom-prepared
```

**Lalonde observational comparison.** The bundled 185 NSW treated participants and 429 nonexperimental PSID controls have different baseline characteristics. Treatment participation and earnings may share unrecorded causes. Only three treated people fall in the lowest propensity band alongside 149 controls. The ATE of the combined sample is unknown. [Dataset provenance](src/causal_inference_lab/data/lalonde_provenance.json) · [Support analysis](reports/lalonde/report.html)

## Reproduce the evidence

```bash
python -m pytest -q
python scripts/execute_notebook.py
python scripts/reproduce_reports.py --out outputs/reproduced
python scripts/run_benchmarks.py --repetitions 30 --n 1200 --out outputs/benchmarks
python scripts/run_calibration.py --profile smoke --out outputs/calibration-smoke
python scripts/run_calibration.py --profile study --out outputs/calibration-study
python scripts/run_calibration.py --profile study --bootstrap-check --out outputs/bootstrap-study
```

The notebook executor clears prior outputs and starts a fresh kernel for each notebook. The socketless alternative is `python scripts/execute_notebook.py --engine inprocess`. The smoke profile uses five draws per scenario. The study uses 300, with an analytic population ATE, paired seeds, raw attempted fits, and Monte Carlo intervals. The bootstrap check uses 199 refitted draws per method and replication in the regular observational design. [Simulation protocol](docs/SIMULATION.md) · [Study summaries](reports/calibration/study/summary.csv)

To verify an untouched delivery, run `python scripts/verify_manifest.py`. To recreate its ZIP from the reviewed file list, run `python scripts/package_project.py`.

## Statistical scope

Cross-sectional analyses assume independent assignment units. The balanced-panel DiD uses one change per independent unit, the sharp RDD targets the cutoff, and the capacity-policy interval uses independent batches. Designs with interference, clustered customer outcomes, staggered adoption or adaptive stopping require additional design-specific methods. A frozen-policy interval describes sampling variation conditional on learning. Transfer to a new market or a change in prices requires separate evidence.

[Analysis contracts and variable roles](docs/DATA_CONTRACT.md) · [Mathematics and diagnostics](docs/METHODS.md) · [Project guide](docs/PROJECT_GUIDE.md) · [References](docs/REFERENCES.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
