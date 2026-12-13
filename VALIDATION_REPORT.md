# Historical validation report — Causal Inference Lab v1.0.0

> This is the original v1.0.0 record for commit `efbaa97`. Paths, test counts, host limitations and results below describe that release. Current outputs are in `reports/`. For the independent baseline reproduction and the current release, see [IMPROVEMENT_REPORT.md](IMPROVEMENT_REPORT.md).

Validation date: **2026-12-02**. This report records executed checks; it does not assume a previous implementation was complete.

## Actual checks

| Check | Result |
|---|---|
| Fresh environment | New Python 3.12.16 virtual environment, without system-site-packages; installed declared extras with the tested direct-version constraints |
| Dependency consistency | `python -m pip check`: no broken requirements |
| Automated tests | **72 passed, 0 failed, 0 errors, 0 skipped**, including the Streamlit AppTest cases |
| Test duration | 16.726 seconds in the final recorded test run |
| Notebook structure | Valid nbformat v4; 62 cells, including 30 code cells |
| Notebook execution | All 30 code cells executed in order with zero errors; saved tables and 11 embedded PNG figures |
| Notebook engine | Fresh Python process using IPython; external kernel transport was unavailable (see limitation below) |
| Package build | Built a pure-Python wheel successfully using declared build metadata |
| Installed wheel | Removed editable installation and installed the wheel; imported it from site-packages outside the source checkout |
| Packaged data | Loaded all 614 real observations from the installed wheel; checksum validated |
| CLI from wheel | Generated a complete 400-customer report from outside the source directory |
| Source and app | Python compilation passed; no TODO/FIXME/NotImplemented placeholders found in implementation files |
| Interactive app logic | AppTest exercised initial load, comparisons, targeting, and the real-data branch without exceptions |
| Report outputs | Regenerated synthetic randomized/targeted reports, real benchmark, policy evaluation, quasi-experiments, and Monte Carlo outputs |

The notebook checks its manually derived mean difference, standard error, standardization, normalized IPW, and AIPW score against the package implementation. Its exact delivered execution metadata are in `reports/notebook_execution.json`; test records are in `reports/test-results.xml`.

## Meaningful correctness coverage

The test suite checks Welch estimates and intervals against SciPy; exact double-robust score identities under correct propensity or correct outcome models; full nuisance refitting in the bootstrap; out-of-fold row separation; known-effect recovery and repeated-sampling interval behavior; known-probability weighting; balance and ESS identities; column-role validation; oracle isolation; cost accounting and nonnegative coupon payments; zero-discount tail behavior; DiD unit counting and differential-trend bias; an exact piecewise-linear RDD; training/evaluation ID separation; policy costs and decisions; real-data provenance; successful and invalid CSV imports; HTML escaping and strict JSON export.

A single confidence interval is not required to cover the simulation truth: a valid 95% procedure can miss in an individual sample. Initial tests that incorrectly demanded coverage for one seed were replaced with appropriate numerical tolerances and a repeated-sampling check, rather than selecting a favorable seed.

## Reproducible example results

The targeted synthetic example uses 3,000 customers, seed 42, default coupon/cost configuration, 199 bootstrap draws, five AIPW folds, and propensity clipping at 0.02. Its expected simulation ATE is **−1.024 profit units per eligible customer**. The raw association is **+2.070**, while adjusted estimates are negative: outcome regression **−1.824**, IPW **−1.993**, and AIPW **−2.000**. Exact estimates, intervals, and data hashes are stored under `reports/discount_targeted/`.

The frozen targeting demonstration uses 5,000 randomized customers, a 60/40 train/test split, seed 42, and a 30% training capacity target. Its held-out estimated incremental profit is **+0.703** per eligible customer (95% interval **0.077 to 1.329**), with a 31.8% held-out selection rate. This is one synthetic experiment, conditional on the trained policy; it is not a guarantee of performance on other populations. The higher-than-30% rate demonstrates that a training threshold is not a hard future-batch budget.

The real Lalonde comparison has no oracle ATE. Its methods are reported without a ground-truth success claim. The sample's poor support and the identifying assumptions are described in the notebook and data documentation.

## Monte Carlo results, including failures

The delivered benchmark uses 30 repetitions per scenario, 1,200 customers each, seeds 200–229, three AIPW folds, and clipping at 0.02. It compares unadjusted and AIPW estimates. Raw observations of every repetition are saved in `reports/benchmarks/raw.csv`.

| Scenario | AIPW bias | AIPW RMSE | Empirical 95% coverage |
|---|---:|---:|---:|
| Randomized | -0.156 | 0.808 | 90.0% |
| Observed confounding | -0.162 | 1.078 | 96.7% |
| Hidden confounding | 2.737 | 2.822 | 3.3% |
| Limited overlap | 0.219 | 2.018 | 80.0% |

These modest simulation counts are a regression diagnostic, not precise coverage certification. Coverage has substantial Monte Carlo uncertainty; the summary CSV reports its estimated standard error, whose plug-in value at an empirical boundary can be zero even though true uncertainty is not. Hidden confounding and limited overlap intentionally break assumptions. The failures are preserved and explained rather than removed from the benchmark.

## Environment limitation: external notebook/UI transport

This execution workspace rejects both TCP and IPC socket binding. Standard `nbclient` kernel startup was attempted and failed before any notebook code ran. The full notebook was then executed through the provided **socketless IPython runner**, in a new process using the clean environment, with shared state across cells and captured rich outputs. Thus all code, assertions, and plots were executed, but **external Jupyter kernel transport and browser-based JupyterLab were not validated here**. Use the default kernel runner or JupyterLab on an ordinary local computer. The notebook itself does not depend on the socketless runner.

Streamlit was tested using AppTest rather than a live HTTP browser session. The UI logic, state changes, and analysis callbacks ran, but HTTP transport and visual browser layout across device sizes were not tested.

## Reproduce

```bash
python -m pip install -e ".[learn,app,dev]" -c requirements-tested.txt
python -m pytest -q --junitxml=reports/test-results.xml
python scripts/execute_notebook.py
python scripts/reproduce_reports.py --out outputs/reproduced
python scripts/run_benchmarks.py --repetitions 30 --n 1200 --out outputs/benchmarks
```

On a socket-restricted host, replace notebook execution with:

```bash
python scripts/execute_notebook.py --engine inprocess
```

`requirements-lock.txt` preserves the tested dependency versions for Python 3.12/Linux. Only that platform was tested. Floating-point and plotting differences can occur across numerical libraries or operating systems. The delivered manifest verifies original file bytes before edits; it is not a claim that regenerated PNG metadata or serialized paths are byte-identical on every machine.

## Known scope boundaries

No cluster-robust cross-sectional inference, sequential stopping, multiplicity correction, missing-data imputation, causal discovery, instrumental variables, ATT/matching, continuous/multi-arm treatment, staggered DiD, fuzzy RDD, robust RDD bias correction, hard-budget allocation, or production monitoring service is implemented. These are explicit scope exclusions rather than unfinished placeholders. See `docs/METHODS.md` for method-specific assumptions.

No GitHub changes were pushed and no pull request was created.
