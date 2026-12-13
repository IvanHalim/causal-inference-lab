# Causal Inference Lab 1.1.0

Validated on December 6, 2026, with CPython 3.12.16 on macOS 13.4 arm64. The discount application now distinguishes the effect of offering a coupon, its contribution after expenses, and the value of a rule applied to new customers. Two findings illustrate why that distinction matters. The default offer increased purchases but lost money on average. A learned rule with a positive held-out estimate still had an interval crossing zero.

## Baseline verification

The starting checkout was clean at `efbaa97db21fba0201b1bd81ddfce759252b7b18`. I inspected both real-data provenance files, the generated and saved notebook, package modules, tests, dashboard, CLI, report generator, numerical outputs, and installation notes. There was no repository-specific agent instruction file. The 71 files listed in the original delivery manifest verified.

I reran the original code from a separate snapshot. All **72 tests passed** in 14.28 seconds, including the dashboard tests. The 62-cell notebook ran in a fresh IPython process with all 30 code cells executed. The three four-method reports, the training-threshold policy example, DiD/placebo/RDD and the four-scenario campaign benchmark reproduced. Maximum absolute numeric differences from the original were below $4\times10^{-15}$ for the two campaign estimate tables, $1.5\times10^{-11}$ for Lalonde, and $2.2\times10^{-13}$ across the 240 raw Monte Carlo estimate rows. [Baseline comparison record](reports/baseline_reproduction.json)

The original Welch calculation, arm standardization, normalized IPW, AIPW score, treatment-stratified folds, pipeline fitting, refitted pairs bootstrap and independent-unit DiD contrasts were sound in their stated designs. The two-split policy guarded against reusing training IDs. Its learned threshold selected 636 of 2,000 evaluation customers and yielded +0.703 [0.077, 1.329]. That 31.8% reach illustrates what a 30% **training** threshold means on a new sample.

The substantive limitations were in interpretation and evidence. A varying-probability randomized design can have different covariate mixtures in its two arms, yet the original unadjusted label said “ATE under randomization.” Campaign coverage was scored against a changing sample-conditional effect although the interval was a population sampling interval. Thirty replications could expose gross failures but poorly resolved coverage. A zero plug-in Monte Carlo SE at a boundary could imply false certainty. The original policy example had no independently selected threshold, predefined competitor or enforceable batch capacity. The only real case had nonexperimental controls.

## Implemented changes

| Area | Change and rationale |
|---|---|
| Causal questions | Added analysis contracts for the coupon, calibration, both real datasets, policy value, DiD and RDD. The notebooks work through a collider and distinguish population, sample-conditional, realized and policy-specific references. |
| Estimation | Kept the existing core estimators. Corrected raw-contrast labels, enabled unclipped interior probabilities, removed duplicate nuisance fits in the shared comparison and the IPW point calculation, and reused the Welch calculation for real aggregate data. A descriptive pretrend contrast now carries its own interpretation. Sharp RDD requires continuity of both potential-outcome means. |
| Model and interval checks | Added exact heterogeneous strata with varying known probabilities, row-aligned bootstrap reconstruction, propensity refit counts, full score decomposition, a SciPy unit-level DiD comparison, and statsmodels OLS and weighted HC3 references. A separate deletion calculation checks the HC3 SE. |
| Simulation | Added nine controlled designs with an analytic population ATE, distinct nuisance misspecifications, paired seeds, explicit failures, Monte Carlo uncertainty and a separate full-refit interval study. Updated the original campaign benchmark to use an independently integrated population target. |
| Diagnostics | Added arm quantiles, five support bands, baseline tail profiles, top-1% weight shares, ESS, and same-nuisance comparisons of clipping and trimming. Returned counts make target-population changes visible. Observational hidden-bias scenarios use the outcome scale. A separate DiD sensitivity uses actual spacing between dates. |
| Decision evaluation | The reusable API now admits a prespecified rule, validation-only threshold choice, an untouched final split, a hard per-batch cap, batch-level intervals, and a paired learned-minus-predefined contrast. The discount-specific simulation oracle integrates out the latent factor and obeys the same capacity. |
| Real evidence and teaching | Prepared the 64,000-row Hillstrom randomized retail study, analyzed the specified two-arm contrast, and distributed sufficient statistics for offline use. Added an executed companion notebook with worked exercises. Updated the existing notebook, CLI, app, offline report, and documentation. |

## Simulation results

The table reports AIPW behavior over **300 replications per design**, nominal 95% intervals. MCSE is the Monte Carlo standard error of the bias. The coverage range is a Wilson interval for the simulation proportion. Each scenario uses 800 customers except the 200-customer small-sample design.

| Design | Bias ± MCSE | RMSE | Mean width | Coverage [Monte Carlo 95% range] |
|---|---:|---:|---:|---:|
| Randomized | −.001 ± .010 | .165 | .637 | 95.3% [92.3, 97.2] |
| Both working models correct | −.009 ± .006 | .106 | .426 | 93.3% [89.9, 95.6] |
| Propensity correct | −.004 ± .011 | .186 | .759 | 96.0% [93.1, 97.7] |
| Outcome models correct | −.010 ± .006 | .102 | .417 | 95.7% [92.7, 97.5] |
| Both misspecified | +1.805 ± .010 | 1.813 | .646 | 0.0% [0.0, 1.3] |
| Small sample | −.008 ± .013 | .226 | .881 | 93.3% [89.9, 95.6] |
| Limited overlap | +.021 ± .053 | .914 | 3.491 | 94.0% [90.7, 96.2] |
| Constant conditional mean effect | −.010 ± .006 | .104 | .422 | 94.7% [91.5, 96.7] |
| Hidden confounding | +1.030 ± .005 | 1.034 | .387 | 0.0% [0.0, 1.3] |

Each scenario/method combination returned 300 finite fits. The upper Wilson limit for its failure probability is 1.26%. Both-nuisance misspecification and hidden confounding produced confident errors. In the limited-overlap design the large width is itself consequential. Its bias is smaller than its Monte Carlo SE, so these replications do not establish its sign. In the hidden design even exact integration of the observed-law regressions gives **2.03117** against a true causal ATE of **1**. Making the nuisance estimators perfect cannot solve that identification failure. [Raw results and uncertainty](reports/calibration/study/summary.csv) · [Exact observed-law contrasts](reports/identification.csv)

In the regular design the separate 300-replication bootstrap study used 199 pairs draws per method per dataset. Standardization had bias −0.0104, RMSE 0.1053 and coverage 93.7% [90.3, 95.9]. Hájek IPW had bias −0.0091, RMSE 0.1060 and coverage 94.7% [91.5, 96.7]. All 600 estimates returned. These runs address regular-design calibration. Other nuisance families, smaller arms, and rare outcomes can behave differently. [Bootstrap study](reports/calibration/bootstrap-study/summary.csv)

In the original-scale campaign benchmark the population ATE is approximately −0.986744. With 30 replications, AIPW coverage was 90.0% under randomization, 96.7% under observed confounding, 3.3% under hidden confounding and 80.0% under concentrated assignment. The corresponding Monte Carlo ranges are wide. The raw data retain the expected effect for each sampled mix and the realized paired effect. [Campaign benchmark](reports/benchmarks/summary.csv) · [Laws, targets and metric formulas](docs/SIMULATION.md)

## Business and real-data conclusions

**A positive sales response can lose contribution.** In the 5,000-customer randomized simulation, expected conversion increased by 12.58 percentage points and gross sales by 10.09 units per eligible customer. Incremental gross margin was 4.04, expected redeemed coupon expense was 4.44, and contact expense was 0.50. The sample-conditional profit change was −0.91. In the separate 3,000-customer targeted example, the raw association was +2.07, AIPW was −2.00 [−3.23, −0.77], and the sample-conditional reference was −1.02. The population reference is common to the two assignment designs. [Campaign report](reports/discount_targeted/report.html)

**A targeting rule needs its own evaluation.** The new randomized example uses a dedicated split RNG stream and 2,500 customers for fitting, 1,000 for threshold selection and 1,500 for final evaluation in 60 batches of 25. All values are incremental contribution per eligible customer relative to treating nobody. The capacity rule may select seven positive-score customers per batch.

| Policy | Selected / 1,500 | Estimated incremental value [95% interval] | Expected value on test X | Feasible oracle regret |
|---|---:|---:|---:|---:|
| Nobody | 0 | 0 [0, 0] | 0 | .665 |
| Everybody | 1,500 | −1.615 [−2.799, −.431] | −.867 | 1.532 |
| Predefined price-sensitive flag | 760 | .869 [−.065, 1.804] | .661 | .004 |
| Validation-selected learned rule | 178 | .371 [−.098, .841] | .202 | .463 |
| Hard batch capacity | 415 | .309 [−.377, .994] | .336 | .119 |

The learned-minus-predefined paired contrast was −0.498 [−1.201, 0.205]. The simple flag follows the simulated effect modifier closely, but the held-out outcomes leave the comparative advantage uncertain. Transfer to another retailer depends on measuring price sensitivity and on the intervention response. The first four simulation references compare with an unrestricted oracle. Only the final reference enforces the batch constraint. Under a binding cap the three unrestricted active rules may be infeasible. The observational version estimates the propensity on training data. It returned +0.089 [−1.294, 1.472] for the learned rule and +0.180 [−1.026, 1.386] for the capped rule. These evaluation intervals do not resolve their signs. [Randomized results](reports/policy_randomized.json) · [Observational results](reports/policy_observational.json)

**Randomized spending evidence and assumed profit.** In Hillstrom's study the men's email and no-email arms contained 21,307 and 21,306 customers. Mean two-week spend was $1.423 and $0.653 respectively, an assignment effect of **$0.770 [$0.485, $1.055]**. The raw-row cross-fitted estimate was $0.765 [$0.481, $1.050] using the known conditional assignment probability of 0.5. Conversion rose by 0.681 percentage points. With an assumed 40% contribution margin and $0.10 contact expense, the modeled contribution effect is $0.208 [$0.094, $0.322]. The break-even contact cost is about $0.308. Historical costs, later purchases and a policy oracle are unavailable. New/existing customer contrasts are exploratory and pointwise. The original host's HTTPS certificate could not be verified here. The pinned mirror downloaded successfully and matched the checksum published by scikit-uplift. [Original randomized design](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [Individual-row analysis](reports/hillstrom/row_analysis.json)

**Real-data policy replay.** At the same fixed economics, the email study used 21,312 fitting customers, 8,526 validation customers and 12,775 final customers in 511 batches. Emailing everybody gave +$0.219 [$0.039, $0.399] per eligible test customer against no email. The prespecified new-customer rule gave +$0.062 [−$0.037, $0.161], the learned rule +$0.108 [−$0.023, $0.240] and the capped rule +$0.101 [−$0.017, $0.218]. The paired learned-minus-predefined contrast was +$0.046 [−$0.063, $0.155]. These historical data leave the targeting advantage uncertain. The cap allowed seven of each 25 arrivals, which rules out emailing everybody. Regret is unavailable because the real trial observes only one outcome per customer. [Held-out policy results](reports/hillstrom/row_analysis.json)

**Weak support in the observational job-training case.** Of 185 treated participants, the weighted effective sample size was 56.0. The heaviest 1% of treated observations carried 11.9% of that arm's weight. The fitted-probability band at or below .05 contained 149 controls and three treated. At clipping .02 the AIPW estimate was $430 [−$1,627, $2,487]. Clipping at .10 gave $960 for all 614 people. Trimming at .10 retained 172 treated and 168 controls and gave $1,719 for a different fitted-support population. These estimates depend on untestable comparability of NSW and nonexperimental PSID participants. The benchmark supplies no known effect. [Estimates and support](reports/lalonde/report.html)

**Panel and cutoff checks.** The simulated common-adoption ATT estimate was 3.730 [3.443, 4.017] with 500 independent units. A linear untreated slope gap of one outcome unit per period shifts the ATT to 0.730 [0.443, 1.017]. The last-two-pre-period placebo was −0.003 [−0.487, 0.481]. A new shock coinciding with adoption can leave that contrast unchanged. Sharp RDD returned 4.905 [4.493, 5.318] around the cutoff using 900 positive-weight observations. The fixed-bandwidth HC3 interval leaves local approximation bias unresolved. [Quasi-experiments](reports/quasi_examples.json) · [Drift sensitivity](reports/did_sensitivity.csv)

## Executed studies and validation commands

All commands below use an isolated Python environment. Paths beginning with `/private/tmp` identify temporary validation directories on this host. `python` in the project commands denotes the activated project interpreter. BLAS threads were limited to one for the repeat comparisons. Plot and kernel caches were outside the delivery.

### Baseline

```bash
git archive --format=tar --prefix=causal-baseline-efbaa97/ HEAD -o /private/tmp/causal-baseline-efbaa97.tar
tar -xf /private/tmp/causal-baseline-efbaa97.tar -C /private/tmp
# Run in the extracted baseline with the original package first on PYTHONPATH
cd /private/tmp/causal-baseline-efbaa97
export PYTHONPATH=/private/tmp/causal-baseline-efbaa97/src
python scripts/verify_manifest.py
python -m pytest -q --junitxml=/private/tmp/causal-baseline-tests.xml
python scripts/execute_notebook.py --engine inprocess
python scripts/reproduce_reports.py --out /private/tmp/causal-baseline-reports
python scripts/run_benchmarks.py --repetitions 30 --n 1200 --out /private/tmp/causal-baseline-bench
```

### Current repository

In a fresh shell from the project root, the editable installation used the direct dependency constraints. The full resolved macOS environment is in `requirements-lock.txt`. The wheel installation check below uses a new environment.

```bash
python -m pip install -e ".[learn,app,dev]" -c requirements-tested.txt
python -m pip check
python -m compileall -q src scripts app.py examples tests
python -m pytest -q --junitxml=reports/test-results.xml
python scripts/build_notebook.py
python scripts/build_decision_notebook.py
python scripts/execute_notebook.py
python scripts/reproduce_reports.py --out reports
python scripts/run_benchmarks.py --repetitions 30 --n 1200 --out reports/benchmarks
python scripts/run_calibration.py --profile smoke --out reports/calibration/smoke
python scripts/run_calibration.py --profile study --out reports/calibration/study
python scripts/run_calibration.py --profile study --bootstrap-check --out reports/calibration/bootstrap-study
python scripts/prepare_hillstrom.py --raw /private/tmp/causal-hillstrom.csv.gz --out outputs/hillstrom
python scripts/prepare_hillstrom.py --download --out /private/tmp/causal-email-refetch
python scripts/check_dashboard.py
```

| Executed analysis | Population, settings and retained evidence |
|---|---|
| Controlled smoke and study | Nine designs × five seeds 8200–8204 and nine × 300 seeds 8200–8499. Welch and AIPW give 90 and 5,400 attempted estimates respectively. Each directory has its configuration and every raw row. The smoke seeds are also in the study. |
| Controlled bootstrap study | Regular observed-confounding design, n=800, 300 of the same seeds, two methods, 199 full refits per method per seed. Five seed-matched draws per method were separately replayed with the smoke profile. Bootstrap randomness uses its own seed stream. |
| Campaign Monte Carlo | Four designs × 30 seeds 200–229, n=1,200, three AIPW folds, clipping .02. Notebook additionally executes four × 20 seeds 200–219 at n=1,000. |
| Campaign reports and policies | Seed 42, n=3,000 each for randomized and targeted reports, five folds, clipping .02, 199 bootstrap draws. Seed 42, n=5,000 for both three-way policy designs and the original randomized 60/40 policy comparison. All five new rules share test customers within a design. |
| Primary notebook | Seed 42. Includes 5,000-customer randomized metrics, 3,000-customer targeted estimation, 20 illustrative bootstrap draws, four clipping choices, 5,000-customer confounding/overlap examples, the 614-row Lalonde analysis, 500-unit panels with slope gaps 0 and 1, and 3,000-score RDD at bandwidths .15, .30 and .50. |
| Companion notebook | Exact eight-customer and four-person collider tables, three illustrative buyer profiles, the five-draw calibration profile, exact observed-law limits, Lalonde with 99 bootstrap draws, the five-rule randomized policy study, Hillstrom moments, cost scenarios and the recorded raw-row policy replay, and a panel with a coincident shock of 2. The 300-draw table is read from the executed study. |
| Real data | Verified all 614 bundled Lalonde rows. Verified the pinned archive of 64,000 Hillstrom rows, recomputed six cells, ran raw and aggregate Welch, seven-baseline-feature five-fold AIPW and balance on the selected 42,613. Evaluated the five fixed policies under 40% margin and $0.10 per email using known p=.5. Repeated the public acquisition path and compared its aggregate bytes and adjusted analysis with the local preparation. |

**Observed checks.** The final checkout suite passed **91 tests**, with zero failures, errors or skips. Compilation and dependency checks passed. The two notebooks executed 30/30 and 12/12 code cells in separate clean external Jupyter kernels, produced 11 and 1 embedded figures, and recorded zero errors. The default sandbox denied local sockets. A loopback-enabled rerun validated real kernel transport. Streamlit returned HTTP 200 for both its entry page and health endpoint. AppTest exercised data import with explicit roles, both retail cases, observational Lalonde, effect comparisons, policy evaluation and repricing the real experiment. A separate live browser-layout inspection was attempted, but the browser connection service was unavailable. [Test results](reports/test-results.xml) · [Notebook execution record](reports/notebook_execution.json)

```bash
python -m causal_inference_lab demo --out outputs/discount --seed 42 --n 3000
python -m causal_inference_lab demo --randomized --out outputs/randomized
python -m causal_inference_lab lalonde --out outputs/lalonde
python -m causal_inference_lab hillstrom --out outputs/hillstrom-offline
python -m causal_inference_lab analyze examples/discount_campaign.csv --treatment offered --outcome profit --covariates log_prior_spend prior_visits loyal price_sensitive channel --unit-id customer_id --known-propensity 0.5 --out outputs/import_cli
python examples/analyze_campaign.py
```

All CLI and Python example commands exited successfully. The imported 1,000-customer CSV gave AIPW −1.9142 [−3.4738, −0.3547]. The CLI and Python API estimate tables matched byte for byte. The offline Hillstrom effect table matched the report generator. The primary controlled study and campaign raw estimates matched their repeat runs byte for byte. The independent bootstrap smoke replay reproduced all ten corresponding estimate rows.

### Installed distributions and ZIP

The wheelhouse was prepared once. The source distribution, the wheel built from it, dependency installation, and the project checks then ran offline. Both environments passed pip's dependency check. Outside the checkout, the wheel imported version 1.1.0 from site-packages, loaded all 614 Lalonde observations and all 64,000 customers represented by the email moments, reproduced the Hillstrom table, and exported a 400-customer synthetic HTML report. JupyterLab reported version 4.6.6. The optional platform lock records this tested environment.

```bash
python -m pip download --only-binary=:all: -r requirements-lock.txt --dest /private/tmp/causal-lab-wheelhouse
python -m pip download --only-binary=:all: "setuptools>=77" wheel --dest /private/tmp/causal-lab-wheelhouse
PIP_NO_INDEX=1 PIP_FIND_LINKS=/private/tmp/causal-lab-wheelhouse python -m build --outdir /private/tmp/causal-lab-dist
python -m venv /private/tmp/causal-lab-wheel-env
WHEEL_PY=/private/tmp/causal-lab-wheel-env/bin/python
"$WHEEL_PY" -m pip install --no-index --find-links /private/tmp/causal-lab-wheelhouse -r requirements-lock.txt
"$WHEEL_PY" -m pip install --no-index --find-links /private/tmp/causal-lab-wheelhouse '/private/tmp/causal-lab-dist/causal_inference_lab-1.1.0-py3-none-any.whl[learn,app,dev]'
"$WHEEL_PY" -m pip check
(cd /private/tmp && "$WHEEL_PY" -I -c 'import causal_inference_lab as lab; from causal_inference_lab.datasets import load_lalonde; from causal_inference_lab.hillstrom import load_email_moments; print(lab.__file__,load_lalonde()[0].n,load_email_moments()[0].n.sum())')
(cd /private/tmp && /private/tmp/causal-lab-wheel-env/bin/causal-lab hillstrom --out /private/tmp/causal-lab-wheel-email)
(cd /private/tmp && /private/tmp/causal-lab-wheel-env/bin/causal-lab demo --n 400 --bootstrap 39 --out /private/tmp/causal-lab-wheel-demo)
```

The ZIP is built from a reviewed positive inventory. Its 108 files comprise 107 checksummed project files plus the manifest itself. Each member's CRC was checked. The extracted copy passed the same 91 tests, and regenerating the 24 lightweight report-generator artifacts reproduced every file byte for byte on this host. Repacking from the extracted manifest produced an identical ZIP. The delivery excludes repository metadata, environments, build/cache directories, credentials, downloaded customer rows and transient outputs.

```bash
python scripts/verify_manifest.py
python scripts/package_project.py
python -m zipfile -e outputs/causal-inference-lab-1.1.0.zip /private/tmp/causal-lab-release-check
cd /private/tmp/causal-lab-release-check/causal-inference-lab
"$WHEEL_PY" scripts/verify_manifest.py
"$WHEEL_PY" -m pytest -q --junitxml=/private/tmp/causal-lab-archive-tests.xml
"$WHEEL_PY" scripts/reproduce_reports.py --out outputs/reproduced
"$WHEEL_PY" scripts/package_project.py --out /private/tmp/causal-lab-repacked.zip
```

## Remaining high-value work

1. Evaluate the frozen retail targeting rules prospectively with recorded contribution margins, actual offer cost and prespecified capacity. Historical email spending supports a revenue ITT, and the synthetic oracle is specific to its response law.
2. Add designs for store- or household-level assignment, unequal clusters and interference. Current cross-sectional and batch analyses rely on independent customers. The panel code accounts for repeated measurements within its specified independent unit.
3. Study rarer outcomes, heavier tails, other nuisance families and nuisance-estimation-aware observational policy intervals. Extend full-refit bootstrap calibration beyond the regular design. The nine scenarios were chosen to isolate mechanisms and do not span all plausible data laws.
4. Develop inference for scientifically defined overlap populations, and evaluate trend-break sensitivity with external information about untreated changes. Fixed-bandwidth RDD bias correction and staggered adoption require additional estimators.
