"""Create the original learning notebook. Execution is a separate reproducibility step."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(dedent(text).strip()))


md(r"""
# Build a Causal Inference Lab, Step by Step

**From “customers who got a discount spent more” to “the offer caused enough incremental profit to justify it.”**

This notebook is a guided implementation walkthrough. We will define a causal question, simulate data with known effects, derive and compare estimators, inspect their assumptions, evaluate targeting on held-out data, and work through a real observational benchmark. The numerical routines live in `src/causal_inference_lab`; the notebook exposes their logic and checks that manual calculations agree with them.

**What you will build:** randomized effect estimation, outcome standardization, inverse-probability weighting, cross-fitted AIPW, overlap/balance diagnostics, fixed-horizon experiment planning, a frozen targeting policy, common-adoption DiD, and sharp local-linear RDD.

**Prerequisites:** Python, arrays/dataframes, basic probability, mean/variance, regression. No paid APIs or online downloads are required after package installation. Run this inside the complete extracted project, not as an isolated `.ipynb`.

Run `python -m pip install -e ".[learn,app,dev]"` from the project root, select that environment as the notebook kernel, then **Restart Kernel and Run All**. Default execution takes a few minutes depending on hardware. Saved outputs in the delivered notebook are from an actual complete execution.
""")

md("""
## 1. Set up one reproducible workspace

Every stochastic step receives an explicit seed. The source package is the implementation we will reuse. The root finder supports launching Jupyter from either the project root or `notebooks/`; it does not download or install anything silently.
""")
code("""
from pathlib import Path
import sys, platform, json

candidates = [Path.cwd(), *Path.cwd().parents]
ROOT = next((p for p in candidates if (p / "pyproject.toml").exists()
             and (p / "src/causal_inference_lab").is_dir()), None)
if ROOT is None:
    raise RuntimeError("Open this notebook from the extracted causal-inference-lab project.")
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display
from sklearn.model_selection import train_test_split, StratifiedKFold
import causal_inference_lab as lab
from causal_inference_lab import *
from causal_inference_lab.models import fit_tlearner, propensity_model
from causal_inference_lab.estimators import aipw_scores
from causal_inference_lab.diagnostics import effective_sample_size, bias_sensitivity
from causal_inference_lab.plots import effect_plot, overlap_plot, balance_plot
from causal_inference_lab.workflow import compare_methods, export_analysis
from causal_inference_lab.datasets import load_lalonde
from causal_inference_lab.evaluation import benchmark
from causal_inference_lab.simulation import discount_references

SEED = 42
BOOTSTRAP = 199
OUTPUT = ROOT / "outputs/notebook"
OUTPUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 15)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
print({"python": platform.python_version(), "lab": lab.__version__, "numpy": np.__version__, "pandas": pd.__version__})
""")

md(r"""
## 2. Define the decision and estimand

Imagine a retailer that offers a coupon to some eligible customers. The outcome is measured over one fixed campaign period.

| Item | Definition |
|---|---|
| Unit | One independent eligible customer |
| Treatment $A=1$ | Assigned a coupon offer |
| Control $A=0$ | No coupon offer |
| Primary outcome $Y$ | Contribution profit per eligible customer |
| Target | Average treatment effect, $E[Y(1)-Y(0)]$ |
| Secondary outcomes | Conversion and gross sales |

Assignment and redemption are different. A customer who ignores an offer remains in the treated group. Nonbuyers stay in the denominator. This is an **intention-to-treat** question.

Profit is modeled as

$$\text{profit}=\text{margin}\times\text{gross sales}-\text{redeemed coupon cost}-\text{contact cost}\times A.$$

The simulation uses arbitrary currency units. It is not a forecast for a particular retailer. It excludes long-term retention, spillovers, returns, inventory constraints, and fixed overhead.
""")
code("""
rct = simulate_discount(n=5000, randomized=True, seed=SEED)
observed = rct.observed
display(observed.head())
print("Default pretreatment covariates:", FEATURES)
assert not set(rct.truth).intersection(observed.columns)
assert np.allclose(observed.profit,
    0.4*observed.gross_sales - 12*observed.purchased*observed.offered - 0.5*observed.offered)
""")

md(r"""
### The fundamental missing-data problem

For each real customer we observe $Y(A)$, not both $Y(1)$ and $Y(0)$. Simulation lets us keep an **oracle table** for evaluation, but that table must never enter the adjustment variables or policy training data.

There are two different oracle summaries: a realized finite-sample contrast `profit1-profit0`, and the mean conditional expected effect `tau_profit`. We will use the latter for the displayed synthetic reference. It averages expectations conditional on the simulated features and latent motivation. Neither quantity is observable in a real campaign.
""")
code("""
oracle = rct.truth
oracle_summary = pd.Series({
    "Sample mean expected profit effect": oracle.tau_profit.mean(),
    "Realized potential-outcome contrast": (oracle.profit1-oracle.profit0).mean(),
    "Expected conversion lift": oracle.tau_purchase.mean(),
    "Expected gross-sales lift": oracle.tau_gross_sales.mean(),
})
display(oracle_summary.to_frame("Simulation oracle"))
print("Observed profit agrees with the assigned potential outcome:",
      np.allclose(observed.profit, np.where(observed.offered, oracle.profit1, oracle.profit0)))
""")

md(r"""
### Choose adjustment variables from a causal story

In a targeted campaign, prior spending and customer characteristics may influence both assignment and future profit. They are candidates for adjustment. Purchase occurs after assignment and lies on the pathway to profit; adjusting for it would change the total-effect question. An unmeasured factor can confound an observational campaign even when measured covariates balance well.

The diagram below represents the targeted-assignment case. In a randomized experiment, the incoming arrows to assignment from X and U are removed. The software cannot infer these scientific relationships automatically.
""")
code("""
fig, ax = plt.subplots(figsize=(8, 3.8))
nodes = {"X: prior behavior": (0.15, 0.8), "U: unmeasured factor": (0.8, 0.8),
         "A: offer": (0.12, 0.2), "Purchase": (0.48, 0.2), "Y: profit": (0.84, 0.2)}
for label, pos in nodes.items():
    ax.text(*pos, label, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.5", fc="#e5f2ef", ec="#00867b"))
edges = [("X: prior behavior", "A: offer"), ("X: prior behavior", "Y: profit"),
         ("U: unmeasured factor", "A: offer"), ("U: unmeasured factor", "Y: profit"),
         ("A: offer", "Purchase"), ("Purchase", "Y: profit")]
for source, target in edges:
    ax.annotate("", xy=nodes[target], xytext=nodes[source],
                arrowprops=dict(arrowstyle="->", color="#637887", shrinkA=35, shrinkB=35))
ax.annotate("", xy=nodes["Y: profit"], xytext=nodes["A: offer"],
            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.4", color="#637887", shrinkA=25, shrinkB=25))
ax.text(0.48, -0.13, "direct contact cost", ha="center", fontsize=9,
        bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set(xlim=(-0.08, 1.08), ylim=(-0.2, 1.1)); ax.axis("off")
plt.show()
""")

md("""
## 3. Plan the experiment before reading outcomes

Choose the smallest effect that would matter for the business, not the effect you hope to find. The next calculations assume equal allocation, independent units, a fixed stopping horizon, and a two-sided 5% test. They do not account for clustering or attrition. Conversion lift is in **absolute probability points**: 0.03 means 20% to 23%, not a 3% relative increase.
""")
code("""
profit_plan = continuous_sample_size(std=20, minimum_effect=2, power=0.8)
conversion_plan = binary_sample_size(baseline_rate=0.20, absolute_lift=0.03, power=0.8)
display(pd.DataFrame([{"metric": "Profit", **profit_plan}, {"metric": "Conversion", **conversion_plan}]))
display(pd.Series(sample_ratio_mismatch(observed.offered, expected_treated=0.5)))
""")
md("""
The assignment-ratio check asks whether the allocation is consistent with the known design. It does **not** test whether the coupon works. Do not apply an expected 50/50 ratio to a campaign that was intentionally targeted. Repeated significance peeking and early stopping require sequential methods, which this lab does not implement.
""")

md(r"""
## 4. Derive the randomized mean-difference estimator

Under random assignment, the treatment and control groups are comparable in expectation. Estimate

$$\widehat{ATE}=\bar Y_1-\bar Y_0,\quad SE=\sqrt{s_1^2/n_1+s_0^2/n_0}.$$

The package uses a Welch t interval, allowing the arms to have different variances. We calculate the point estimate and SE directly, then check them against the library and SciPy. For small rare-event binary samples, this t/normal approximation is not a substitute for specialized exact or score intervals.
""")
code("""
rct_study = Study(observed, "offered", "profit", FEATURES, "customer_id")
y1, y0 = rct_study.y[rct_study.a == 1], rct_study.y[rct_study.a == 0]
manual_difference = y1.mean()-y0.mean()
manual_se = np.sqrt(y1.var(ddof=1)/len(y1)+y0.var(ddof=1)/len(y0))
rct_result = difference_in_means(rct_study)
assert np.isclose(manual_difference, rct_result.estimate)
assert np.isclose(manual_se, rct_result.standard_error)
scipy_test = stats.ttest_ind(y1, y0, equal_var=False)
assert np.isclose(scipy_test.pvalue, rct_result.p_value)
display(pd.Series(rct_result.to_dict()))
""")
code("""
metric_rows = []
for metric in ["purchased", "gross_sales", "net_revenue", "profit"]:
    result = difference_in_means(Study(observed, "offered", metric, FEATURES, "customer_id"))
    metric_rows.append({"metric": metric, "effect": result.estimate,
                        "ci_low": result.ci_low, "ci_high": result.ci_high})
display(pd.DataFrame(metric_rows))
""")
md("""
**Interpretation exercise:** which metric would you use for a decision to roll out the campaign? Conversion and sales can rise while profit falls. These are separate outcomes with different units. The secondary comparisons here are exploratory; no multiplicity correction is supplied.

A 95% interval does not mean a 95% probability that this fixed parameter lies inside this particular interval. Across repeated samples, a valid 95% procedure covers its target about 95% of the time under its assumptions. We will examine that repeated-sampling behavior later.
""")

md("""
## 5. Introduce targeting and observe confounding

Now the marketing team preferentially contacts customers based on prior behavior. Everything else about the outcome-generating process is the same for the same seed, but assignment is no longer random. A raw treated-versus-control comparison mixes treatment effect with selection.

`Study` makes the roles explicit and rejects missing values, invalid treatment coding, duplicate IDs, and overlapping roles. It does not automatically know whether a selected covariate was measured before the offer.
""")
code("""
targeted = simulate_discount(n=3000, randomized=False, seed=SEED)
study = Study(targeted.observed, "offered", "profit", FEATURES, "customer_id")
truth = float(targeted.truth.tau_profit.mean())
raw = difference_in_means(study)
print(f"Raw association: {raw.estimate:.3f}; simulated expected ATE: {truth:.3f}")
display(study.data.groupby("offered")[["prior_spend", "loyal", "price_sensitive", "profit"]].mean())
""")
code("""
try:
    Study(study.data, "offered", "profit", ["profit", "prior_spend"], "customer_id")
except ValueError as error:
    print("Expected validation error:", error)

# Notice: selecting 'purchased' would be structurally legal but causally inappropriate
# for the total offer effect. That choice requires domain reasoning, not schema checks.
""")

md(r"""
## 6. Outcome standardization: predict both worlds

Fit one regression in each arm:

$$m_a(X)=E[Y\mid A=a,X].$$

Predict each customer's outcome under treatment and under control, then average the contrasts:

$$\widehat{ATE}_{g}=\frac{1}{n}\sum_i[\hat m_1(X_i)-\hat m_0(X_i)].$$

The T-learner uses separate models, so covariate relationships can differ between arms. Numeric scaling and categorical encoding are fit inside each arm's training pipeline. This method needs correct outcome modeling and adequate support; predicting a counterfactual does not make it identified.
""")
code("""
outcome_models = fit_tlearner(study, learner="linear", seed=SEED)
mu0_full = outcome_models.zero.predict(study.x)
mu1_full = outcome_models.one.predict(study.x)
manual_g = np.mean(mu1_full-mu0_full)
g_result = g_computation(study, bootstrap=BOOTSTRAP, seed=SEED)
assert np.isclose(manual_g, g_result.estimate)
print(f"Standardized effect: {g_result.estimate:.3f}")
print(f"Percentile bootstrap interval: [{g_result.ci_low:.3f}, {g_result.ci_high:.3f}]")
""")

md("""
### Why bootstrap the fitting procedure?

Computing the SD of predicted effects alone ignores uncertainty in the fitted models. The package resamples complete rows, refits preprocessing and both regressions, then recomputes the contrast. Below is a small, visible version of that loop. Twenty draws illustrate the mechanism; they are not enough for a useful confidence interval. The reported estimate above uses 199 draws. A substantive analysis may need 999 or more for stable endpoints.
""")
code("""
rng = np.random.default_rng(SEED)
illustrative_draws = []
for _ in range(20):
    ix = rng.integers(0, study.n, study.n)
    # Bootstrap duplicates are intentional; do not assert uniqueness of original IDs here.
    resample = Study(study.data.iloc[ix], study.treatment, study.outcome, study.covariates)
    fitted = fit_tlearner(resample, learner="linear", seed=SEED)
    illustrative_draws.append(fitted.predict(resample.x).mean())
fig, ax = plt.subplots(figsize=(6, 2.8))
ax.hist(illustrative_draws, bins=8, color="#00867b", alpha=0.8)
ax.axvline(g_result.estimate, color="#173042", label="Original estimate")
ax.set(xlabel="Refitted standardized estimate", ylabel="Count", title="20 bootstrap draws: mechanism only")
ax.legend(); plt.show()
""")

md(r"""
## 7. Inverse-probability weighting: rebalance the comparison

The propensity score is $e(X)=Pr(A=1\mid X)$. It is an assignment probability, not the probability that the treatment works. Fit logistic regression using only pretreatment covariates, or use known design probabilities in a randomized trial.

We use normalized (Hájek) weights: treated weights $1/e(X)$ and control weights $1/[1-e(X)]$. The weighted arm means are normalized separately. Numerical clipping limits very large weights but can introduce bias; it does not create overlap where none exists.
""")
code("""
pm = propensity_model(study.x).fit(study.x, study.a)
raw_e = pm.predict_proba(study.x)[:, 1]
e = np.clip(raw_e, 0.02, 0.98)
w1 = 1/e[study.a == 1]
w0 = 1/(1-e[study.a == 0])
manual_ipw = np.average(study.y[study.a == 1], weights=w1) - np.average(study.y[study.a == 0], weights=w0)
ipw_result = ipw(study, bootstrap=BOOTSTRAP, seed=SEED)
assert np.isclose(manual_ipw, ipw_result.estimate)
print(f"Normalized IPW effect: {manual_ipw:.3f}")
print(f"Weighted ESS: treated={effective_sample_size(w1):.0f}, control={effective_sample_size(w0):.0f}")
display(pd.Series(overlap_summary(study.a, raw_e)))
""")
code("""
fig = overlap_plot(study.a, raw_e)
plt.show()
balance = balance_table(study, raw_e)
display(balance)
fig = balance_plot(balance)
plt.show()
""")
md(r"""
The effective sample size is $(\sum w)^2/\sum w^2$. A few heavily weighted people can dominate an apparent sample of thousands. The standardized mean difference uses a fixed unweighted pooled SD so the before/after comparison is interpretable. A 0.1 reference line is a diagnostic convention, not proof that all confounding has been removed.

The IPW interval comes from a pairs bootstrap that **refits the propensity model** on each resample. Treating estimated weights as fixed would omit a source of uncertainty. For known design probabilities, the row probabilities travel with the bootstrap rows.
""")

md(r"""
## 8. Cross-fitting: keep prediction separate from estimation rows

Flexible models can overfit their own training outcomes. Cross-fitting divides the data into folds, trains nuisance models on all other folds, and predicts the held-out fold. The preprocessing must also stay inside those training folds.

The following audit shows the row partitions. `fit_nuisances` performs the corresponding fits. This is different from fitting once on the whole dataset and merely assigning fold labels afterwards.
""")
code("""
splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
audit = []
for fold, (training, held_out) in enumerate(splitter.split(study.x, study.a)):
    assert not set(training).intersection(held_out)
    audit.append({"fold": fold, "training_rows": len(training), "held_out_rows": len(held_out),
                  "held_out_treated": int(study.a[held_out].sum())})
display(pd.DataFrame(audit))
pred = fit_nuisances(study, folds=5, seed=SEED)
assert np.isfinite(np.column_stack([pred.propensity, pred.mu0, pred.mu1])).all()
assert np.bincount(pred.fold).sum() == study.n
""")

md(r"""
## 9. Derive augmented inverse-probability weighting

For every held-out row, combine outcome predictions with weighted residual corrections:

$$\phi_i=\hat m_1(X_i)-\hat m_0(X_i)+\frac{A_i[Y_i-\hat m_1(X_i)]}{\hat e(X_i)}-\frac{(1-A_i)[Y_i-\hat m_0(X_i)]}{1-\hat e(X_i)}.$$

If both outcome regressions are correct, the residual terms have mean zero. If the propensity is correct, the weighted residuals correct outcome-model errors. This is the **double-robust score property**, under the causal identification assumptions. It is not permission to misspecify both models or omit confounders.

Average the scores to estimate the ATE. Estimate the standard error by the score SD divided by $\sqrt n$. Normal inference additionally needs adequate nuisance convergence and overlap. Cross-fitting helps with own-row overfitting; it does not guarantee these conditions. Persistent clipping can invalidate the correct-propensity route.
""")
code("""
e_oof = np.clip(pred.propensity, 0.02, 0.98)
manual_scores = (pred.mu1-pred.mu0 + study.a*(study.y-pred.mu1)/e_oof
                 - (1-study.a)*(study.y-pred.mu0)/(1-e_oof))
package_scores = aipw_scores(study.y, study.a, pred.propensity, pred.mu0, pred.mu1)
assert np.allclose(manual_scores, package_scores)
aipw_result = aipw(study, folds=5, seed=SEED)
assert np.isclose(aipw_result.estimate, manual_scores.mean())
assert np.isclose(aipw_result.standard_error, manual_scores.std(ddof=1)/np.sqrt(study.n))
display(pd.Series({"AIPW": aipw_result.estimate, "SE": aipw_result.standard_error,
                  "95% low": aipw_result.ci_low, "95% high": aipw_result.ci_high,
                  "Simulation oracle": truth}))
""")

md("""
### Compare methods on the same target

The outcome models in this example are intentionally simple. The propensity model includes log prior spending because that is the functional form used for targeting in the simulation. With latent selection, integrating a logistic assignment model over the hidden factor generally changes its functional form. Even perfect fits to the observed-data law can leave causal bias. The raw contrast is labeled an association for the targeted campaign.
""")
code("""
results = [raw, g_result, ipw_result, aipw_result]
display(pd.DataFrame([{k: r.to_dict()[k] for k in ["method", "estimate", "standard_error", "ci_low", "ci_high"]} for r in results]))
fig = effect_plot(results, truth=truth)
fig.savefig(OUTPUT / "discount_comparison.png", bbox_inches="tight")
plt.show()
""")

md("""
## 10. Deliberately break assumptions

First change the clipping threshold. Then introduce a hidden factor that affects both targeting and purchasing. Finally concentrate assignment so some customer profiles almost never receive one of the treatments. These are design failures or sensitivity choices, not software exceptions to be hidden.

We should expect instability and bias. The goal is to learn when the estimator can be trusted, not to make every example report a successful causal recovery.
""")
code("""
clipping_rows = []
for clip in [0.005, 0.02, 0.05, 0.10]:
    r = aipw(study, seed=SEED, clip=clip)
    clipping_rows.append({"clip": clip, "effect": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                          "clipped_fraction": r.details["overlap"]["clipped_fraction"]})
display(pd.DataFrame(clipping_rows))
""")
code("""
failures = []
for label, settings in [
    ("Measured confounding", {}),
    ("Hidden confounding", {"hidden_confounding": 2.0}),
    ("Poor overlap", {"overlap_strength": 3.0}),
]:
    simulation = simulate_discount(n=5000, seed=SEED, **settings)
    sample = Study(simulation.observed, "offered", "profit", FEATURES, "customer_id")
    estimate = aipw(sample, seed=SEED)
    failures.append({"scenario": label, "estimated_ATE": estimate.estimate,
                     "oracle_ATE": simulation.truth.tau_profit.mean(),
                     "clipped": estimate.details["overlap"]["clipped_fraction"],
                     "treated_ESS": estimate.details["overlap"]["ess_treated"]})
display(pd.DataFrame(failures))
""")

md("""
### A transparent hypothetical bias calculation

Suppose an omitted variable still differs between the groups after adjustment, and has an additive effect on profit. A simple hypothetical bias is `residual imbalance × outcome effect`. The next table shifts the AIPW estimate and interval by that assumed amount.

This is a what-if calculation, **not an estimated correction or formal robustness guarantee**. The unmeasured variable and its relationship to the outcome are not identified by this table.
""")
code("""
display(bias_sensitivity(aipw_result, imbalances=[-0.2, 0, 0.2], outcome_effects=[0, 5, 10]))
""")

md("""
## 11. Repeat experiments instead of trusting one seed

Compare bias, root mean squared error, and interval coverage over independently generated datasets. Each repetition is one new sample. The table uses only 20 repetitions for an interactive walkthrough; the delivered benchmark report uses 30, and a serious calibration study should use many more.

Coverage Monte Carlo error is itself nonzero. A small empirical result of 100% coverage is not evidence that the true coverage is exactly 100%. Here coverage compares each interval with one population profit ATE, integrated over the customer distribution by quadrature. The raw file also saves the expected effect for the generated customers and their realized paired effect. A companion notebook uses an analytic ATE across 300 repetitions per scenario.
""")
code("""
mc_raw, mc_summary = benchmark(repetitions=20, n=1000, seed=200)
display(mc_summary.round(3))
mc_raw.to_csv(OUTPUT / "monte_carlo_raw.csv", index=False)
mc_summary.to_csv(OUTPUT / "monte_carlo_summary.csv", index=False)
assert len(mc_raw) == 4*20*2
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for method, group in mc_summary.groupby("method", sort=False):
    axes[0].plot(group.scenario, group.bias, marker="o", label=method)
    axes[1].plot(group.scenario, group.coverage, marker="o", label=method)
axes[0].axhline(0, color="gray", ls=":"); axes[0].set_ylabel("Bias in profit units")
axes[1].axhline(0.95, color="gray", ls=":"); axes[1].set(ylabel="Empirical interval coverage", ylim=(0, 1.05))
for ax in axes:
    ax.tick_params(axis="x", rotation=30)
axes[0].legend(fontsize=8)
fig.tight_layout(); plt.show()
""")

md("""
## 12. Heterogeneity: who might benefit?

A negative average effect can hide a subgroup with positive effects. A T-learner predicts two conditional mean outcomes and takes their difference. These predictions are estimates of conditional averages, not known individual treatment effects.

Use the randomized campaign for this example and split customers **before fitting**. The training data determine the model and threshold. The held-out outcomes are reserved for evaluation. If you tune the model, use an additional validation split; do not repeatedly optimize against the test results below.
""")
code("""
training_ids, test_ids = train_test_split(np.arange(rct_study.n), test_size=0.4,
                                         stratify=rct_study.a, random_state=SEED)
train, test = rct_study.subset(training_ids), rct_study.subset(test_ids)
assert not set(train.data.customer_id).intersection(test.data.customer_id)
policy = fit_policy(train, max_fraction=0.3, learner="forest", seed=SEED)
score = policy.scores(test.x)
decisions = policy.decisions(test.x)
print(f"Training threshold: {policy.threshold:.3f}")
print(f"Held-out selection rate: {decisions.mean():.1%}")
display(pd.DataFrame({"price_sensitive": test.data.price_sensitive,
                      "predicted_effect": score, "selected": decisions})
        .groupby("price_sensitive").mean())
""")

md(r"""
### Evaluate incremental policy value on held-out outcomes

For a fixed treatment rule $\pi(X)$, estimate incremental outcome versus treating nobody using the mean of $\pi(X)\phi_i$, with nuisance models trained only on training data. Because this example is randomized, use its known assignment probability of 0.5.

Profit already includes coupon and contact costs, so we do **not** subtract them again. `additional_cost` is available only for genuinely additional costs not yet represented in the outcome.

The capacity parameter calibrates a training-population threshold. It is not a hard budget on a new batch; population shifts and ties can change the selection rate. The interval is conditional on the trained policy. The all/none alternatives are prespecified comparisons, not a license to select and claim the best noisy result on the same holdout.
""")
code("""
policy_results = [evaluate_policy(policy, test, known_propensity=0.5, strategy=s)
                  for s in ["none", "all", "learned"]]
display(pd.DataFrame([{"policy": r.method, "incremental_profit": r.estimate,
                      "ci_low": r.ci_low, "ci_high": r.ci_high,
                      "selected_rate": r.details["selection_rate"]} for r in policy_results]))
fig = effect_plot(policy_results)
plt.show()
""")
code("""
# Oracle scoring is evaluation-only; no oracle value selected the policy.
test_oracle = rct.truth.iloc[test_ids]
print("Oracle expected incremental profit for frozen learned policy:",
      np.mean(decisions*test_oracle.tau_profit.to_numpy()))
try:
    evaluate_policy(policy, train, known_propensity=0.5)
except ValueError as error:
    print("Expected leakage guard:", error)
""")
md("""
**Read the interval, not just its sign.** A positive estimated policy value with an interval crossing zero is uncertain. A sensible next step may be a new randomized evaluation of the frozen policy with adequate sample size. This lab does not automatically recommend deployment.
""")

md("""
## 13. Real-world case: job-training participation and earnings

We now load actual historical observations. The bundled MatchIt/Rdatasets Lalonde sample combines 185 treated National Supported Work participants with 429 **nonexperimental** PSID controls. The outcome is 1978 earnings in historical US dollars. Covariates include prior earnings and recorded demographic attributes.

This is not the randomized NSW treated/control sample. Its exact ATE is unknown. Do not treat a published experimental effect from a different population as the ground-truth ATE here. The point is to inspect model dependence, overlap, and extrapolation, not to manufacture a definitive program evaluation.

The data loader checks the SHA-256 and sample counts. Source terms and citations accompany the project. The guided targeting example is intentionally not applied to individuals in this benchmark.
""")
code("""
real_study, provenance = load_lalonde()
display(pd.Series(provenance))
display(real_study.data.head())
display(real_study.data.groupby("treat")[["age", "educ", "re74", "re75", "re78"]].mean())
assert real_study.n == 614 and real_study.a.sum() == 185
""")
code("""
real_analysis = compare_methods(real_study, bootstrap=BOOTSTRAP, seed=SEED)
display(real_analysis.table())
fig = effect_plot(real_analysis.estimates)  # No invented oracle line for real data.
plt.show()
fig = overlap_plot(real_study.a, real_analysis.propensity)
plt.show()
display(pd.Series(real_analysis.overlap))
display(real_analysis.balance)
""")
md("""
**Review before interpretation:** Are the comparison groups supported in similar covariate regions? Do a few observations receive large weights? Do the methods disagree? Could the reasons people joined the program be unrecorded? Does the ATE over this combined sample answer the policy question?

Trimming, matching, or changing the target to ATT may be useful in a different analysis, but each requires an explicit new design and target population. This library does not silently make those changes.
""")

md(r"""
## 14. Difference in differences: exploit changes over time

Suppose some independent stores adopt a program at the same date while others never adopt it. The treated stores may start from a different level. DiD compares changes:

$$\widehat{ATT}=(\bar Y_{T,post}-\bar Y_{T,pre})-(\bar Y_{C,post}-\bar Y_{C,pre}).$$

The key assumption is **parallel untreated trends**, not equal baseline levels. We also need no anticipation, no spillovers, stable composition, and an appropriate assignment unit. The implementation collapses repeated measurements to one change per unit, so six rows per store do not count as six independent stores. It supports balanced panels and a common intervention date only.
""")
code("""
panel = simulate_panel(n_units=500, effect=4, seed=SEED)
did = difference_in_differences(panel, intervention_time=3)
placebo = pretrend_placebo(panel, intervention_time=3)
display(pd.DataFrame([{"method": r.method, "estimate": r.estimate, "ci_low": r.ci_low,
                      "ci_high": r.ci_high, "independent_units": r.n} for r in [did, placebo]]))
means = panel.groupby(["time", "group"]).outcome.mean().unstack()
ax = means.plot(marker="o", figsize=(7, 3.5))
ax.axvline(2.5, color="gray", ls="--"); ax.set(xlabel="Period", ylabel="Mean outcome")
plt.show()
assert did.n == panel.unit.nunique()
""")
code("""
bad_panel = simulate_panel(n_units=500, effect=4, differential_trend=1.0, seed=SEED)
bad_did = difference_in_differences(bad_panel)
bad_placebo = pretrend_placebo(bad_panel)
display(pd.DataFrame({"scenario": ["Parallel trends", "Differential trend"],
                      "DiD": [did.estimate, bad_did.estimate],
                      "pretrend_placebo": [placebo.estimate, bad_placebo.estimate],
                      "true_effect": [4, 4]}))
# Average post time is 4, average pre time is 1: the added differential trend biases DiD by 3.
assert np.isclose(bad_did.estimate-did.estimate, 3)
""")
md("""
A significant pretrend placebo is a warning, but a nonsignificant one does not prove parallel trends: there may be too little data to detect a problem. Staggered adoption and treatment-effect dynamics require more careful estimators than the common-adoption example implemented here.
""")

md(r"""
## 15. Regression discontinuity: exploit an assignment cutoff

Suppose eligibility changes sharply at a score threshold. If both potential-outcome means are continuous around the threshold and customers cannot precisely manipulate assignment, compare nearby observations on either side.

The estimator fits separate local linear slopes with triangular kernel weights inside a prespecified bandwidth. It estimates a **local effect at the cutoff**, not a population ATE. The HC3 interval accounts for heteroskedasticity in the local fit but is not robust bias-corrected inference; bandwidth bias remains a limitation.
""")
code("""
cutoff_data = simulate_rdd(n=3000, effect=5, seed=SEED)
rdd_rows = []
for bandwidth in [0.15, 0.3, 0.5]:
    r = regression_discontinuity(cutoff_data, bandwidth=bandwidth, treatment="treatment")
    rdd_rows.append({"bandwidth": bandwidth, "effect": r.estimate, "ci_low": r.ci_low,
                     "ci_high": r.ci_high, "local_n": r.n})
display(pd.DataFrame(rdd_rows))
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.scatter(cutoff_data.score, cutoff_data.outcome, s=4, alpha=0.15, color="#00867b")
bins = pd.cut(cutoff_data.score, np.linspace(-1, 1, 41))
binned = cutoff_data.groupby(bins, observed=True)[["score", "outcome"]].mean()
ax.scatter(binned.score, binned.outcome, color="#173042", s=20)
ax.axvline(0, color="#e68a37", ls="--")
ax.set(xlabel="Assignment score", ylabel="Outcome", title="Sharp assignment discontinuity")
plt.show()
""")
md("""
Inspect the running-variable measurement process, possible manipulation, and other interventions at the cutoff. The lab does not implement a density test, fuzzy RDD, automated bandwidth selection, or robust bias correction. A wider bandwidth gives more data but can worsen approximation bias; a narrow one can be noisy.
""")

md("""
## 16. Export reviewable results through the shared workflow

The command line and dashboard call the same workflow. Each exported analysis records the column roles, seed, fold count, clipping setting, bootstrap count, and a hash of selected data. The self-contained HTML embeds its figures and works offline. The propensity diagnostics here use out-of-fold predictions; the IPW point estimator itself uses a full-sample propensity fit, as labeled in the report.
""")
code("""
analysis = compare_methods(study, bootstrap=BOOTSTRAP, seed=SEED)
assert np.isclose(analysis.estimates[-1].estimate, aipw_result.estimate)
analysis.metadata["simulation"] = targeted.config
analysis.metadata["simulation_oracle_ate"] = truth
analysis.metadata["reference_quantities"] = discount_references(targeted, "profit")
analysis.metadata["population"] = "Simulated eligible customers in one campaign period"
exported = export_analysis(analysis, study, OUTPUT / "discount", title="Discount effectiveness: targeted campaign", truth=truth)
real_analysis.metadata["provenance"] = provenance
real_analysis.metadata["population"] = "Combined NSW treated and nonexperimental PSID comparison sample"
export_analysis(real_analysis, real_study, OUTPUT / "lalonde", title="Job training: observational NSW/PSID comparison")
display(pd.DataFrame({"file": [p.name for p in sorted(exported.iterdir())],
                      "bytes": [p.stat().st_size for p in sorted(exported.iterdir())]}))
print("Reports written to outputs/notebook/discount and outputs/notebook/lalonde.")
""")

md("""
## 17. Turn the analysis into a decision brief

Write a short answer to each question before acting on results:

1. What population and treatment contrast does the estimate describe?
2. Is the outcome incremental contribution profit, revenue, or conversion? Are all eligible units included?
3. Which design identifies the effect, and which assumptions remain untestable?
4. Are support, balance, and effective sample sizes adequate for this target?
5. Is the interval precise enough relative to the smallest worthwhile effect?
6. Were subgroup or policy choices prespecified, validated separately, or chosen after viewing evaluation results?
7. What new randomized evidence would resolve the main uncertainty?

**Exercises to extend the project:** change the discount cost; remove an observed confounder; replace linear outcomes with the forest option; compare several seeds; plan an appropriately sized frozen-policy experiment; introduce a differential pretrend; vary an RDD bandwidth. Keep hypothetical changes separate from the saved baseline results.

The lab does not implement instrumental variables, cluster-robust cross-sectional inference, sequential stopping, multiple-testing correction, missing-data imputation, continuous/multi-arm treatment, matching/ATT, staggered DiD, fuzzy RDD, or automated causal discovery. See `docs/METHODS.md` for formulas. Continue with `Decisions_and_Identification.ipynb` for the randomized retail case, controlled simulation, and hard-capacity policy.
""")

md("""
## References

- Hernán and Robins, *Causal Inference: What If*: https://miguelhernan.org/whatifbook
- DoubleML score functions and cross-fitting: https://docs.doubleml.org/stable/guide/scores.html and https://docs.doubleml.org/stable/guide/resampling.html
- MatchIt Lalonde data: https://kosukeimai.github.io/MatchIt/reference/lalonde.html
- Callaway and Sant'Anna on DiD designs: https://bcallaway11.github.io/did/articles/multi-period-did.html
- rdrobust for more advanced RDD inference: https://github.com/rdpackages/rdrobust

The package implementation and explanatory examples are original. Bundled real-data provenance and source terms are recorded alongside the CSV; all campaign and rollout data are explicitly synthetic.
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata.update(kernelspec={"display_name": "Python 3", "language": "python", "name": "python3"},
                         language_info={"name": "python", "version": "3.12"},
                         causal_inference_lab={"version": "1.1.0", "seed": 42})
path = ROOT / "notebooks/Build_Causal_Inference_Lab_Step_by_Step.ipynb"
nbf.write(notebook, path)
print(f"Created {len(cells)} cells ({sum(c.cell_type == 'code' for c in cells)} code): {path}")
