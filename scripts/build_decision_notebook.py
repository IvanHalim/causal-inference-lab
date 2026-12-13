"""Build the worked decision lab. Execute with scripts/execute_notebook.py."""
from pathlib import Path
from textwrap import dedent
import nbformat as nb

cells = []


def add(kind, source):
    create = nb.v4.new_code_cell if kind == "code" else nb.v4.new_markdown_cell
    cell = create(dedent(source).strip())
    cell.id = f"decision-{len(cells):02d}"
    cells.append(cell)


add("md", r"""
# Decisions and identification

Three questions guide this lab. What contrast does the design identify? What changes if a model is wrong? Which decision earns incremental contribution after costs? Work through the short calculations before inspecting the simulation and two retail examples. The primary walkthrough derives each estimator and shows the fitting code.
""")
add("code", """
from pathlib import Path
import numpy as np
import json
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from scipy import stats
from causal_inference_lab import simulate_discount, simulate_panel, difference_in_differences, pretrend_placebo
from causal_inference_lab.estimators import aipw_scores
from causal_inference_lab.calibration import SCENARIOS, observed_g_formula, calibration_study
from causal_inference_lab.campaign import campaign_policy_report
from causal_inference_lab.datasets import load_lalonde
from causal_inference_lab.workflow import compare_methods
from causal_inference_lab.hillstrom import load_email_moments, email_effects, contribution_scenario
from causal_inference_lab.quasi import did_trend_sensitivity
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/causal_inference_lab').is_dir())
""")
add("md", r"""
## 1. Reconstruct an eight-customer experiment

Four customers in each of two pretreatment strata have potential outcomes $(2,4)$ or $(10,11)$. Within strata the treatment fractions are exactly $1/4$ and $3/4$. The target gives every eligible customer equal weight, so the ATE is $(2+1)/2=1.5$. The treated population instead contains three high-baseline customers and one low-baseline customer, so its ATT is $(2+3)/4=1.25$.

**Exercise.** Compute the raw contrast, both weighted means and one augmented score by hand. For the low-stratum treated customer use working outcome predictions $(1,3)$. Their contribution to the augmented difference is $3-1+(4-3)/0.25=6$. Why can a valid score exceed both stratum effects?
""")
add("code", """
x = np.repeat([0,1], 4)
a = np.array([1,0,0,0,1,1,1,0])
e = np.where(x == 0, .25, .75)
y0, y1 = np.where(x == 0, 2, 10), np.where(x == 0, 4, 11)
y = np.where(a, y1, y0)
m0, m1 = np.where(x == 0, 1, 7), np.where(x == 0, 3, 8)
w = np.where(a, 1/e, 1/(1-e))
res1, res0 = a*(y-m1)/e, (1-a)*(y-m0)/(1-e)
score = aipw_scores(y, a, e, m0, m1, clip=0)
display(pd.DataFrame(dict(x=x, a=a, y0=y0, y1=y1, observed=y, e=e, weight=w,
                          model=m1-m0, treated_residual=res1, control_residual=res0, score=score)))
weighted = [np.average(y[a == k], weights=w[a == k]) for k in (0,1)]
display(pd.Series(dict(raw=y[a == 1].mean()-y[a == 0].mean(), control_weighted=weighted[0],
                       treated_weighted=weighted[1], AIPW=score.mean(), ATT=(y1-y0)[a == 1].mean())))
assert np.allclose([weighted[0], weighted[1], score.mean(), score[0]], [6, 7.5, 1.5, 6])
""")
add("md", r"""
Normalizing by the sum of the weights in each arm yields the Hájek contrast. Multiplying all treated weights by $P(A=1)$ and all control weights by $P(A=0)$ cancels in those ratios. Clipping each customer's weight generally changes the ratios. AIPW adds signed residual corrections, whose average recovers the target in this enumerated design.

To see double robustness, let $m_a,e$ be the observed-law regression and propensity, and $g_a,q$ their working approximations. Conditional on $X$, substituting $E[AY\mid X]=e m_1$ and $E[(1-A)Y\mid X]=(1-e)m_0$ gives

$$E[\phi(g,q)\mid X]-(m_1-m_0)=(q-e)\left[\frac{g_1-m_1}{q}+\frac{g_0-m_0}{1-q}\right].$$

Either accurate component removes the product bias in the population equation. Small denominators magnify remaining errors. A confidence interval based on the score SD needs further rate and overlap conditions. The conversion from this statistical contrast to a causal effect uses the study design.

## 2. When prediction and adjustment mislead

Predicting a purchase after an offer ranks customers by $P(B(1)=1\mid X)$. Campaign decisions depend on the change from the baseline and the cost of subsidizing buyers who would have purchased anyway. At margin 40%, a 100-unit basket, a coupon of 12 and contact cost of 0.50, compute the difference in profit for each type below.
""")
add("code", """
buyers = pd.DataFrame(dict(customer=["regular", "persuadable", "small basket"], p0=[.85,.1,.1],
                           p1=[.90,.30,.40], basket=[100,100,35]))
buyers["purchase_lift"] = buyers.p1-buyers.p0
buyers["profit_lift"] = .4*buyers.basket*buyers.purchase_lift-12*buyers.p1-.5
display(buyers)
assert buyers.loc[buyers.profit_lift.idxmax(),"customer"] == "persuadable"
""")
add("md", r"""
The regular has the highest purchase probability. The small-basket customer has the largest conversion response. Only the persuadable type has positive incremental profit.

A second trap appears even under randomization. Suppose latent intent $U$ and assignment $A$ are independent fair coins, a visit occurs if either is present, and $Y=U$. The diagram is `A → visit ← U → Y`. Inside the visitors, every control has high intent, but only half of treated customers do. Conditioning on the collider creates a spurious difference. In the discount example, purchase also mediates some of the effect on profit.
""")
add("code", """
people = pd.DataFrame([(a,u) for a in (0,1) for u in (0,1)], columns=["a","u"])
people["visit"] = people.a | people.u
display(people)
def difference(d):
    return d.loc[d.a == 1,"u"].mean()-d.loc[d.a == 0,"u"].mean()
assert (difference(people), difference(people.query("visit == 1"))) == (0, -.5)
print("Full sample and visitors-only contrasts", difference(people), difference(people.query("visit == 1")))
""")
add("md", r"""
## 3. Inspect actual repeated-sampling behavior

The controlled experiment draws $X\sim U[-1,1]$ and two potential outcomes with independent mean-zero noise. Their conditional mean difference is $1+hX$, hence the population ATE is exactly 1. Arm-specific linear outcome regressions and a logistic propensity model use only $X$. The nonlinear designs insert $3X^2-1$ into the outcome, the assignment logit, or both. Its mean is zero, but its omission can create systematic adjustment error. The hidden design includes a common unobserved normal cause of assignment and outcome.

Run the small profile to inspect individual draws. Then examine the separately executed 300-replication profile. Each replication receives a new sample and independent noise. Comparisons across scenarios share seeds, so comparisons of scenario means are paired.
""")
add("code", """
draws, quick = calibration_study("smoke")
display(draws.query("method == 'AIPW'").head()[["seed","truth","sample_expected","sample_realized","estimate","ci_low","ci_high"]])
study_results = pd.read_csv(root/"reports/calibration/study/summary.csv").query("method == 'AIPW'")
display(study_results[["scenario","failures","bias","bias_mcse","rmse","mean_width","coverage","coverage_low","coverage_high"]].round(3))
fig, ax = plt.subplots(figsize=(7,4))
for i, row in enumerate(study_results.itertuples()):
    ax.plot([row.coverage_low,row.coverage_high], [i,i], color="#247769", lw=2)
    ax.plot(row.coverage, i, "o", color="#193b4b")
ax.axvline(.95, ls="--", color="gray")
ax.set(yticks=range(len(study_results)), yticklabels=study_results.scenario,
       xlabel="Coverage of population ATE, with 95% Wilson Monte Carlo intervals", xlim=(-.02,1.02))
fig.tight_layout()
plt.show()
""")
add("md", r"""
**Exercise.** Could fitting the exact observed-data regressions recover the causal effect in the hidden design? Use Bayes' rule: $E[U\mid A=1,x]=E[Ue(x,U)\mid x]/E[e(x,U)\mid x]$. For controls, use $1-e(x,U)$. The difference of those latent means survives standardization even with infinite data.
""")
add("code", """
observable = pd.DataFrame([dict(scenario=s.name, observed_contrast=observed_g_formula(s), causal_ate=1.) for s in SCENARIOS])
display(observable)
assert np.allclose(observable.query("scenario != 'hidden_confounding'").observed_contrast, 1)
assert observable.iloc[-1].observed_contrast > 2
""")
add("md", """
## 4. Decide which population the observational data support

The Lalonde comparison asks about 1978 earnings under participation versus no participation in the combined NSW/PSID sample. Use recorded pretreatment earnings and demographics. Inspect the number of people supplying each comparison, then the share of weight carried by the heaviest 1% in each arm. ATE identification still requires exchangeability, consistency and overlap. An unknown participation motive can survive good balance on the recorded variables.
""")
add("code", """
real, source = load_lalonde()
fit = compare_methods(real, bootstrap=99, seed=42)
display(pd.DataFrame(fit.overlap["support_counts"]))
display(pd.DataFrame(fit.overlap["arms"]).T)
display(fit.balance)
display(fit.sensitivity.query("cutoff == 0.1"))
e = fit.propensity
display(real.data.assign(region=np.where(e < .1,"low e", np.where(e > .9,"high e","middle")))
        .groupby("region")[["age","educ","re74","re75"]].mean())
""")
add("md", """
**Worked interpretation.** In the clip row, all 614 people still contribute, but extreme residuals receive smaller weights. In the trim row, each arm loses the count shown by comparing retained counts with the originals (185 treated, 429 controls). The fitted support region is itself estimated. If the restricted target is substantively acceptable, define the population before a confirmatory analysis and address uncertainty in its selection. Neither method supplies the missing counterfactuals for unsupported customer profiles.

## 5. Compare decisions under a real operating constraint

The simulated randomized campaign values each offer in contribution units. Fit a T-learner on 50%, choose among five training-score thresholds using validation value on 20%, and freeze the choice before scoring the last 30%. Select the smaller-reach candidate when validation values tie. The separate capacity rule ranks positive predicted profit in arrival batches of 25, with at most seven contacts per batch at a 30% limit. The fixed price-sensitive rule requires only a baseline flag.
""")
add("code", """
sim = simulate_discount(5000, randomized=True, seed=42)
record = campaign_policy_report(sim)
display(pd.DataFrame(record["threshold_candidates"]))
values = pd.DataFrame([dict(policy=r["method"], value=r["estimate"], low=r["ci_low"], high=r["ci_high"],
                            selected=r["details"]["selected"]) for r in record["estimates"]])
display(values.merge(pd.DataFrame(record["simulation_only"]["policy_values"]), on="policy"))
display(pd.Series(record["paired_learned_minus_predefined"])[["estimate","ci_low","ci_high"]])
display(pd.Series(record["simulation_only"]["offer_to_everyone_sample_reference"]))
""")
add("md", r"""
For a rule $d$, the per-customer incremental score is $d(X)\phi$, using held-out $Y,A$ and predictions fit on the training split. The denominator includes customers receiving no offer. Subtracting the two rules' scores for each customer preserves their covariance when computing the paired comparison. Since one customer's capacity decision depends on peers, aggregate scores within each independent batch before estimating the SE. These intervals condition on learning and threshold selection. Selecting a winner on the final table would require another independent test.

**Exercise.** What information may the simulated oracle use? It ranks conditional expected profit given the same recorded baseline features. Numerical integration averages out the hidden motivation. Its capped version obeys the same slots and arrival order. Regret compares expected values on this test mix. Actual historical studies cannot reveal this oracle.

## 6. Price a randomized retail result

Kevin Hillstrom's 2008 experiment assigned recent buyers to one of three email arms with equal probability. Use the men's merchandise email and no-email arms. The 42,613 assigned customers include every nonbuyer. The primary outcome is dollars spent per person in the next two weeks. The assignment probability within this comparison is one half. Visits and purchases occur after assignment. The women's merchandise email arm is excluded by design. [Original experiment](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)

The six bundled arm-by-new-customer cells contain sizes, sums, and sums of squares from all 64,000 rows. Recombine them to reconstruct each sample mean and variance using $s_a^2=(\sum y^2-(\sum y)^2/n_a)/(n_a-1)$. Customer-level independence and no interference support the Welch approximation. Inspect the separate raw-row AIPW result and its baseline balance after using the acquisition script.
""")
add("code", """
moments, metadata = load_email_moments()
effects = email_effects(moments)
display(effects.query("population == 'all'"))
display(effects.query("outcome == 'spend'"))
pooled = moments.groupby("segment").sum(numeric_only=True)
for arm in ["Mens E-Mail","No E-Mail"]:
    r = pooled.loc[arm]
    print(arm, "customers", int(r.n), "sample SD of spend", np.sqrt((r.spend_sumsq-r.spend_sum**2/r.n)/(r.n-1)))
display(pd.DataFrame([contribution_scenario(effects, contact_cost=c) for c in (0.1,0.3,0.5)]))
""")
add("md", """
At a fixed 40% contribution margin, break-even contact cost equals 0.4 times incremental spend. Compare the scenarios against the interval as well as the point estimate. Margin and contact expense are business inputs. Historic spending is observed, historic net profit is unknown. The subgroup estimates for new and existing customers are exploratory. Comparing their pointwise interval endpoints does not test heterogeneity.
""")
add("code", """
# Independent strata allow an approximate SE for a prespecified interaction contrast.
sub = effects.query("outcome == 'spend'").set_index("population")
gap = sub.loc["new","estimate"]-sub.loc["existing","estimate"]
se = np.hypot(sub.loc["new","standard_error"], sub.loc["existing","standard_error"])
print("New-minus-existing difference in email effects", gap, "95% interval", gap + np.array([-1,1])*stats.norm.ppf(.975)*se)
""")
add("md", """
### Would targeting improve this email campaign?

Read the separately executed individual-row replay below. Its outcome is 40% of each customer's observed spend minus $0.10 for assignment to email. The predefined rule uses baseline new-customer status. The original randomization supplies the value estimator's probability. Model fitting, threshold selection and final evaluation use distinct customers. The six aggregate cells suffice for the primary ITT. Recreating these policy estimates requires the acquisition script and the individual records.
""")
add("code", """
replay = json.loads((root/"reports/hillstrom/row_analysis.json").read_text())["held_out_policy_scenario"]
display(pd.Series(replay["design"])[["n_train","n_validation","n_test","batch_size","capacity"]])
display(pd.DataFrame([dict(policy=r["method"], reach=r["details"]["selection_rate"], value=r["estimate"],
                           ci_low=r["ci_low"], ci_high=r["ci_high"]) for r in replay["estimates"]]))
paired = replay["paired_learned_minus_predefined"]
print("Learned minus new-customer rule", paired["estimate"], (paired["ci_low"], paired["ci_high"]))
assert paired["ci_low"] < 0 < paired["ci_high"]
""")
add("md", """
The pointwise interval for emailing everybody is positive under these cost assumptions. The paired difference between the learned and new-customer rules spans zero. Emailing everybody also exceeds the cap. A capacity-constrained rollout needs to compare feasible rules, with cost inputs and eligibility fixed before a prospective test. The original experiment supplies no oracle for reporting regret.

## 7. A placebo can miss a future trend break

Suppose adopting stores also experience an unrelated shock beginning on the adoption date. The change in the last two pretreatment periods remains exactly the same. An explicit sensitivity model can instead ask how much *assumed* differential untreated drift would explain the post-period contrast.
""")
add("code", """
panel = simulate_panel(effect=4, seed=42)
shock = panel.copy()
shock["outcome"] += 2*shock.group*shock.post
assert np.isclose(pretrend_placebo(shock).estimate, pretrend_placebo(panel).estimate)
assert np.isclose(difference_in_differences(shock).estimate-difference_in_differences(panel).estimate, 2)
display(did_trend_sensitivity(panel, [-.5,0,.5,1,1.5]))
""")
add("md", r"""
The trend scenarios assume a linear slope gap $\delta$ throughout the observation window. The bias is $\delta(\bar t_{post}-\bar t_{pre})=3\delta$ in this panel. Intervals shift conditional on that sensitivity parameter. The constructed one-time shock illustrates another departure, which requires its own substantive assumption. A decision brief should name the departure it considers credible, the claim that survives it, and the design that would resolve the uncertainty.
""")

book = nb.v4.new_notebook(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3")))
file = Path(__file__).resolve().parents[1]/"notebooks/Decisions_and_Identification.ipynb"
nb.write(book, file)
