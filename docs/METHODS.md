# Methods and interpretation

## Identification first

Let A be binary assignment, X pretreatment covariates, and Y(a) potential outcomes. The ATE is E[Y(1) − Y(0)]. Observed Y is Y(A). For the observational ATE, require consistency, no interference, conditional exchangeability given X, and positivity. The code checks data structure and statistical support; it cannot verify exchangeability from observational data alone.

Offering a discount and redeeming a discount are different treatments. The demonstration estimates the intention-to-treat effect of **offering** it. Conditioning on purchase or redemption changes the question and can introduce selection bias.

## Mean difference

The unadjusted contrast is mean(Y | A=1) − mean(Y | A=0). Constant-probability randomization identifies the ATE from this contrast. When randomization probabilities vary with prognostic X, the arms can have different covariate mixtures. Use the design probabilities or standardize to a common population. The standard error is sqrt(s1²/n1 + s0²/n0); degrees of freedom and intervals use Welch–Satterthwaite. Zero-variance samples receive zero-width intervals; this is a description of the sample-based estimator, not proof that the population has no uncertainty. For rare binary outcomes and small samples, this normal/t approximation is inadequate; specialized exact or score methods are not implemented.

## Outcome standardization (g-computation)

Fit separate models m0(X) and m1(X) in the observed arms, then average m1(Xi) − m0(Xi) across all eligible units. Default models are linear regressions with scaled numeric variables and one-hot categorical variables; a random-forest option is available. This targets the population ATE under a correct outcome model and the identifying assumptions. Predicting both outcomes far outside an arm's support is extrapolation.

Uncertainty uses an IID **pairs bootstrap**: resample complete rows, refit preprocessing and both outcome models, recompute the standardized contrast on that resampled population. The reported interval is the percentile interval and the SE is the SD of bootstrap estimates. No bootstrap p-value is fabricated: a blank, dash, or NaN in that table column means intentionally unavailable, not a failed fit. A percentile interval need not contain the original point estimate. Fewer than 199 draws trigger a Monte Carlo warning; use 999+ for more stable endpoints in substantive work. Rare resamples with fewer than two units in an arm are redrawn and counted.

## Normalized inverse-probability weighting

Fit e(X)=Pr(A=1 | X) using logistic regression (L2 regularization C=10, maximum 2000 iterations), or supply the actual randomization probabilities. Let ec be e clipped to [c, 1−c]. Compute the weighted mean in the treated arm with weights 1/ec and subtract the weighted control mean with weights 1/(1−ec). Each arm's weights are normalized separately (Hájek estimator).

The pairs bootstrap **refits the propensity model on every resample**; it does not treat estimated propensities as known constants. Known assignment probabilities, when supplied as a vector, are resampled with their rows. Clipping reduces variance but can bias the ATE estimator; it does not itself define a well-identified overlap-population estimand. The primary estimator keeps every eligible row. A separate sensitivity table reports explicit restrictions.

## Cross-fitted augmented IPW

For held-out row i, form

    score_i = m1_i − m0_i
              + A_i (Y_i − m1_i) / e_i
              − (1 − A_i) (Y_i − m0_i) / (1 − e_i)

Every nuisance prediction is made by models trained on the other folds. Folds are stratified on treatment, shuffled with a fixed seed, and all preprocessing is inside the training folds. The ATE estimate is the mean score. Its SE is the sample SD of scores divided by sqrt(n), with a normal interval.

The population score has the double-robust property: if one nuisance component is correct (propensity or both outcome regressions), its expectation identifies the effect, with the usual overlap conditions. Valid root-n inference additionally needs rate/product conditions and regularity. Cross-fitting prevents direct own-row overfitting; it does not repair hidden confounding or guarantee normality. Persistent propensity clipping can break the correct-propensity route to consistency; a correct outcome model still has zero residual means under the identifying assumptions.

## Diagnostics and sensitivity

The balance denominator is the unweighted pooled arm SD, held fixed before and after weighting. Categorical columns are expanded into indicators. A zero denominator with differing arm means yields an infinite SMD, explicitly revealing complete separation; JSON exports use null for nonfinite values, while CSV tables preserve them. An absolute SMD of 0.1 is a conventional reference, not a pass/fail test of exchangeability. Balance diagnostics in the shared workflow use out-of-fold propensities, whereas the IPW point estimate uses a full-sample fit; this distinction is labeled in the UI and report.

Effective sample size is (sum w)² / sum(w²), reported separately by arm. Inspect both arm propensity histograms, the unclipped range, clipping fraction, and maximum weight. These diagnostics can reveal poor support but cannot detect all omitted confounders.

The hidden-bias scenario table subtracts an **assumed** additive bias: residual unmeasured imbalance × outcome effect. It shifts the original interval by the same amount, conditional on that assumed bias. It neither estimates the bias nor provides a formal sensitivity bound. The repeated simulations separately demonstrate actual failures under hidden confounding and poor overlap.

## Heterogeneity and policy value

The T-learner estimates m1(X)−m0(X). Individual predictions are model estimates of conditional average effects, not observed individual causal effects. A frozen threshold is chosen from training scores: select scores above both zero and a training quantile corresponding to the capacity target. Ties can reduce selection below that target. This is a transparent policy heuristic, not a generally optimal policy learner.

Training and evaluation IDs must be disjoint. Evaluation nuisance models are also trained only on the training data. For a fixed policy pi(X), incremental value versus treating nobody is the mean of pi(X) × [AIPW score − additional cost]. The interval uses the SD of these scores and is conditional on the learned policy. Additional cost is zero when the selected outcome already includes all modeled intervention costs. Comparing or tuning many policies on this same holdout creates selection bias; use a separate validation set for tuning and reserve final test outcomes.

The threshold targets a fraction of the **training population**. It does not guarantee a hard capacity on future batches. The separate batch-ranking evaluation below accounts for the dependence between decisions. Known assignment probabilities should be used for held-out randomized evaluations.

## Difference in differences

Each independent unit is reduced to its average post outcome minus its average pre outcome. Compare this change between the ever-treated and never-treated groups using Welch inference. The target is the ATT averaged across post periods. Identification requires parallel untreated trends, no anticipation, no spillovers, stable composition, and a common adoption date. No staggered-adoption or two-way-fixed-effect shortcut is used.

The pretrend placebo compares the last two pre periods. Rejection warns about a possible design failure; nonrejection may simply reflect low power and does not establish future parallel trends.

## Sharp regression discontinuity

Within a prespecified bandwidth h around cutoff c, fit separate local linear slopes with triangular weights 1−|X−c|/h. The treatment coefficient is the difference between the intercepts at the cutoff. A sandwich HC3 covariance is calculated on the square-root-weighted design. This is a fixed-bandwidth, asymptotic normal interval, not a robust bias-corrected interval. Identification requires continuity of potential outcomes at c and no precise manipulation or coincident intervention.

The local effect is not automatically the population ATE. Compare prespecified bandwidths and plots; automated bandwidth selection, density/manipulation testing, fuzzy designs, and robust bias correction are outside this implementation.

## Planning and monitoring

Continuous-outcome sample size per arm is ceil[2(z_(1−alpha/2)+z_power)² sigma² / delta²] for equal allocation. Binary planning uses the common two-proportion normal approximation with pooled null and alternative variances. These ignore attrition, clustering, multiple comparisons, and sequential stopping.

Sample-ratio mismatch uses a chi-square goodness-of-fit check against the specified constant design probability. It is an assignment integrity diagnostic, not a treatment-effect test or an always-valid sequential alarm. Repeated checks need an appropriate monitoring plan. The lab does not provide a background monitoring service.

## Identification before modeling

Consistency connects a customer's observed outcome with the potential outcome under the offer actually assigned. Coupon amount, delivery, eligibility, outcome window and comparison condition define that intervention. Interference occurs if giving one household member a coupon changes another member's purchase. Customer-level potential outcomes would then also depend on others' assignments.

The observational adjustment identity follows from iterated expectation, conditional exchangeability and consistency:

$$
E[Y(a)]=E_X\{E[Y(a)\mid X]\}=E_X\{E[Y(a)\mid A=a,X]\}=E_X\{E[Y\mid A=a,X]\}.
$$

Positivity requires a chance of either assignment wherever the target population places mass. With structural zero support, a model can output a number by extrapolating. The missing counterfactual still depends on an unverifiable modeling choice.

```text
Prior purchases X ──→ offer A ──→ purchase ──→ contribution Y
       └───────────────────────────────────────────────→ Y
Latent motivation U ──→ A and Y       A ──→ coupon/contact expense ──→ Y

Randomized assignment removes the incoming selection arrows to A.
Selection on visitors can open A ──→ visit ←── U ──→ Y.
```

A pre-offer variable can also be a collider. If an eligibility flag is caused by a sales representative's discretion and a customer's latent demand, conditioning on eligibility can associate those causes. Eligibility may legitimately **define** the population. Its effect on exposure and outcome comparability within that population still needs a design argument. Review the assignment protocol and timing before choosing adjustments. Counts, attrition, overlap, recorded balance and pretrends can expose problems. Exchangeability given the selected variables, no interference, and the future untreated trend require substantive evidence beyond these checks.

## Where double robustness comes from

Use $m_a(x)=E[Y\mid A=a,X=x]$ and $e(x)=P(A=1\mid X=x)$. Write $g_a$ and $q$ for fitted approximations. The expectation of the AIPW score given X equals

$$
g_1-g_0+\frac{e}{q}(m_1-g_1)-\frac{1-e}{1-q}(m_0-g_0).
$$

Subtracting $m_1-m_0$ gives $(q-e)[(g_1-m_1)/q+(g_0-m_0)/(1-q)]$. This is zero when either $q=e$ or both $g_a=m_a$. Conditional exchangeability converts the observed-law functional into a causal ATE. Under hidden selection even the exact $m_a,e$ can identify a different number, as the controlled lab calculates by integration.

Stratified folds ensure each training split contains both treatments. All encoders, scalers and arm models fit on their own training rows. The feasible score variance is $s^2_\phi/n$. Its usual first-order justification requires finite moments, adequate overlap, and a negligible product of nuisance errors on the $n^{-1/2}$ scale. Correctness of a single nuisance suffices for a point-estimate consistency argument under regularity. Its convergence alone need not justify these unadjusted score intervals.

## Read the weights as evidence about people

The shared comparison exports fitted-score quantiles by arm, counts in five fixed bands, sampled counts outside the other arm's range, and the share of each arm's weight in its heaviest $\lceil0.01n_a\rceil$ rows. A raw maximum matters differently in an arm of 20 and an arm of 20,000. Compare the shares, group sizes, ESS and balance together. Extreme SMDs caused by zero within-arm variation are shown with an arrow in the plot. JSON represents nonfinite values with null.

For Hajek weighting, multiplying each arm's weights by its marginal assignment probability cancels between that arm's numerator and denominator. This normalization differs from capping individual inverse probabilities. Fixed clipping can trade variability for bias while retaining all units. Set `clip=0` for exact interior design probabilities. Exact 0 or 1 makes unrestricted inverse weighting undefined.

The sensitivity grid reuses one set of out-of-fold predictions and reports the augmented contrast and the normalized weighted contrast with those same predictions. Its named Hájek column can therefore differ from the main full-fit IPW estimate. **Clip** changes denominators throughout the full population. **Trim** keeps units inside the inclusive raw-score band, applies the unmodified probabilities there and reports the new arm counts. For estimated scores the retained population depends on the sample. The grid supplies exploratory points. Valid uncertainty for a scientifically selected subpopulation needs a prespecified support rule and an analysis accounting for its estimation.

For a hypothetical binary omitted cause, define a treated-minus-control residual prevalence gap $d$ and an additive outcome difference $\gamma$ on the observed scale. Under that constant-bias model the corrected contrast equals $\hat\tau-d\gamma$. In the exported observational scenarios, $d$ takes −0.2, 0 and 0.2 and $\gamma$ spans 0, half and one outcome SD. The scale is a calibration aid. Whether those values are credible depends on the setting. A negative imbalance reverses the bias direction. Shifting the endpoints holds both inputs fixed.

## Profit and feasible rules

For purchase indicator $B_a$, basket at list price $S$, gross margin fraction $m$, redeemed coupon $D$ and per-offer contact cost $c$:

$$
Y(a)=mSB_a-aDB_a-ac,\qquad
\Delta Y=mS(B_1-B_0)-DB_1-c.
$$

This accounts for the discount paid to customers who would already have purchased. Gross revenue is $SB_a$, net revenue is $SB_a-aDB_a$, and cost of goods is $(1-m)SB_a$. Subtracting cost of goods and contact from net revenue gives the same profit. `additional_cost` in the generic policy API represents a separate expense absent from the outcome. Its default is zero. Hillstrom records actual spending. Its scenario uses $m\Delta\text{spend}-c$ and makes no assumption of a historical coupon payout.

The three-way experiment randomizes arrival order independently of treatment and outcomes, with a dedicated seed stream distinct from simulated customer generation. Approximately 50% fit a forest T-learner and a logistic assignment model, 20% select a threshold and 30% form the final test, rounded to complete batches. The learned rule chooses among never treating, positive predicted profit and training-score quantiles corresponding to 10%, 30% and 50% reach. Validation maximizes mean augmented incremental value among these fixed candidates. IDs used on either development split are excluded from evaluation. A known design propensity, including a vector, travels with its customer. Logged observational data instead use the training-fitted propensity and require conditional exchangeability, support and sufficiently accurate nuisance estimation. Clipping can bias the score for either design.

With $b$ customers per batch and capacity $f$, the hard rule takes up to $\lfloor fb\rfloor$ positive scores in descending order, with earlier arrivals breaking ties. This is a count limit for equal-cost contacts. For evaluation, average $d_i(\phi_i-\text{additional cost})$ **within** each batch. Across $G$ independent batches the SE is the SD of batch means divided by $\sqrt G$ and the interval uses $t_{G-1}$. All five rules use identical batches. The learned-minus-predefined comparison differences their scores before calculating the interval. A few batches, sparse purchases or a concentrated propensity limit precision. Validation and test estimates are kept separate. Fixed policy and nuisance training, fixed costs, independent future arrival batches and a stable population define the interpretation. Repeatedly selecting policies or assumptions after reading test results changes it.

Simulation regret is measured on the held-out feature mix. The reference may use the known response law conditional on the **same deployable X**. It integrates out latent motivation using 48-node Gauss–Hermite quadrature. The unconstrained oracle treats where the conditional effect is positive. The capacity oracle chooses the highest positive conditional effects under the identical batch cap. The reference compares expected outcomes, without supplying realized counterfactuals to the learner.

## Differential-trend sensitivity

For a balanced panel let $\delta$ be a constant linear gap in untreated outcome slopes between groups per time unit. The group difference in pre-to-post changes is then the ATT plus $\delta(\bar t_{post}-\bar t_{pre})$. Subtract this term from the point and both unit-level Welch endpoints at each hypothesized slope. Numeric calendar spacing matters. With dates 0–5 and adoption at 3 the gap is 3. A slope gap of 1 explains three outcome units of the observed DiD. An abrupt coincident shock can evade the last-two-pre-period placebo completely. The companion notebook constructs that counterexample explicitly.
