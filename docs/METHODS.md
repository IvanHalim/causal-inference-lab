# Methods and interpretation

## Identification first

Let A be binary assignment, X pretreatment covariates, and Y(a) potential outcomes. The ATE is E[Y(1) − Y(0)]. Observed Y is Y(A). For the observational ATE, require consistency, no interference, conditional exchangeability given X, and positivity. The code checks data structure and statistical support; it cannot verify exchangeability from observational data alone.

Offering a discount and redeeming a discount are different treatments. The demonstration estimates the intention-to-treat effect of **offering** it. Conditioning on purchase or redemption changes the question and can introduce selection bias.

## Mean difference

The unadjusted contrast is mean(Y | A=1) − mean(Y | A=0). Under randomization it estimates the ATE. Otherwise it is an association. The standard error is sqrt(s1²/n1 + s0²/n0); degrees of freedom and intervals use Welch–Satterthwaite. Zero-variance samples receive zero-width intervals; this is a description of the sample-based estimator, not proof that the population has no uncertainty. For rare binary outcomes and small samples, this normal/t approximation is inadequate; specialized exact or score methods are not implemented.

## Outcome standardization (g-computation)

Fit separate models m0(X) and m1(X) in the observed arms, then average m1(Xi) − m0(Xi) across all eligible units. Default models are linear regressions with scaled numeric variables and one-hot categorical variables; a random-forest option is available. This targets the population ATE under a correct outcome model and the identifying assumptions. Predicting both outcomes far outside an arm's support is extrapolation.

Uncertainty uses an IID **pairs bootstrap**: resample complete rows, refit preprocessing and both outcome models, recompute the standardized contrast on that resampled population. The reported interval is the percentile interval and the SE is the SD of bootstrap estimates. No bootstrap p-value is fabricated: a blank, dash, or NaN in that table column means intentionally unavailable, not a failed fit. A percentile interval need not contain the original point estimate. Fewer than 199 draws trigger a Monte Carlo warning; use 999+ for more stable endpoints in substantive work. Rare resamples with fewer than two units in an arm are redrawn and counted.

## Normalized inverse-probability weighting

Fit e(X)=Pr(A=1 | X) using logistic regression (L2 regularization C=10, maximum 2000 iterations), or supply the actual randomization probabilities. Let ec be e clipped to [c, 1−c]. Compute the weighted mean in the treated arm with weights 1/ec and subtract the weighted control mean with weights 1/(1−ec). Each arm's weights are normalized separately (Hájek estimator).

The pairs bootstrap **refits the propensity model on every resample**; it does not treat estimated propensities as known constants. Known assignment probabilities, when supplied as a vector, are resampled with their rows. Clipping reduces variance but can bias the ATE estimator; it does not itself define a well-identified overlap-population estimand. No observations are trimmed.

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

The threshold targets a fraction of the **training population**. It does not guarantee a hard capacity on future batches. A batch-ranking policy would require different treatment of its evaluation dependence and is not implemented. Known assignment probabilities should be used for held-out randomized evaluations.

## Difference in differences

Each independent unit is reduced to its average post outcome minus its average pre outcome. Compare this change between the ever-treated and never-treated groups using Welch inference. The target is the ATT averaged across post periods. Identification requires parallel untreated trends, no anticipation, no spillovers, stable composition, and a common adoption date. No staggered-adoption or two-way-fixed-effect shortcut is used.

The pretrend placebo compares the last two pre periods. Rejection warns about a possible design failure; nonrejection may simply reflect low power and does not establish future parallel trends.

## Sharp regression discontinuity

Within a prespecified bandwidth h around cutoff c, fit separate local linear slopes with triangular weights 1−|X−c|/h. The treatment coefficient is the difference between the intercepts at the cutoff. A sandwich HC3 covariance is calculated on the square-root-weighted design. This is a fixed-bandwidth, asymptotic normal interval, not a robust bias-corrected interval. Identification requires continuity of potential outcomes at c and no precise manipulation or coincident intervention.

The local effect is not automatically the population ATE. Compare prespecified bandwidths and plots; automated bandwidth selection, density/manipulation testing, fuzzy designs, and robust bias correction are outside v1.

## Planning and monitoring

Continuous-outcome sample size per arm is ceil[2(z_(1−alpha/2)+z_power)² sigma² / delta²] for equal allocation. Binary planning uses the common two-proportion normal approximation with pooled null and alternative variances. These ignore attrition, clustering, multiple comparisons, and sequential stopping.

Sample-ratio mismatch uses a chi-square goodness-of-fit check against the specified constant design probability. It is an assignment integrity diagnostic, not a treatment-effect test or an always-valid sequential alarm. Repeated checks need an appropriate monitoring plan. The lab does not provide a background monitoring service.
