# Operating characteristics under controlled assignment

The primary simulation changes one or two specified features of a known law, then calls the package estimators with the observed columns alone. `calibration.py` defines the settings. Each output directory includes the exact configuration, attempted estimates and grouped summary.

## Analytic population target

Independently draw $X\sim U[-1,1]$ and $U,\epsilon_0,\epsilon_1\sim N(0,1)$. Write $Q=3X^2-1$. Generate potential outcomes and assignment by

$$
Y_0=2X+c_yQ+U+\epsilon_0,\quad
Y_1=2X+c_yQ+U+1+hX+\epsilon_1,
$$

$$
P(A=1\mid X,U)=\operatorname{expit}\{s(1.2X+c_e Q)+bU\}.
$$

In the randomized design use $P(A=1)=1/2$. Expose only X, assignment and the realized outcome. The population ATE is exactly 1 because $E[X]=0$. The realized sample effect also contains the sample mean of the difference of the two noises. The expected effect for the sampled covariates is $1+h\bar X$. Both are retained in the raw output to make the distinction inspectable. Coverage always uses 1.

| Scenario | n | Outcome curvature $c_y$ | Logit curvature $c_e$ | Concentration $s$ | Heterogeneity $h$ | Latent selection $b$ |
|---|---:|---:|---:|---:|---:|---:|
| Randomized | 800 | 2 | — | — | .8 | 0 |
| Both models correct | 800 | 0 | 0 | 1 | .8 | 0 |
| Only propensity correct | 800 | 2 | 0 | 1 | .8 | 0 |
| Only outcomes correct | 800 | 0 | 1.3 | 1 | .8 | 0 |
| Both misspecified | 800 | 2 | 1.3 | 1 | .8 | 0 |
| Small sample | 200 | 0 | 0 | 1 | .8 | 0 |
| Limited overlap | 800 | 2 | 0 | 4 | .8 | 0 |
| Constant effect in expectation | 800 | 0 | 0 | 1 | 0 | 0 |
| Hidden confounding | 800 | 0 | 0 | 1 | .8 | 1.4 |

The working regressions are arm-specific linear functions of X. The observational working propensity is logistic-linear in X with the usual finite-sample L2 penalty. “Correct” describes the functional family. Realized fits still have estimation error. AIPW uses three treatment-stratified training/test folds and clips at .02. Strong concentration can activate clipping even when the unclipped propensity family is correct. Known .5 is used in the randomized scenario.

Run `scripts/run_calibration.py --profile smoke --out outputs/smoke` for five seeds per row, or `--profile study` for 300. Prefix the command with `python`. By default the study covers seeds 8200–8499, paired across scenarios and methods. One method is the raw Welch contrast, which can have a noncausal target under selection. Its misses against the causal ATE measure the consequence of interpreting it causally. The other is cross-fitted AIPW. Add `--bootstrap-check` to run the standardization and Hájek estimators in the both-correct design with 199 independent-unit pairs draws per fit. A child RNG identified by the data seed and stream 1 generates the bootstrap seed. Both methods share those resamples, independently of the potential-outcome draws. Each bootstrap draw refits preprocessing and nuisance models. This last study isolates interval behavior in a regular design.

## What a simulation result measures

For successful fits let $r_j=\hat\tau_j-\tau$ and $R$ be their count. Bias is $\bar r$, RMSE is $\sqrt{\overline{r^2}}$, and mean width averages the upper minus lower endpoints. The respective Monte Carlo SEs are $s_r/\sqrt R$, $s_{r^2}/(2\,\text{RMSE}\sqrt R)$ by the delta method, and $s_{width}/\sqrt R$. Each summary reports the proportion of intervals containing the population effect and a 95% Wilson interval for that proportion. Binomial Monte Carlo uncertainty remains visible at 0/300 and 300/300. Close differences between scenarios can be within simulation uncertainty. Shared seeds require paired errors for a formal difference between scenarios.

A failed fit remains in the raw data with its cause. Bias, RMSE, interval width and coverage condition on finite returned estimates. The table separately gives attempts, failures, a Wilson interval for the failure probability, and coverage counting every failed fit as a miss. Bias is in outcome units. A numerically successful estimate can be severely causally biased.

## Isolating identification

To remove all nuisance estimation error, `observed_g_formula` integrates the true observed-law regressions over X. Conditional latent means in each arm are obtained by weighting the normal density by $e(X,U)$ or $1-e(X,U)$ and normalizing. Quadrature uses 64 Gauss–Legendre and 64 Gauss–Hermite nodes. With latent selection the observed-data contrast is 2.03117 and the causal ATE is still 1. The discrepancy persists even with exact knowledge of the observed law. Results for all nine scenarios are in [the integration table](../reports/identification.csv).

## Campaign-scale benchmark

The original four campaign scenarios remain available via `scripts/run_benchmarks.py`. Their potential-outcome distribution is identical and assignment varies. The population profit ATE is now calculated independently of the evaluation samples by integrating over normally distributed prior log spending and latent motivation, the Poisson visit count, and both baseline indicators. Channel affects only assignment. The calculation uses 64 Gaussian nodes per normal variable and a truncated Poisson tail below $10^{-14}$. For the default economics 48, 64 and 96 nodes agree within 0.000002 profit units. The reference is approximately −0.986744. It is a numerical population expectation. The original sample-conditional and realized effects appear in separate raw columns. The delivered campaign run uses 30 repetitions of 1,200 customers with seeds 200–229. The analytic study supplies higher-resolution calibration.
