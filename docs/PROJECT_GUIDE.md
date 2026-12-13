# Project guide

## Why this belongs in a portfolio

The central skill is translating a business question into an identifiable estimand and a defensible evaluation. A raw dashboard can show that coupon recipients spent more; this project asks whether the coupon caused the difference, whether incremental contribution profit increased, and whether a policy trained on one sample works on another.

The package is domain independent: Study assigns column roles, estimators operate on those roles, and the business case lives in the simulation and presentation layers. The job-training case demonstrates reuse outside retail. Streamlit and the CLI call the same Python analysis path, and the notebook checks its manual formulas against that path.

## Suggested learning sequence

1. Run the full notebook unchanged and inspect its saved plots.
2. Reproduce the unadjusted difference with a calculator. Explain why the targeted campaign is confounded.
3. Derive the g-computation and IPW formulas; inspect their different failure modes.
4. Trace the cross-fitting loop and verify that no evaluation row is used to fit its nuisance models.
5. Change hidden confounding and overlap concentration, then inspect bias and interval behavior across repetitions.
6. Explain why sales uplift, average profit uplift, and incremental policy value are different decisions.
7. Write your own pretreatment variable list and causal assumptions before trying a CSV.
8. Compare DiD and RDD estimands and identify a workplace question where their assumptions might be credible.

## Reviewable experiment brief

Fill this before launching a discount test:

- Eligible population and exclusions defined before assignment.
- Randomization unit and spillover risks (customer, store, region, time block).
- Coupon amount, eligibility window, delivery process, and control treatment.
- Intention-to-treat primary outcome: net contribution profit per eligible unit.
- Secondary outcomes: conversion, sales, retention; specify multiplicity handling if confirmatory.
- Smallest worthwhile effect, variance assumption, allocation, sample size, and fixed analysis date.
- Assignment integrity, missing outcome handling, returns, contamination, and customer harm guardrails.
- Decision rule that accounts for practical magnitude, uncertainty, costs, and operational constraints.

The toolkit implements only parts of this brief. For example, customer-level inference does not become valid for a store-randomized experiment just because customer IDs are unique.

## What the examples deliberately show

- Randomized assignment can recover an effect without modeling confounding.
- Targeting profitable customers creates selection bias in a before/after-arm comparison.
- Discount cost can outweigh higher conversion and gross sales.
- Observed adjustment does not remove unmeasured confounding.
- Poor overlap makes estimates unstable and clipping consequential.
- A single 95% confidence interval can miss the true effect; coverage is a repeated-sampling property.
- A learned targeting policy can have an uncertain held-out value even when its training scores look persuasive.
- A pretrend placebo has limited power and cannot prove the DiD assumption.
- A cutoff effect is local; it does not justify extrapolation to all customers.

## Further experiments

The companion notebook reconstructs an eight-customer population, checks an exact hidden-confounding limit and compares five targeting strategies. The Hillstrom study supplies a second randomized retail decision with measured spending. A new randomized frozen-policy trial would address how the rule performs prospectively. Cluster-assigned campaigns, nonconstant profit margins and competing simultaneous offers would each change the design or objective. See [the improvement report](../IMPROVEMENT_REPORT.md) for the validation record and remaining work.
