# Data contract

## Define the question before choosing a method

Record the eligible population, treatment and comparison, assignment unit, outcome window, primary outcome, and estimand. For the demo: eligible customers receive one coupon offer or no offer; all customers are analyzed; the outcome is net campaign profit per customer during one simulated period; the target is the ATE of assignment.

`Study(data, treatment, outcome, covariates, unit_id=None)` copies the frame and resets the row index. A supplied unit ID must be unique. Without an ID, independence is the caller's responsibility. The library cannot infer whether a variable is a confounder, mediator, or collider from its name. Covariates must be chosen from the study design, not from outcome correlations alone.

| Role | Requirement |
|---|---|
| Treatment | Both numeric 0 and 1; at least two observations in each arm; AIPW also requires at least four and at least the fold count per arm |
| Outcome | Finite numeric; binary or continuous; not a currency string |
| Covariates | Pretreatment; numeric or string categorical; at least one for adjusted models |
| Unit identifier | Optional for ATE; required for targeting; unique and stable across training/evaluation |
| Missing values | Rejected in selected columns; no implicit deletion or imputation |
| Extra columns | Ignored unless selected; oracle columns must never be selected |
| Known propensity | Actual design probability strictly in (0,1); scalar or row-aligned vector in the Python API |

Do not silently discard nonbuyers, drop unmatched units, or delete large weights. Such operations can change the target population and invalidate the original estimand.

## Synthetic discount data

| Column | Meaning and timing |
|---|---|
| `customer_id` | Unique independent simulated customer |
| `prior_spend`, `log_prior_spend` | Pretreatment spending and its natural log; default adjustment uses the log |
| `prior_visits` | Pretreatment visit count |
| `loyal` | Pretreatment loyalty indicator |
| `price_sensitive` | Simulated pretreatment indicator of price sensitivity |
| `channel` | Pretreatment web/app/store category |
| `offered` | Coupon assignment, the treatment |
| `purchased` | Post-assignment binary conversion |
| `gross_sales` | Basket value at list prices, before coupon discount |
| `net_revenue` | Customer payment after the coupon |
| `profit` | Gross margin × gross sales − redeemed coupon cost − contact cost × assignment |

Default costs are illustrative: coupon 12, gross margin 40%, contact cost 0.50. Profit is **contribution profit**, excluding fixed overhead, retention value, inventory constraints, competition, and later purchases. The simulation allows the coupon response to scale with its size; it is not an empirically calibrated demand model. Currency units are arbitrary. Nonbuyers remain in the table, and treated nonbuyers can have negative profit equal to contact cost.

`Simulation.truth` contains potential outcomes, assignment probabilities, expected conditional effects, and a hidden factor. It is kept separate from `observed`. `tau_profit` averages conditional expected effects given simulated covariates and the hidden factor; `profit1-profit0` is the realized finite-sample oracle contrast. The notebook reports which oracle it uses. Neither is available in real campaign data.

## Real benchmark

The offline Lalonde dataset has 614 observations: 185 NSW treated participants and 429 nonexperimental PSID controls. `re78` is earnings in 1978; `re74` and `re75` are prior earnings. Age, education, race, marriage and degree status are recorded covariates. `nodegree=1` means no high-school degree.

This combination is observational, despite the NSW treated group originating from an experiment. It is not the randomized NSW treatment/control sample. Its exact ATE is unknown, and the often-quoted NSW experimental estimate is not a ground-truth ATE for this combined population. Inspect support and extrapolation before interpreting an ATE. The current API does not silently switch to ATT or trim the population.

The CSV is loaded with its SHA-256 check. Source, dates, row counts, and hash are in `src/causal_inference_lab/data/lalonde_provenance.json`.

## Panels and cutoff designs

DiD requires one row per unit/time, a balanced panel, group membership fixed within a unit, at least one pre and post period, and a common intervention date. Every unit is collapsed to its mean-post minus mean-pre change; inference counts units, not rows. If a store is the assignment unit, use stores as units rather than treating customers within a store as independent.

RDD accepts a numeric running score and a numeric outcome. When a treatment column is supplied, assignment must be exactly `score >= cutoff`. At least ten observations on either side with positive kernel weight are required. The user is responsible for the scientific continuity and manipulation assumptions.

## Analysis contracts

| Analysis | Intervention and outcome | Target and eligible population | Information at decision time | Identification and uncertainty |
|---|---|---|---|---|
| Synthetic randomized coupon | One offer vs none, one-period profit or secondary sales/conversion | Assignment ATE per eligible customer, including nonbuyers | Prior spending, visits, loyalty, price sensitivity, channel | Independent randomization at p=.5, well-defined offer, no spillovers. Welch, refit bootstrap, or AIPW sampling intervals |
| Synthetic targeted coupon | Same offer, outcome and eligibility | ATE for the customer distribution | Same baseline variables | Exchangeability given baseline history and positivity. Latent selection violates the former. Sampling intervals omit hidden bias |
| Controlled calibration | Binary intervention on continuous response | Population ATE of 1 for the specified covariate distribution | X | Known randomization or conditional exchangeability in the observed-confounding designs. Superpopulation intervals compared against fixed truth |
| Lalonde | NSW participation vs comparison, 1978 earnings | ATE standardized to the combined sample's covariate mix | Historical demographics and pretreatment earnings | Conditional exchangeability, comparable outcomes and support between samples. Report sampling and weight sensitivity separately |
| Hillstrom | Men's merchandise email vs no email, two-week spend | ITT ATE for recent customers represented by the experiment. Exploratory CATEs by baseline new-customer status | Recency, history, prior product purchases, geography, customer tenure and channel | Random assignment, stable email intervention and no interference. Customer Welch intervals or fold-adjusted AIPW. Margins and costs held fixed in scenarios |
| T-learner and policy | Coupon assignment, total net contribution | Score estimates a conditional average effect. Policy target is expected incremental profit across **all** eligible arrivals relative to treating nobody | Only baseline features, plus peers' baseline scores for an arriving batch | As above for randomized or observational logging. Frozen-decision score intervals conditional on fit/selection, with independent batches for ranking |
| Common-adoption DiD | Adoption vs continued nonadoption, panel outcome | ATT for adopting units averaged equally over post dates | Group, dates and pre-period trajectory | Parallel untreated changes, no anticipation, stable composition, no spillovers. Welch intervals on unit changes |
| Sharp cutoff | Assignment at or above the running-score cutoff, local outcome | Difference of conditional potential-outcome means at the cutoff | Pretreatment score and assignment rule | Continuity of both means, no precise sorting or concurrent discontinuity. Local WLS HC3 normal interval conditional on bandwidth |

For an upload, supply the eligibility and measurement window in the study protocol. A unique ID can detect row reuse. It cannot establish independence when assignment occurs by store or household. For observational profit, motivations affecting both offers and future purchases belong in the causal story even when the table lacks a measurement.

### Three different simulation truths

`population_discount_effect` integrates the offer effect over the customer-generating distribution. `sample_conditional_mean` averages conditional expectations given the realized baseline and latent factors. `realized_sample_effect` pairs both simulated outcomes for each actual row. A policy-specific reference uses its actual decisions and conditional effects given **deployable** features. Each reference has a different averaging operation.

### Hillstrom preparation

The source file has one observation per customer and no persistent customer ID. Preparation uses the row position of the pinned release as an internal key. The script validates the archive hash, arm sizes and missingness. It excludes the women's merchandise email arm by assignment, retains the source's category spellings and zero outcomes, and omits the spending-bin duplicate of historical spend. Visit, conversion and spend are measured after assignment. The adjusted fit uses seven baseline features and the 0.5 conditional design probability. The primary USD outcome has a long right tail. Group means include every eligible customer.

Each aggregate cell stores n, sum and sum of squares for each metric. The six cells permit unadjusted contrasts, approximate sampling intervals and baseline-tenure subgroup contrasts offline. The row-level study also evaluates the five targeting rules under fixed margins and contact expense. It uses customer-row keys, baseline tenure for its predefined rule, known design probability and disjoint splits. Row-level regression and alternative segmentations require the pinned raw release. See [the data source and acquisition notes](../src/causal_inference_lab/data/README.md).
