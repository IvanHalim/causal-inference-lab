"""Learn a fixed score threshold on training data, then evaluate on independent units."""
from dataclasses import dataclass, field, replace
from decimal import Decimal
import numpy as np
import pandas as pd
from scipy import stats
from .models import fit_tlearner, propensity_model, probabilities, validate_clip
from .estimators import aipw_scores, ASSUMPTIONS
from .diagnostics import overlap_summary
from .results import Estimate, score_result, validate_alpha


@dataclass
class Policy:
    model: object
    propensity_model: object
    threshold: float
    max_fraction: float
    additional_cost: float
    training_ids: frozenset
    unit_id: str
    outcome: str
    treatment: str
    seed: int
    selection_ids: frozenset = field(default_factory=frozenset)

    def scores(self, x):
        return self.model.predict(x)-self.additional_cost

    def decisions(self, x):
        return (self.scores(x) > self.threshold).astype(int)


def fit_policy(train, *, max_fraction=0.3, additional_cost=0.0, learner="forest", seed=42):
    """max_fraction is a training-population capacity target, not a hard test-batch budget.

    When outcome is already net profit, additional_cost should normally be zero.
    """
    if not np.isfinite([max_fraction, additional_cost]).all() or not 0 <= max_fraction <= 1 or additional_cost < 0:
        raise ValueError("Capacity must be in [0,1]; additional cost must be nonnegative.")
    if not train.unit_id:
        raise ValueError("Provide a unit ID so training/evaluation overlap can be detected.")
    model = fit_tlearner(train, learner, seed)
    scores = model.predict(train.x)-additional_cost
    if max_fraction == 0:
        threshold = float("inf")
    elif max_fraction == 1:
        threshold = 0.0
    else:
        threshold = float(max(0, np.quantile(scores, 1-max_fraction, method="higher")))
    pm = propensity_model(train.x).fit(train.x, train.a)
    return Policy(model, pm, threshold, max_fraction, additional_cost,
                  frozenset(train.data[train.unit_id]), train.unit_id, train.outcome, train.treatment, seed)


def _evaluation_scores(policy, test, known_propensity, clip):
    validate_clip(clip)
    if test.unit_id != policy.unit_id or test.outcome != policy.outcome or test.treatment != policy.treatment:
        raise ValueError("Evaluation must use the same ID, treatment, and outcome roles as training.")
    if test.covariates != policy.model.covariates:
        raise ValueError("Evaluation covariates must match training covariates in order.")
    if (policy.training_ids | policy.selection_ids).intersection(test.data[test.unit_id]):
        raise ValueError("Fitting or threshold-selection IDs overlap with evaluation. Use held-out units.")
    raw = (policy.propensity_model.predict_proba(test.x)[:, 1] if known_propensity is None
           else probabilities(known_propensity, test.n))
    m0, m1 = policy.model.zero.predict(test.x), policy.model.one.predict(test.x)
    effect_scores = aipw_scores(test.y, test.a, raw, m0, m1, clip=clip)
    return effect_scores-policy.additional_cost, overlap_summary(test.a, raw, clip=clip)


def evaluate_policy(policy, test, *, known_propensity=None, clip=0.02, alpha=0.05, strategy="learned"):
    """Doubly robust incremental value relative to treating nobody; policy is frozen."""
    if strategy not in {"learned", "all", "none"}:
        raise ValueError("strategy must be learned, all, or none.")
    effect_scores, overlap = _evaluation_scores(policy, test, known_propensity, clip)
    decision = policy.decisions(test.x) if strategy == "learned" else np.full(test.n, strategy == "all", dtype=int)
    scores = decision*effect_scores
    result = score_result(f"Held-out policy: {strategy}", scores, alpha=alpha,
                          estimand="Incremental outcome per eligible unit vs treat nobody",
                          warnings=[ASSUMPTIONS, *overlap["warnings"],
                                    "Interval is conditional on the trained policy; evaluation outcomes must not guide policy selection.",
                                    "Capacity is calibrated on training data. New-population selection rates may differ."],
                          details={"selected": int(decision.sum()), "selection_rate": float(decision.mean()),
                                   "training_capacity_target": policy.max_fraction,
                                   "additional_cost": policy.additional_cost,
                                   "interval": "Held-out doubly robust score normal", "overlap": overlap})
    return result


def capacity_decisions(scores, batch_size, capacity):
    """At most floor(capacity * batch_size) positive scores per equal-size arrival batch."""
    scores = np.asarray(scores, dtype=float)
    if (scores.ndim != 1 or not np.isfinite(scores).all() or not isinstance(batch_size, int)
            or batch_size < 1 or not len(scores) or len(scores) % batch_size):
        raise ValueError("Use a finite score vector containing complete, equally sized batches.")
    if not np.isfinite(capacity) or not 0 <= capacity <= 1:
        raise ValueError("Capacity must be a fraction in [0,1].")
    batches = scores.reshape(-1, batch_size)
    count = int(Decimal(str(capacity))*batch_size)
    order = np.argsort(-batches, axis=1, kind="stable")[:, :count]
    keep = np.zeros_like(batches, dtype=bool)
    np.put_along_axis(keep, order, True, axis=1)
    return (keep & (batches > 0)).astype(int).ravel()


def _batch_interval(method, unit_scores, batch_size, alpha):
    """The independent observations for inference are complete batch means."""
    validate_alpha(alpha)
    values = unit_scores.reshape(-1, batch_size).mean(axis=1)
    df = len(values)-1
    if df < 1:
        raise ValueError("At least two independent batches are required.")
    estimate = float(values.mean())
    se = float(values.std(ddof=1)/np.sqrt(len(values)))
    half_width = stats.t.ppf(1-alpha/2, df)*se
    return Estimate(method, estimate, se, estimate-half_width, estimate+half_width, None,
                    len(unit_scores), "Incremental outcome per eligible unit vs treat nobody", 1-alpha,
                    details={"interval": "t interval across independent equal-size batch means",
                             "independent_batches": len(values), "batch_size": batch_size})


def select_threshold(train, validation, *, known_propensity=None, learner="forest", seed=42,
                     additional_cost=0.0, clip=0.02):
    """Fit on train. Maximize validation DR value over a prespecified training-score grid."""
    base = fit_policy(train, learner=learner, seed=seed, max_fraction=1, additional_cost=additional_cost)
    validation_effect, _ = _evaluation_scores(base, validation, known_propensity, clip)
    training_scores = base.scores(train.x)
    val_scores = base.scores(validation.x)
    candidates = []
    # Conservative tie break: first maximizing candidate, ordered by increasing reach.
    for fraction in (0., 0.1, 0.3, 0.5, 1.):
        if fraction == 0:
            threshold = np.inf
        elif fraction == 1:
            threshold = 0.
        else:
            threshold = max(0., np.quantile(training_scores, 1-fraction, method="higher"))
        actions = val_scores > threshold
        candidates.append(dict(training_fraction=fraction, threshold=float(threshold),
                               validation_value=float(np.mean(actions*validation_effect)),
                               validation_reach=float(actions.mean())))
    table = pd.DataFrame(candidates)
    best = table.loc[table.validation_value.idxmax()]
    table["selected"] = table.index == best.name
    policy = replace(base, threshold=float(best.threshold), max_fraction=float(best.training_fraction),
                     selection_ids=frozenset(validation.data[validation.unit_id]))
    return policy, table


@dataclass
class PolicyComparison:
    estimates: list
    decisions: pd.DataFrame
    selection: pd.DataFrame
    test_indices: np.ndarray
    design: dict
    learned_minus_rule: Estimate


def policy_experiment(study, rule, *, known_propensity=None, max_fraction=0.3, batch_size=25,
                      learner="forest", additional_cost=0.0, clip=0.02, seed=42, alpha=0.05):
    """Evaluate five prespecified strategies on fresh, randomly ordered, independent arrival batches.

    rule takes only the pretreatment frame and must be fixed before inspecting outcomes.
    The same augmented assignment scores and the same customers are used for every policy.
    """
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("Use a positive integer batch size.")
    n_test = int(0.3*study.n/batch_size)*batch_size
    if n_test < 2*batch_size:
        raise ValueError("Increase the study size or reduce batch size for at least two test batches.")
    # Separate the split RNG from any campaign simulated with the same public seed.
    split_seed = np.random.SeedSequence([seed, 1])
    perm = np.random.default_rng(split_seed).permutation(study.n)
    n_train = int((study.n-n_test)*5/7)
    train_ids, validation_ids, test_ids = np.split(perm, [n_train, study.n-n_test])
    train, validation, test = (study.subset(i) for i in (train_ids, validation_ids, test_ids))
    known = None if known_propensity is None else probabilities(known_propensity, study.n)
    policy, selection = select_threshold(train, validation, learner=learner, seed=seed, clip=clip,
                                         additional_cost=additional_cost,
                                         known_propensity=None if known is None else known[validation_ids])
    scores, overlap = _evaluation_scores(policy, test, None if known is None else known[test_ids], clip)
    predefined = np.asarray(rule(test.x))
    if predefined.shape != (test.n,) or not np.isin(predefined, [0, 1]).all():
        raise ValueError("The prespecified rule must return one binary decision per row.")
    prediction = policy.scores(test.x)
    decisions = pd.DataFrame({"none": np.zeros(test.n, int), "all": np.ones(test.n, int),
                              "predefined": predefined.astype(int),
                              "learned": (prediction > policy.threshold).astype(int),
                              "capacity": capacity_decisions(prediction, batch_size, max_fraction)})
    results = []
    for name in decisions:
        value = _batch_interval(name, decisions[name].to_numpy()*scores, batch_size, alpha)
        value.details.update(selected=int(decisions[name].sum()), selection_rate=float(decisions[name].mean()))
        results.append(value)
    difference = (decisions.learned-decisions.predefined).to_numpy()*scores
    paired = _batch_interval("learned minus predefined", difference, batch_size, alpha)
    paired.estimand = "Paired incremental value of learned vs predefined per eligible unit"
    design = dict(seed=seed, split_stream="SeedSequence([seed, 1])", n_train=train.n, n_validation=validation.n, n_test=test.n,
                  batch_size=batch_size, capacity=max_fraction, learner=learner,
                  additional_cost=additional_cost, known_propensity=known is not None, clip=clip, overlap=overlap,
                  confidence_level=1-alpha,
                  interval="Pointwise intervals conditional on fitted models and validation selection. Independent arrival batches are the sampling units.",
                  assumptions="Consistency, no spillovers, positivity and independent customers. Observational scores require exchangeability given X and sufficiently accurate nuisance fits for inference.")
    return PolicyComparison(results, decisions, selection, test_ids, design, paired)


def oracle_policy_values(comparison, test_effect):
    """Evaluation only. Supply the simulation CATE given information available at deployment."""
    tau = np.asarray(test_effect, dtype=float)
    if tau.shape != (len(comparison.test_indices),) or not np.isfinite(tau).all():
        raise ValueError("Supply one finite simulation CATE per test row, in test order.")
    tau = tau-comparison.design["additional_cost"]
    capped = capacity_decisions(tau, comparison.design["batch_size"], comparison.design["capacity"])
    rows = []
    for name, actions in comparison.decisions.items():
        best = capped if name == "capacity" else (tau > 0)
        value = np.mean(actions*tau)
        best_value = np.mean(best*tau)
        rows.append(dict(policy=name, expected_value=value, oracle_value=best_value,
                         regret=best_value-value, oracle_constraint="batch capacity" if name == "capacity" else "unrestricted"))
    return pd.DataFrame(rows)
