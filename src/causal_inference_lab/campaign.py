"""Discount-specific decisions built on the domain-independent policy evaluator."""
import numpy as np

from .policy import policy_experiment, oracle_policy_values
from .simulation import FEATURES, discount_profit_cate
from .study import Study


def campaign_policy_report(simulation, *, capacity=0.3, seed=42, clip=0.02):
    study = Study(simulation.observed, "offered", "profit", FEATURES, "customer_id")
    trial = policy_experiment(study, lambda x: x.price_sensitive == 1, seed=seed, max_fraction=capacity,
                              known_propensity=0.5 if simulation.config["randomized"] else None, clip=clip)
    # Only after the decisions and evaluation have been computed do we introduce the oracle.
    test = study.subset(trial.test_indices)
    effects = discount_profit_cate(test.x, simulation.config)
    oracle = oracle_policy_values(trial, effects)
    config = simulation.config
    expected_purchase = simulation.truth.tau_purchase.mean()
    gross_lift = simulation.truth.tau_gross_sales.mean()
    coupon_spend = (simulation.truth.tau_gross_sales - simulation.truth.tau_net_revenue).mean()
    net = config["gross_margin"]*gross_lift - coupon_spend - config["contact_cost"]
    if not np.isclose(net, simulation.truth.tau_profit.mean()):
        raise ArithmeticError("Simulation profit components failed to reconcile.")
    return {"configuration": config, "evaluation": trial.design, "predefined_rule": "price_sensitive == 1",
            "threshold_candidates": trial.selection.replace({np.inf: None}).to_dict("records"),
            "estimates": [r.to_dict() for r in trial.estimates],
            "paired_learned_minus_predefined": trial.learned_minus_rule.to_dict(),
            "simulation_only": {"held_out_reference": "Expected profit given test X, integrating latent U by 48-node Gaussian quadrature",
                                "policy_values": oracle.to_dict("records"),
                                "offer_to_everyone_sample_reference": dict(purchase_lift=expected_purchase,
                                      gross_sales_lift=gross_lift, margin_on_incremental_sales=config["gross_margin"]*gross_lift,
                                      coupon_expense=coupon_spend, contact_expense=config["contact_cost"], profit_lift=net)}}
