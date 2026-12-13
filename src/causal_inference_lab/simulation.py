"""Seeded teaching DGPs. Oracle columns are kept OUT of observed data."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import poisson

FEATURES = ("log_prior_spend", "prior_visits", "loyal", "price_sensitive", "channel")
EFFECT_COLUMNS = {"profit": "tau_profit", "purchased": "tau_purchase", "gross_sales": "tau_gross_sales",
                  "net_revenue": "tau_net_revenue"}


@dataclass
class Simulation:
    observed: pd.DataFrame
    truth: pd.DataFrame
    config: dict


def _campaign_means(z, visits, loyal, sensitive, u, discount):
    p0 = expit(-1.5 + 0.65*z + 0.5*loyal + 0.08*(visits-4) + 0.5*u)
    uplift = (0.025 + 0.22*sensitive - 0.015*loyal) * (discount/12)
    p1 = p0 + np.minimum(uplift, np.maximum(0, 0.96-p0))
    basket = np.maximum(70 + 14*z + 6*loyal + 2*visits, 35)
    return p0, p1, basket


def discount_profit_cate(x, config, *, nodes=48):
    """Simulation-only profit effect given deployable X, integrating latent motivation."""
    u, weights = np.polynomial.hermite.hermgauss(nodes)
    z, visits, loyal, sensitive = (x[c].to_numpy()[:, None] for c in FEATURES[:4])
    p0, p1, basket = _campaign_means((z-4.2)/0.65, visits, loyal, sensitive,
                                      np.sqrt(2)*u, config["discount"])
    effect = config["gross_margin"]*basket*(p1-p0) - config["discount"]*p1 - config["contact_cost"]
    return effect @ (weights/np.sqrt(np.pi))


def population_discount_effect(config, outcome="profit", *, nodes=64):
    """Numerical expectation over the default customer distribution, independent of assignment."""
    if outcome not in EFFECT_COLUMNS:
        raise ValueError("Unknown campaign outcome.")
    roots, weights = np.polynomial.hermite.hermgauss(nodes)
    normal = np.sqrt(2)*roots
    visits = np.arange(int(poisson.ppf(1-1e-14, 4))+1)
    mass = weights[:, None, None]*weights[None, :, None]*poisson.pmf(visits, 4)/np.pi
    total = 0.0
    for loyal, prob_loyal in [(0, 0.55), (1, 0.45)]:
        for sensitive, prob_sensitive in [(0, 0.52), (1, 0.48)]:
            p0, p1, basket = _campaign_means(normal[:, None, None], visits, loyal, sensitive,
                                              normal[None, :, None], config["discount"])
            gross = basket*(p1-p0)
            coupon = config["discount"]*p1
            effects = {"purchased": p1-p0, "gross_sales": gross, "net_revenue": gross-coupon,
                       "profit": config["gross_margin"]*gross-coupon-config["contact_cost"]}
            total += prob_loyal*prob_sensitive*np.sum(mass*effects[outcome])
    return float(total)


def discount_references(sim, outcome):
    arms = {"purchased": "purchase", "gross_sales": "sales", "net_revenue": "revenue", "profit": "profit"}
    base = arms[outcome]
    return {"population_quadrature": population_discount_effect(sim.config, outcome),
            "sample_conditional_mean": float(sim.truth[EFFECT_COLUMNS[outcome]].mean()),
            "realized_sample_effect": float((sim.truth[base+"1"]-sim.truth[base+"0"]).mean())}


def simulate_discount(n=4000, *, randomized=False, seed=42, discount=12.0,
                      gross_margin=0.4, contact_cost=0.5, hidden_confounding=0.0,
                      overlap_strength=1.0):
    """One coupon offer per customer; profit includes redemption and contact cost.

    Dollars are illustrative currency units, not a calibration to a retailer.
    n customers are iid; coupon assignment is the treatment (intention to treat).
    """
    if not isinstance(n, int) or n < 20:
        raise ValueError("n must be an integer >=20.")
    pars = [discount, gross_margin, contact_cost, hidden_confounding, overlap_strength]
    if not np.isfinite(pars).all() or not 0 <= discount <= 30 or not 0 < gross_margin <= 1:
        raise ValueError("Use finite parameters, discount in [0,30], and gross_margin in (0,1].")
    if min(contact_cost, hidden_confounding, overlap_strength) < 0:
        raise ValueError("Costs, hidden confounding, and overlap strength must be nonnegative.")
    rng = np.random.default_rng(seed)
    log_spend = rng.normal(4.2, 0.65, n)
    visits = rng.poisson(4, n)
    loyal = rng.binomial(1, 0.45, n)
    sensitive = rng.binomial(1, 0.48, n)
    channel = rng.choice(["web", "app", "store"], n, p=[0.35, 0.45, 0.2])
    u = rng.normal(size=n)
    z = (log_spend-4.2)/0.65
    p0, p1, expected_basket = _campaign_means(z, visits, loyal, sensitive, u, discount)
    # Bounded symmetric noise has mean 1 and keeps every basket above the max coupon.
    basket = expected_basket * (1 + 0.1*np.tanh(rng.normal(size=n)))
    assignment_logit = overlap_strength*(0.9*z + 0.8*loyal - 0.5*sensitive + 0.3*(channel == "app"))
    e = np.full(n, 0.5) if randomized else expit(assignment_logit + hidden_confounding*u)
    a = rng.binomial(1, e)
    buy_uniform = rng.random(n)
    buy0, buy1 = (buy_uniform < p0).astype(int), (buy_uniform < p1).astype(int)
    sales0, sales1 = buy0*basket, buy1*basket
    profit0 = gross_margin*sales0
    profit1 = gross_margin*sales1 - discount*buy1 - contact_cost
    expected0 = gross_margin*expected_basket*p0
    expected1 = (gross_margin*expected_basket-discount)*p1-contact_cost
    choose = lambda zero, one: np.where(a == 1, one, zero)
    data = pd.DataFrame({"customer_id": np.arange(n), "prior_spend": np.exp(log_spend), "log_prior_spend": log_spend,
                         "prior_visits": visits, "loyal": loyal, "price_sensitive": sensitive,
                         "channel": channel, "offered": a, "purchased": choose(buy0, buy1),
                         "gross_sales": choose(sales0, sales1),
                         "net_revenue": choose(sales0, sales1-discount*buy1),
                         "profit": choose(profit0, profit1)})
    truth = pd.DataFrame({"propensity": e, "purchase0": buy0, "purchase1": buy1,
                          "sales0": sales0, "sales1": sales1, "revenue0": sales0, "revenue1": sales1-discount*buy1,
                          "profit0": profit0, "profit1": profit1,
                          "expected_profit0": expected0, "expected_profit1": expected1,
                          "tau_profit": expected1-expected0,
                          "tau_purchase": p1-p0, "tau_gross_sales": expected_basket*(p1-p0),
                          "tau_net_revenue": expected_basket*(p1-p0)-discount*p1,
                          "hidden_motivation": u})
    return Simulation(data, truth, dict(n=n, randomized=randomized, seed=seed, discount=discount,
                        gross_margin=gross_margin, contact_cost=contact_cost,
                        hidden_confounding=hidden_confounding, overlap_strength=overlap_strength))


def simulate_panel(n_units=500, *, periods=6, effect=4.0, differential_trend=0.0, seed=42):
    if not isinstance(n_units, int) or n_units < 20 or not isinstance(periods, int) or periods < 4:
        raise ValueError("Use at least 20 units and 4 periods.")
    if not np.isfinite([effect, differential_trend]).all():
        raise ValueError("Effects must be finite.")
    rng = np.random.default_rng(seed)
    group = rng.binomial(1, 0.5, n_units)
    baseline = rng.normal(30, 5, n_units) + 8*group
    unit = np.repeat(np.arange(n_units), periods)
    time = np.tile(np.arange(periods), n_units)
    g = np.repeat(group, periods)
    post = (time >= periods//2).astype(int)
    y = np.repeat(baseline, periods) + 1.5*time + differential_trend*g*time + effect*g*post
    y += rng.normal(0, 2, len(unit))
    return pd.DataFrame({"unit": unit, "time": time, "group": g, "post": post, "outcome": y})


def simulate_rdd(n=3000, *, effect=5.0, seed=42):
    if not isinstance(n, int) or n < 100 or not np.isfinite(effect):
        raise ValueError("n must be >=100 and effect finite.")
    rng = np.random.default_rng(seed)
    running = rng.uniform(-1, 1, n)
    treatment = (running >= 0).astype(int)
    outcome = 10 + 2*running + 3*running**2 + effect*treatment + rng.normal(0, 1.5, n)
    return pd.DataFrame({"score": running, "treatment": treatment, "outcome": outcome})
