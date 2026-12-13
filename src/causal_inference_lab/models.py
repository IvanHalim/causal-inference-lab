"""Small sklearn nuisance models; preprocessing is fit only on training rows."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor


def transformer(x):
    numeric = [c for c in x if pd.api.types.is_numeric_dtype(x[c])]
    categorical = [c for c in x if c not in numeric]
    return ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ], remainder="drop")


def outcome_model(x, learner="linear", seed=42):
    if learner == "linear":
        model = LinearRegression()
    elif learner == "forest":
        model = RandomForestRegressor(n_estimators=100, min_samples_leaf=20,
                                      max_depth=7, random_state=seed, n_jobs=1)
    else:
        raise ValueError("learner must be 'linear' or 'forest'.")
    return make_pipeline(transformer(x), model)


def propensity_model(x):
    return make_pipeline(transformer(x), LogisticRegression(C=10.0, max_iter=2000, solver="lbfgs"))


@dataclass
class TLearner:
    zero: object
    one: object
    covariates: tuple

    def predict(self, x):
        return self.one.predict(x[list(self.covariates)]) - self.zero.predict(x[list(self.covariates)])


def fit_tlearner(study, learner="linear", seed=42):
    if not study.covariates:
        raise ValueError("At least one pretreatment covariate is required for adjustment.")
    m0, m1 = outcome_model(study.x, learner, seed), outcome_model(study.x, learner, seed)
    m0.fit(study.x.loc[study.a == 0], study.y[study.a == 0])
    m1.fit(study.x.loc[study.a == 1], study.y[study.a == 1])
    return TLearner(m0, m1, study.covariates)


def probabilities(e, n):
    e = np.full(n, e, dtype=float) if np.isscalar(e) else np.asarray(e, dtype=float)
    if e.shape != (n,) or not np.isfinite(e).all() or np.any((e <= 0) | (e >= 1)):
        raise ValueError("Assignment probabilities must be finite, strictly between 0 and 1, and match rows.")
    return e


def validate_clip(clip):
    if not np.isfinite(clip) or not 0 <= clip < 0.5:
        raise ValueError("clip must be in [0, 0.5).")


def bounded_propensity(raw, clip):
    validate_clip(clip)
    e = np.clip(raw, clip, 1-clip)
    if np.any((e <= 0) | (e >= 1)):
        raise ValueError("Unclipped weights require probabilities strictly between 0 and 1.")
    return e
