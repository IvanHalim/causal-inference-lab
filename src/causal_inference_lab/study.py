"""Explicit, validated column roles. No outcome inference or silent row dropping."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Study:
    data: pd.DataFrame
    treatment: str
    outcome: str
    covariates: tuple[str, ...] | list[str]
    unit_id: str | None = None

    def __post_init__(self):
        self.covariates = tuple(self.covariates)
        roles = [self.treatment, self.outcome, *self.covariates]
        if self.unit_id:
            roles.append(self.unit_id)
        if len(roles) != len(set(roles)):
            raise ValueError("Treatment, outcome, covariates, and unit ID must be distinct columns.")
        if not self.data.columns.is_unique:
            raise ValueError("Duplicate column names are not allowed.")
        missing = set(roles) - set(self.data.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        self.data = self.data.copy(deep=True).reset_index(drop=True)
        if self.data[roles].isna().any().any():
            raise ValueError("Selected columns contain missing values. Resolve them explicitly before analysis.")
        if self.unit_id and self.data[self.unit_id].duplicated().any():
            raise ValueError("Unit IDs must be unique: cross-sectional methods assume independent units.")
        for name in [self.treatment, self.outcome]:
            if not pd.api.types.is_numeric_dtype(self.data[name]):
                raise ValueError(f"{name} must be numeric.")
        if set(self.data[self.treatment].unique()) != {0, 1}:
            raise ValueError("Treatment must contain both 0 and 1 and no other values.")
        if self.data[self.treatment].value_counts().min() < 2:
            raise ValueError("At least two observations per treatment arm are required.")
        for name in [self.outcome, *self.covariates]:
            s = self.data[name]
            if pd.api.types.is_numeric_dtype(s) and not np.isfinite(s.to_numpy(dtype=float)).all():
                raise ValueError(f"{name} contains nonfinite values.")
            if not pd.api.types.is_numeric_dtype(s) and not all(isinstance(v, str) for v in s):
                raise ValueError(f"Categorical covariate {name} must contain strings.")

    @property
    def x(self):
        return self.data.loc[:, list(self.covariates)]

    @property
    def a(self):
        return self.data[self.treatment].to_numpy(dtype=int)

    @property
    def y(self):
        return self.data[self.outcome].to_numpy(dtype=float)

    @property
    def n(self):
        return len(self.data)

    def subset(self, indices):
        return Study(self.data.iloc[indices], self.treatment, self.outcome, self.covariates, self.unit_id)
