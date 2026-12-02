import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from causal_inference_lab import Study


@pytest.fixture
def linear_study():
    rng = np.random.default_rng(91)
    x = rng.normal(size=1400)
    a = rng.binomial(1, expit(0.6*x))
    y = 3+2*x+a*(2+0.4*x)+rng.normal(scale=0.5, size=len(x))
    return Study(pd.DataFrame({"id": np.arange(len(x)), "x": x, "a": a, "y": y}), "a", "y", ["x"], "id")
