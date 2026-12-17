"""Sanity checks: the methods reproduce the lecture's synthetic examples (Week 5), where the truth is known."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from iml_guarantees.data import add_noise_features, load, split
from iml_guarantees.importance import cfi, conditional_sample, loco, pfi


def lecture_example(n=2000, seed=0):
    """Week 5 extrapolation example: y = x3 + noise; x1, x2 highly correlated, irrelevant for y; x4 noise."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    X = pd.DataFrame({"x1": x1, "x2": x1 + rng.normal(scale=0.1, size=n),
                      "x3": rng.normal(size=n), "x4": rng.normal(size=n)})
    y = X["x3"] + rng.normal(scale=0.1, size=n)
    return X, y


def imp(table, feature):
    return table.set_index("feature").loc[feature, "importance"]


@pytest.fixture
def fitted():
    X, y = lecture_example()
    # A model that uses x1 and x2 with opposite signs, as in the lecture: f(x) = 0.3 x1 - 0.3 x2 + x3
    model = LinearRegression()
    model.fit(X, y)
    model.coef_ = np.array([0.3, -0.3, 1.0, 0.0])
    model.intercept_ = 0.0
    return model, X, y


def test_pfi_extrapolates_but_cfi_does_not(fitted):
    model, X, y = fitted
    p = pfi(model, X, y, mean_squared_error)
    c = cfi(model, X, y, mean_squared_error)
    assert imp(p, "x1") > 0.05          # PFI: x1 looks relevant (extrapolation)
    assert abs(imp(c, "x1")) < 0.01      # CFI: x1 adds nothing given x2
    assert imp(p, "x3") > 1.0 and imp(c, "x3") > 1.0  # the real feature is important for both


def test_unused_feature_gets_zero(fitted):
    model, X, y = fitted
    assert imp(pfi(model, X, y, mean_squared_error), "x4") == pytest.approx(0, abs=1e-12)
    assert imp(cfi(model, X, y, mean_squared_error), "x4") == pytest.approx(0, abs=1e-12)


def test_loco_refit_compensates_for_correlated_feature():
    X, y = lecture_example()
    X["x5"] = X["x3"] + np.random.default_rng(1).normal(scale=0.05, size=len(X))  # near copy of x3
    X_tr, X_te, y_tr, y_te = X[:1500], X[1500:], y[:1500], y[1500:]
    model = LinearRegression().fit(X_tr, y_tr)
    t = loco(model, X_tr, y_tr, X_te, y_te, mean_squared_error, groups={"x3": ["x3"], "x3+x5": ["x3", "x5"]})
    assert imp(t, "x3") < 0.05           # dropping x3 alone: the refit model uses x5 instead
    assert imp(t, "x3+x5") > 0.5         # dropping both: the information is really gone


def test_conditional_sample_keeps_dependence():
    X, _ = lecture_example()
    new = conditional_sample(X, "x1", np.random.default_rng(0))
    assert np.corrcoef(new, X["x2"])[0, 1] > 0.99


def test_datasets_load_offline():
    for name, task in [("diabetes", "regression"), ("breast_cancer", "classification")]:
        X, y, t = load(name)
        assert t == task and len(X) == len(y) > 400
    X, y, task = load("diabetes")
    s = split("diabetes", add_noise_features(X), y, task, train_size=100)
    assert len(s.X_train) == 100 and "noise2" in s.X_train.columns
