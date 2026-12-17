"""Models and loss functions.

Every importance method compares a loss before and after changing the data, so each task needs one loss:
- regression: mean squared error (MSE)
- classification: log loss on the predicted probability of class 1 (cross-entropy)
Lower loss = better model, so importance = loss after - loss before (positive = the feature helped).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import SEED

Loss = Callable[[pd.Series, np.ndarray], float]


def make_model(kind: str, task: str):
    """kind = "linear" (linear / logistic regression) or "forest" (random forest, 300 trees)."""
    if kind == "linear":
        if task == "regression":
            return LinearRegression()
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    if kind == "forest":
        if task == "regression":
            return RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
        return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    raise ValueError(f"unknown model kind {kind!r}")


def predict(model, X: pd.DataFrame) -> np.ndarray:
    """Predictions the loss is computed on: the value (regression) or P(class 1) (classification)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def loss_for(task: str) -> Loss:
    return mean_squared_error if task == "regression" else log_loss


def score(model, X: pd.DataFrame, y: pd.Series) -> float:
    """R² (regression) or accuracy (classification): to report how well the model fits."""
    return float(model.score(X, y))
