"""The three feature importance methods of Week 5: PFI, CFI and LOCO.

All three answer "how much worse does the model get without the information in feature j?", but they
remove the information in different ways, and that is exactly why their guarantees differ:

| Method | How feature j is "removed"                          | Refit? | Lecture guarantee (Week 5)                   |
| ------ | --------------------------------------------------- | ------ | -------------------------------------------- |
| PFI    | shuffle column j (breaks its link to y AND to x_-j) | no     | PFI_j != 0  =>  model relies on x_j          |
| CFI    | resample x_j given the other features x_-j          | no     | x_j indep. of y given x_-j  =>  CFI_j = 0    |
| LOCO   | drop column j and train a new model without it     | yes    | approx.: does the LEARNER need x_j?          |
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from .data import SEED
from .models import Loss, predict


def _summary(scores: dict[str, list[float]], method: str) -> pd.DataFrame:
    rows = [{"feature": f, "method": method, "importance": np.mean(s), "std": np.std(s)} for f, s in scores.items()]
    return pd.DataFrame(rows)


def pfi(model, X: pd.DataFrame, y: pd.Series, loss: Loss, features=None, n_repeats: int = 10, seed: int = SEED):
    """Permutation Feature Importance (Breiman, 2001; Fisher et al., 2019).

    Shuffle column j, keep everything else, measure how much the loss goes up. Repeated n_repeats
    times because one random shuffle is noisy. Use TEST data to ask "what helps the model generalize";
    TRAIN data also shows what the model memorised.
    """
    rng = np.random.default_rng(seed)
    base = loss(y, predict(model, X))
    scores = {}
    for j in features or X.columns:
        scores[j] = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[j] = rng.permutation(X[j].to_numpy())
            scores[j].append(loss(y, predict(model, X_perm)) - base)
    return _summary(scores, "PFI")


def conditional_sample(X: pd.DataFrame, j: str, rng: np.random.Generator) -> np.ndarray:
    """Draw new values for x_j that still fit the other features x_-j.

    Simple version: predict x_j from x_-j with a linear regression, then add the residuals in shuffled
    order: x~_j = E[x_j | x_-j] + permuted residual. The new values keep the part of x_j that x_-j
    explains and only scramble the rest. Assumes the dependence is (roughly) linear: a limitation to
    mention in the README.
    """
    others = [c for c in X.columns if c != j]
    fitted = LinearRegression().fit(X[others], X[j]).predict(X[others])
    residuals = X[j].to_numpy() - fitted
    return fitted + rng.permutation(residuals)


def cfi(model, X: pd.DataFrame, y: pd.Series, loss: Loss, features=None, n_repeats: int = 10, seed: int = SEED):
    """Conditional Feature Importance (Strobl et al., 2008; König et al., 2021).

    Like PFI, but x_j is resampled conditionally on the other features, so no impossible data points
    are created. Measures the UNIQUE information x_j adds on top of x_-j.
    """
    rng = np.random.default_rng(seed)
    base = loss(y, predict(model, X))
    scores = {}
    for j in features or X.columns:
        scores[j] = []
        for _ in range(n_repeats):
            X_cond = X.copy()
            X_cond[j] = conditional_sample(X, j, rng)
            scores[j].append(loss(y, predict(model, X_cond)) - base)
    return _summary(scores, "CFI")


def loco(model, X_train, y_train, X_test, y_test, loss: Loss, groups: dict[str, list[str]] | None = None):
    """Leave One Covariate Out (Lei et al., 2018).

    Train a NEW model without feature j (or without a whole group of features) and compare its test
    loss with the full model. groups maps a name to the columns to drop together, e.g.
    {"size": ["mean radius", "mean perimeter", "mean area"]}. Default: every feature on its own.
    Deterministic for a fixed model seed, so there are no repeats (std = 0).
    """
    groups = groups or {c: [c] for c in X_train.columns}
    base = loss(y_test, predict(model, X_test))
    scores = {}
    for name, cols in groups.items():
        keep = [c for c in X_train.columns if c not in cols]
        reduced = clone(model).fit(X_train[keep], y_train)
        scores[name] = [loss(y_test, predict(reduced, X_test[keep])) - base]
    return _summary(scores, "LOCO")
