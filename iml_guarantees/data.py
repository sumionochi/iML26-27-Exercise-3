"""Datasets and train/test splits.

Both datasets ship with scikit-learn, so everything runs offline:

- Diabetes (Efron et al., 2004): 442 patients, 10 features, target = disease progression after one year
  (regression). s1 (total cholesterol) and s2 (LDL cholesterol) are strongly correlated (r = 0.90).
- Breast Cancer Wisconsin (Street et al., 1993): 569 tumours, 30 features, target = benign (1) or
  malignant (0). Radius, perimeter and area describe the same tumour size (r > 0.99).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

SEED = 0


@dataclass
class Split:
    """A dataset split into train and test data, plus what kind of task it is."""

    name: str
    task: str  # "regression" or "classification"
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load(name: str) -> tuple[pd.DataFrame, pd.Series, str]:
    """Return (X, y, task) for "diabetes" or "breast_cancer"."""
    if name == "diabetes":
        d = load_diabetes(as_frame=True)
        return d.data, d.target, "regression"
    if name == "breast_cancer":
        d = load_breast_cancer(as_frame=True)
        return d.data, d.target, "classification"
    raise ValueError(f"unknown dataset {name!r}")


def add_noise_features(X: pd.DataFrame, n: int = 3, seed: int = SEED) -> pd.DataFrame:
    """Add n columns of pure random noise ("noise0", "noise1", ...).

    They are independent of y and of every other feature, so we KNOW their true importance is 0.
    That makes them a control: any importance a method gives them is an artefact.
    """
    rng = np.random.default_rng(seed)
    X = X.copy()
    for k in range(n):
        X[f"noise{k}"] = rng.normal(size=len(X))
    return X


def split(
    name: str,
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    test_size: float = 0.3,
    train_size: int | float | None = None,
    seed: int = SEED,
) -> Split:
    """Split into train and test data. A small train_size (e.g. 100 rows) makes models overfit."""
    stratify = y if task == "classification" else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=None if train_size else test_size, train_size=train_size,
        random_state=seed, stratify=stratify,
    )
    return Split(name, task, X_tr, X_te, y_tr, y_te)
