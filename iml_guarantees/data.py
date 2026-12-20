"""Dataset loaders. Every loader returns a numeric feature table and a numeric target."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SEED = 0


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: pd.Series
    # Groups of features that are (nearly) redundant with each other.
    corr_groups: list[list[str]] = field(default_factory=list)

    def split(self, test_size: float = 0.25, seed: int = SEED):
        return train_test_split(self.X, self.y, test_size=test_size, random_state=seed)


def load_abalone() -> Dataset:
    """Abalone (OpenML 183): predict number of rings from physical measurements."""
    from sklearn.datasets import fetch_openml

    X, y = fetch_openml(data_id=183, as_frame=True, return_X_y=True, data_home=str(DATA_DIR))
    X = pd.get_dummies(X, dtype=float)
    X.columns = [str(c) for c in X.columns]
    weights = [c for c in X.columns if "weight" in c.lower()]
    size = [c for c in X.columns if c.lower() in {"length", "diameter"}]
    return Dataset("abalone", X, pd.to_numeric(y).astype(float), [g for g in (weights, size) if len(g) > 1])


def load_california() -> Dataset:
    """California housing: predict median house value."""
    from sklearn.datasets import fetch_california_housing

    b = fetch_california_housing(as_frame=True, data_home=str(DATA_DIR))
    groups = [["Latitude", "Longitude"], ["AveRooms", "AveBedrms"]]
    return Dataset("california", b.data.astype(float), b.target.astype(float), groups)


def make_synthetic(n: int = 3000, seed: int = SEED) -> Dataset:
    """Offline fallback used by the tests: has an interaction and a redundant pair."""
    rng = np.random.default_rng(seed)
    x1, x2, x3, w1 = rng.normal(size=(4, n))
    w2 = w1 + 0.05 * rng.normal(size=n)
    y = x1 * x2 + x3 + 2 * w1 + w2 + 0.3 * rng.normal(size=n)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "w1": w1, "w2": w2})
    return Dataset("synthetic", X, pd.Series(y), [["w1", "w2"]])


LOADERS = {"abalone": load_abalone, "california": load_california, "synthetic": make_synthetic}
