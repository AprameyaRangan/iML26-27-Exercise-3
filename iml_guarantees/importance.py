"""Permutation importance (single / grouped) and drop-column (retrain) importance."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score


def permutation_importance(model, X, y, groups, n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Drop in R^2 when the columns of each group are permuted *jointly* (same row shuffle)."""
    rng = np.random.default_rng(seed)
    base = r2_score(y, model.predict(X))
    out = []
    for cols in groups:
        drops = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(X))
            Xp = X.copy()
            Xp[cols] = X[cols].to_numpy()[perm]
            drops.append(base - r2_score(y, model.predict(Xp)))
        out.append({"group": "+".join(cols), "importance": np.mean(drops), "std": np.std(drops)})
    return pd.DataFrame(out)


def drop_column_importance(make_model, Xtr, ytr, Xte, yte, groups) -> pd.DataFrame:
    """Drop in test R^2 when the model is *retrained* without the group's columns."""
    base = r2_score(yte, clone(make_model()).fit(Xtr, ytr).predict(Xte))
    out = []
    for cols in groups:
        keep = [c for c in Xtr.columns if c not in cols]
        m = clone(make_model()).fit(Xtr[keep], ytr)
        out.append({"group": "+".join(cols), "retrain_drop": base - r2_score(yte, m.predict(Xte[keep]))})
    return pd.DataFrame(out)
