"""ICE / PDP curves computed by hand (no sklearn display API)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def ice_curves(model, X: pd.DataFrame, feature: str, n_grid: int = 25, n_rows: int = 200, seed: int = 0):
    """Return (grid, curves) where curves has shape (n_rows, len(grid))."""
    grid = np.unique(np.quantile(X[feature], np.linspace(0.05, 0.95, n_grid)))
    rows = X.sample(min(n_rows, len(X)), random_state=seed)
    curves = np.empty((len(rows), len(grid)))
    for j, g in enumerate(grid):
        Xg = rows.copy()
        Xg[feature] = g
        curves[:, j] = model.predict(Xg)
    return grid, curves


def summarize(curves: np.ndarray) -> dict[str, float]:
    """pdp_range: size of the average effect. ice_range: average size of the individual effects."""
    pdp = curves.mean(axis=0)
    return {
        "pdp_range": float(np.ptp(pdp)),
        "ice_range": float(np.mean(np.ptp(curves, axis=1))),
    }
