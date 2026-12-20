"""Case 1: a flat PDP does not mean the model ignores the feature (converse of 'unused => flat PDP')."""
import matplotlib.pyplot as plt
import pandas as pd

from iml_guarantees.effects import ice_curves, summarize
from iml_guarantees.importance import permutation_importance
from iml_guarantees.models import make_hgb
from iml_guarantees.utils import RESULTS, cli

ds = cli(__doc__)
Xtr, Xte, ytr, yte = ds.split()
model = make_hgb().fit(Xtr, ytr)

perm = permutation_importance(model, Xte, yte, [[c] for c in Xte.columns]).set_index("group")["importance"]
rows, store = [], {}
for f in Xte.columns:
    grid, curves = ice_curves(model, Xte, f)
    store[f] = (grid, curves)
    rows.append({"feature": f, **summarize(curves), "perm_importance": perm[f]})
df = pd.DataFrame(rows).set_index("feature")
df["flatness_ratio"] = df["pdp_range"] / (df["ice_range"] + 1e-12)  # small => PDP hides the ICE curves
df.sort_values("flatness_ratio").to_csv(RESULTS / f"case1_{ds.name}.csv")
print(df.sort_values("flatness_ratio").round(4))

# Most 'hidden' feature among those that matter (above-median permutation importance).
cand = df[df["perm_importance"] >= df["perm_importance"].median()]
f = cand["flatness_ratio"].idxmin()
grid, curves = store[f]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(grid, curves.T, color="grey", alpha=0.15)
ax.plot(grid, curves.mean(0), color="red", lw=3, label="PDP (average)")
ax.set(xlabel=f, ylabel="prediction", title=f"{ds.name}: PDP of '{f}' hides individual effects")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / f"case1_{ds.name}.png", dpi=150)
