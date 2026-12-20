"""Case 2: permutation importance ~ 0 does not mean the model does not rely on the information."""
import matplotlib.pyplot as plt
import pandas as pd

from iml_guarantees.importance import drop_column_importance, permutation_importance
from iml_guarantees.models import make_rf
from iml_guarantees.utils import RESULTS, cli

ds = cli(__doc__)
Xtr, Xte, ytr, yte = ds.split()
model = make_rf().fit(Xtr, ytr)

singles = [[c] for c in Xte.columns]
groups = singles + ds.corr_groups
perm = permutation_importance(model, Xte, yte, groups)
drop = drop_column_importance(make_rf, Xtr, ytr, Xte, yte, groups)
df = perm.merge(drop, on="group")
df.to_csv(RESULTS / f"case2_{ds.name}.csv", index=False)
print(df.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4))
df.set_index("group")[["importance", "retrain_drop"]].plot.bar(ax=ax)
ax.set(ylabel="drop in R$^2$", title=f"{ds.name}: single vs. grouped features")
fig.tight_layout()
fig.savefig(RESULTS / f"case2_{ds.name}.png", dpi=150)
