"""Case 4: models with (almost) equal test score give different explanations (Rashomon effect)."""
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from iml_guarantees.effects import ice_curves
from iml_guarantees.importance import permutation_importance
from iml_guarantees.models import make_hgb, make_mlp, make_rf
from iml_guarantees.utils import RESULTS, cli

ds = cli(__doc__)
Xtr, Xte, ytr, yte = ds.split()
models = {"hgb": make_hgb(), "rf": make_rf(), "mlp": make_mlp()}
imps, scores = {}, {}
for n, m in models.items():
    m.fit(Xtr, ytr)
    scores[n] = r2_score(yte, m.predict(Xte))
    imps[n] = permutation_importance(m, Xte, yte, [[c] for c in Xte.columns], n_repeats=5).set_index("group")["importance"]
imp = pd.DataFrame(imps)
print("Test R2:", {k: round(v, 3) for k, v in scores.items()})
print(imp.round(4)); print("Spearman between importance rankings:"); print(imp.corr(method="spearman").round(3))
imp.to_csv(RESULTS / f"case4_{ds.name}.csv")

f = imp.drop(columns=[]).mean(axis=1).idxmax()  # feature with highest average importance
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for n, m in models.items():
    grid, c = ice_curves(m, Xte, f)
    pdp = c.mean(0)
    axes[0].plot(grid, pdp - pdp.mean(), label=f"{n} (R2={scores[n]:.3f})")
axes[0].set(xlabel=f, ylabel="centered PDP", title=f"{ds.name}: PDP of '{f}'"); axes[0].legend()
imp.plot.bar(ax=axes[1], title="Permutation importance"); axes[1].set_ylabel("drop in R$^2$")
fig.tight_layout(); fig.savefig(RESULTS / f"case4_{ds.name}.png", dpi=150)
