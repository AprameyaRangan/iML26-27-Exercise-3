"""Case 3: two Shapley estimators, same efficiency guarantee, different explanations."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from iml_guarantees.models import make_gbr
from iml_guarantees.utils import RESULTS, cli

ds = cli(__doc__)
Xtr, Xte, ytr, yte = ds.split()
model = make_gbr().fit(Xtr, ytr)
background, explain = Xtr.sample(100, random_state=0), Xte.sample(min(300, len(Xte)), random_state=0)

res = {}
for name, kw in {"interventional": {"data": background, "feature_perturbation": "interventional"},
                 "path_dependent": {"feature_perturbation": "tree_path_dependent"}}.items():
    ex = shap.TreeExplainer(model, **kw)
    phi = ex.shap_values(explain)
    eff_err = np.abs(phi.sum(1) + np.ravel(ex.expected_value)[0] - model.predict(explain)).max()
    res[name] = pd.Series(np.abs(phi).mean(0), index=Xte.columns)
    print(f"{name:15s} max efficiency error = {eff_err:.2e}")

df = pd.DataFrame(res)
rho = spearmanr(df["interventional"], df["path_dependent"]).statistic
df["rank_interventional"] = df["interventional"].rank(ascending=False)
df["rank_path_dependent"] = df["path_dependent"].rank(ascending=False)
df.to_csv(RESULTS / f"case3_{ds.name}.csv")
print(df.round(4)); print(f"Spearman rank correlation of mean|SHAP|: {rho:.3f}")

ax = df[["interventional", "path_dependent"]].plot.bar(figsize=(8, 4))
ax.set(ylabel="mean |SHAP|", title=f"{ds.name}: interventional vs path-dependent TreeSHAP (rho={rho:.2f})")
plt.tight_layout(); plt.savefig(RESULTS / f"case3_{ds.name}.png", dpi=150)
