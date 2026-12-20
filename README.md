# iML Exercise 3 · Limits of theoretical guarantees of explanation methods

Explanation methods come with guarantees (e.g. Shapley efficiency, "an unused feature has no effect").
This project tests whether the **converse** holds on **real datasets** and where the guarantees stop being informative.

## Datasets

| Dataset | Target | Why interesting |
|---|---|---|
| [Abalone, OpenML 183](https://www.openml.org/d/183) | number of rings (age) | four nearly redundant weight features |
| [California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) | median house value | spatially and structurally correlated features |

`--dataset synthetic` runs every script offline on generated data (used by the tests).

## Cases

| # | Script | Guarantee / belief | What we test |
|---|---|---|---|
| 1 | `case1_flat_pdp.py` | an ignored feature has a flat PDP | does the PDP represent the individual (ICE) effects? (partly: it understates them on Abalone) |
| 2 | `case2_perm_importance.py` | permutation importance measures how much the model relies on a feature | high importance => information necessary? (no: redundant features) |
| 3 | `case3_shap_variants.py` | SHAP efficiency: attributions sum to prediction minus baseline | same guarantee => same explanation? (no: estimators differ) |
| 4 | `case4_same_score_different_story.py` | a well-fitting model is faithfully explained | same test R² => same explanation? (no: models differ in magnitude and top rank) |

## Findings

**Case 1 (flat PDP).** On California Housing the converse of "unused => flat PDP" holds: features with small PDP ranges (Population, AveBedrms) also have low permutation importance, and all flatness ratios (PDP range / mean ICE range) lie between 0.69 and 0.98. On Abalone the PDP understates individual effects: for Viscera_weight the PDP range is 0.60 but the mean ICE range is 1.29 (ratio 0.47), and for Sex_I it is 0.22 vs 0.60. This is not a flat-PDP/high-importance case (permutation importance of Viscera_weight is only 0.04). Part of the ICE spread may come from extrapolation, because Viscera_weight is strongly correlated with the other weights and ICE curves create unrealistic feature combinations.

![](results/case1_abalone.png)

**Case 2 (permutation importance).** On Abalone, permuting Shell_weight lowers R² by 1.56, yet retraining a random forest without it lowers test R² by only 0.014, because the other weight features carry the same information. Permuting all four weight features together gives a drop of 0.95, versus 0.19 when retraining without them. High permutation importance therefore measures how much this fitted model relies on a feature, not whether the information is necessary. Permuting one of several correlated features also creates unrealistic rows, which inflates the drop.

![](results/case2_abalone.png)

**Case 3 (SHAP variants).** On California Housing both interventional and path-dependent TreeSHAP satisfy efficiency (max error 3e-8 and 7e-15), but the explanations differ: interventional SHAP ranks Latitude (0.63), Longitude (0.53), MedInc (0.45), whereas path-dependent SHAP ranks MedInc (0.47), Latitude (0.46), Longitude (0.37). The Spearman correlation of the two rankings is 0.93, so the disagreement is moderate: it concerns the top features and the size of the location attributions. A plausible reason is the strong correlation between Latitude and Longitude, which the two estimators treat differently (not tested here).

![](results/case3_california.png)

**Case 4 (same score, different story).** On California Housing a random forest (test R² 0.794) and an MLP (0.787) have nearly the same score, but the permutation importance of Latitude is 0.37 vs 2.16 and of Longitude 0.27 vs 1.76, and the top feature differs (MedInc for the forest, Latitude for the MLP). The gradient boosting model (R² 0.835) also ranks Latitude first. Rankings are still broadly similar (Spearman 0.88-0.98), so the models disagree on magnitude and top rank, not on everything. Results are from a single split and seed.
The centered PDPs of Latitude agree in direction (all decrease with latitude) but differ in size and shape: the MLP's curve spans roughly 2.9 units, almost linearly, the forest's only about 1.0, and the gradient boosting curve lies in between with a bump near latitude 34.
![](results/case4_california.png)

## Reproduce

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m scripts.case1_flat_pdp --dataset california
python -m scripts.case1_flat_pdp --dataset abalone
python -m scripts.case2_perm_importance --dataset abalone
python -m scripts.case3_shap_variants --dataset california
python -m scripts.case4_same_score_different_story --dataset california
```
All seeds are fixed (0); outputs (CSV + PNG) are written to `results/`. The first run downloads the data into `data/`.

## Layout
`iml_guarantees/` loaders, models, ICE/PDP, importance · `scripts/` one script per case · `tests/` smoke test · `results/` outputs