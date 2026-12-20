from iml_guarantees.data import make_synthetic
from iml_guarantees.effects import ice_curves, summarize
from iml_guarantees.importance import permutation_importance
from iml_guarantees.models import make_hgb


def test_pipeline_on_synthetic():
    ds = make_synthetic(n=800)
    Xtr, Xte, ytr, yte = ds.split()
    m = make_hgb().fit(Xtr, ytr)
    grid, curves = ice_curves(m, Xte, "x1", n_grid=10, n_rows=50)
    assert curves.shape == (50, len(grid))
    s = summarize(curves)
    assert s["ice_range"] > s["pdp_range"]  # x1 only acts through an interaction
    imp = permutation_importance(m, Xte, yte, [["x1"], ["w1", "w2"]], n_repeats=3)
    assert len(imp) == 2
