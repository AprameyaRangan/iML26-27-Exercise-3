from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_hgb():
    return HistGradientBoostingRegressor(random_state=0)


def make_rf():
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=0)


def make_gbr():
    """Plain GradientBoostingRegressor: supported by shap.TreeExplainer."""
    return GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=0)


def make_mlp():
    net = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=500, random_state=0),
    )
    return TransformedTargetRegressor(regressor=net, transformer=StandardScaler())
