import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from scipy.stats import spearmanr
from xgboost import XGBRegressor

from config import RANDOM_SEED
from src.task1_landlord.preprocessing import TARGET_COL, build_preprocessor

N_FOLDS = 5


def spearman_score(y_true, y_pred) -> float:
    return spearmanr(y_true, y_pred).correlation


SCORING = {
    "rmse": make_scorer(lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)), greater_is_better=False),
    "mae": make_scorer(mean_absolute_error, greater_is_better=False),
    "r2": make_scorer(r2_score),
    "spearman": make_scorer(spearman_score),
}


def build_model_pipeline(numeric_cols: list, categorical_cols: list, model) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", model),
        ]
    )


def make_baseline(numeric_cols: list, categorical_cols: list) -> Pipeline:
    return build_model_pipeline(numeric_cols, categorical_cols, Ridge(random_state=RANDOM_SEED))


def make_primary_model(numeric_cols: list, categorical_cols: list) -> Pipeline:
    return build_model_pipeline(
        numeric_cols, categorical_cols, HistGradientBoostingRegressor(random_state=RANDOM_SEED)
    )


def make_random_forest(numeric_cols: list, categorical_cols: list) -> Pipeline:
    return build_model_pipeline(
        numeric_cols,
        categorical_cols,
        RandomForestRegressor(n_estimators=300, random_state=RANDOM_SEED, n_jobs=-1),
    )


def make_xgboost(numeric_cols: list, categorical_cols: list) -> Pipeline:
    return build_model_pipeline(
        numeric_cols,
        categorical_cols,
        XGBRegressor(random_state=RANDOM_SEED, n_jobs=-1, verbosity=0),
    )


def cross_validate_model(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    # NumPy's matmul against macOS's Accelerate BLAS emits spurious
    # divide-by-zero/overflow/invalid-value RuntimeWarnings on Ridge's
    # X.T @ X even when the inputs and outputs are verified finite and
    # well-scaled (confirmed by hand during development) — a known
    # Accelerate false positive, not a real numerical issue here.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
        results = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING)
    summary = {
        metric: (-results[f"test_{metric}"].mean(), results[f"test_{metric}"].std())
        if metric in ("rmse", "mae")
        else (results[f"test_{metric}"].mean(), results[f"test_{metric}"].std())
        for metric in SCORING
    }
    return pd.DataFrame(summary, index=["mean", "std"]).T
