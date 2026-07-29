import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from scipy.stats import loguniform, randint, spearmanr, uniform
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


# RandomizedSearchCV param distributions, keyed to match the model_pipelines
# dict names used in the notebook/pipeline comparison tables. Prefixed
# "model__" for the pipeline step (see build_model_pipeline).
PARAM_DISTRIBUTIONS = {
    "Ridge (baseline)": {"model__alpha": loguniform(1e-3, 1e3)},
    "HistGBM (primary)": {
        "model__max_iter": randint(50, 400),
        "model__max_leaf_nodes": randint(15, 127),
        "model__learning_rate": loguniform(1e-2, 3e-1),
        "model__l2_regularization": loguniform(1e-4, 1e1),
        "model__min_samples_leaf": randint(5, 100),
    },
    "RandomForest": {
        "model__n_estimators": randint(100, 600),
        "model__max_depth": randint(3, 30),
        "model__min_samples_leaf": randint(1, 50),
        "model__max_features": uniform(0.3, 0.7),
    },
    "XGBoost": {
        "model__n_estimators": randint(50, 500),
        "model__max_depth": randint(2, 12),
        "model__learning_rate": loguniform(1e-2, 3e-1),
        "model__subsample": uniform(0.5, 0.5),
        "model__colsample_bytree": uniform(0.5, 0.5),
        "model__reg_alpha": loguniform(1e-4, 1e1),
        "model__reg_lambda": loguniform(1e-4, 1e1),
    },
}


def tune_model(
    pipeline: Pipeline, param_distributions: dict, df: pd.DataFrame, n_iter: int = 25, cv: int = 3
) -> tuple[dict, Pipeline]:
    """RandomizedSearchCV over a pipeline's hyperparameters. Returns the best
    params found and the already-fitted best estimator. The search's own cv
    score is not used for reporting — cross_validate_model on a fresh
    pipeline built from best_params is used instead, for a fair apples-to-
    apples comparison against the untuned baseline table.

    No n_jobs=-1 on the search itself: RandomForest/XGBoost already
    parallelize internally (n_jobs=-1 in their make_* factories), so nesting
    would oversubscribe CPUs, and worker processes don't inherit the
    warnings filter below (letting the benign Accelerate matmul warning
    leak through for Ridge)."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    search = RandomizedSearchCV(
        pipeline,
        param_distributions,
        n_iter=n_iter,
        cv=KFold(n_splits=cv, shuffle=True, random_state=RANDOM_SEED),
        scoring="r2",
        random_state=RANDOM_SEED,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)
        search.fit(X, y)
    return search.best_params_, search.best_estimator_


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
