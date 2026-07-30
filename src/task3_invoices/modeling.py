import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import RANDOM_SEED

N_FOLDS = 5
TARGET_COL = "dollar_churn"

NUMERIC_COLS = [
    "n_invoices_trailing",
    "total_revenue_trailing",
    "mean_invoice_amount",
    "customer_tenure_days",
    "days_since_last_invoice",
    "interval_confidence",
]
CATEGORICAL_COLS = ["inferred_interval"]


def spearman_score(y_true, y_pred) -> float:
    return spearmanr(y_true, y_pred).correlation


SCORING = {
    "rmse": make_scorer(lambda yt, yp: np.sqrt(mean_squared_error(yt, yp)), greater_is_better=False),
    "mae": make_scorer(mean_absolute_error, greater_is_better=False),
    "r2": make_scorer(r2_score),
    "spearman": make_scorer(spearman_score),
}


def build_preprocessor(numeric_cols: list, categorical_cols: list) -> ColumnTransformer:
    numeric_pipeline = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    transformers = [("numeric", numeric_pipeline, numeric_cols)]
    if categorical_cols:
        transformers.append(("categorical", categorical_pipeline, categorical_cols))
    return ColumnTransformer(transformers)


def build_model_pipeline(numeric_cols: list, categorical_cols: list, model) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor(numeric_cols, categorical_cols)), ("model", model)])


def make_baseline(numeric_cols: list, categorical_cols: list) -> Pipeline:
    return build_model_pipeline(numeric_cols, categorical_cols, Ridge(random_state=RANDOM_SEED))


def make_primary_model(numeric_cols: list, categorical_cols: list) -> Pipeline:
    return build_model_pipeline(
        numeric_cols, categorical_cols, HistGradientBoostingRegressor(random_state=RANDOM_SEED)
    )


def cross_validate_model(pipeline: Pipeline, df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df[TARGET_COL]
    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    # Same benign Accelerate-BLAS matmul warning suppression as Task 1's
    # modeling.py (confirmed there, by hand, to be a false positive).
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


def run_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Compares HistGBM with vs. without the inferred interval features
    (inferred_interval, interval_confidence), on identical CV folds — this
    comparison is Task 3's actual deliverable: does the inferred interval
    improve the churn model enough to substitute for the missing real one?"""
    numeric_without = [c for c in NUMERIC_COLS if c != "interval_confidence"]

    with_interval = make_primary_model(NUMERIC_COLS, CATEGORICAL_COLS)
    without_interval = make_primary_model(numeric_without, [])

    results = {
        "with_interval": cross_validate_model(with_interval, df)["mean"],
        "without_interval": cross_validate_model(without_interval, df)["mean"],
    }
    return pd.DataFrame(results).T
