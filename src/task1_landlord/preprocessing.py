import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import RANDOM_SEED

TARGET_COL = "PctSuccessfulCompanies"
REPORT_LABEL_COL = "GoodLandlord"
ID_COL = "LandLordID"

CATEGORICAL_COLS = ["PreferredIndustry", "LandlordOriginCity", "LandlordOriginCountry"]

# Columns with >5% nulls (per EDA on the feature table) get an explicit
# "_was_missing" indicator before imputation, so the model/SHAP can tell
# whether missingness itself carries signal, rather than silently filling it.
MISSING_FLAG_THRESHOLD = 0.05


def add_missing_flags(df: pd.DataFrame, exclude: set) -> pd.DataFrame:
    df = df.copy()
    null_rates = df.isna().mean()
    for col in null_rates[null_rates > MISSING_FLAG_THRESHOLD].index:
        if col in exclude:
            continue
        df[f"{col}_was_missing"] = df[col].isna().astype(int)
    return df


def get_feature_columns(df: pd.DataFrame) -> tuple[list, list]:
    exclude = {ID_COL, TARGET_COL, REPORT_LABEL_COL}
    categorical = [c for c in CATEGORICAL_COLS if c in df.columns]
    numeric = [
        c
        for c in df.columns
        if c not in exclude and c not in categorical and not c.endswith("_was_missing")
    ]
    missing_flags = [c for c in df.columns if c.endswith("_was_missing")]
    return numeric + missing_flags, categorical


def build_preprocessor(numeric_cols: list, categorical_cols: list) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ]
    )


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    exclude = {ID_COL, TARGET_COL, REPORT_LABEL_COL}
    return add_missing_flags(df, exclude=exclude)


def split_landlords(df: pd.DataFrame, test_size: float = 0.2):
    """Splits by LandLordID — trivially leakage-safe since the table is
    already one row per landlord (all company-level aggregation happened
    upstream in labeling.py/features.py)."""
    strata = pd.qcut(df[TARGET_COL], q=5, duplicates="drop")
    return train_test_split(df, test_size=test_size, random_state=RANDOM_SEED, stratify=strata)
