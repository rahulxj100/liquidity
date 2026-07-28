import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from config import REPORTS_FIGURES
from src.task1_landlord.preprocessing import TARGET_COL


def clean_feature_name(name: str) -> str:
    return name.split("__", 1)[-1]


def compute_shap_values(pipeline: Pipeline, X_df: pd.DataFrame):
    """Runs TreeExplainer on the fitted HistGBM step, returning the SHAP
    values aligned to the transformed feature matrix and its column names."""
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    X_transformed = preprocessor.transform(X_df)
    feature_names = [clean_feature_name(n) for n in preprocessor.get_feature_names_out()]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_transformed)

    return shap_values, X_transformed, feature_names


def plot_summary(shap_values, X_transformed, feature_names, save_as: str = None):
    plt.figure()
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, show=False)
    if save_as:
        REPORTS_FIGURES.mkdir(parents=True, exist_ok=True)
        plt.savefig(REPORTS_FIGURES / save_as, bbox_inches="tight", dpi=150)
    plt.show()


def plot_dependence(shap_values, X_transformed, feature_names, feature: str, save_as: str = None):
    plt.figure()
    shap.dependence_plot(feature, shap_values, X_transformed, feature_names=feature_names, show=False)
    if save_as:
        REPORTS_FIGURES.mkdir(parents=True, exist_ok=True)
        plt.savefig(REPORTS_FIGURES / save_as, bbox_inches="tight", dpi=150)
    plt.show()


def top_features_by_mean_abs_shap(shap_values, feature_names, top: int = 10) -> pd.Series:
    mean_abs = np.abs(shap_values).mean(axis=0)
    return pd.Series(mean_abs, index=feature_names).sort_values(ascending=False).head(top)


def explain_landlord(
    shap_values, X_transformed, feature_names, expected_value, row_idx: int, landlord_id: str
):
    """Local waterfall explanation for a single landlord's row."""
    explanation = shap.Explanation(
        values=shap_values[row_idx],
        base_values=expected_value,
        data=X_transformed[row_idx],
        feature_names=feature_names,
    )
    plt.figure()
    plt.title(f"SHAP explanation — {landlord_id}")
    shap.plots.waterfall(explanation, show=False)
    plt.show()
    return explanation


def permutation_importance_baseline(pipeline: Pipeline, X_df: pd.DataFrame, y: pd.Series, n_repeats: int = 10):
    result = permutation_importance(
        pipeline, X_df, y, n_repeats=n_repeats, random_state=0, scoring="r2"
    )
    return pd.Series(result.importances_mean, index=X_df.columns).sort_values(ascending=False)
