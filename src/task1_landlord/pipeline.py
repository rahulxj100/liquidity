"""End-to-end runnable pipeline for Task 1 — Good Landlord vs Bad Landlord.

Mirrors notebooks/task1_landlord_scoring.ipynb but as a plain script: loads
data, builds the label, engineers features, trains/compares models, and
saves SHAP plots to reports/figures/. Run from the repo root:

    python -m src.task1_landlord.pipeline
"""
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from config import DATA_FINAL, DATA_INTERIM
from src.data_loading import load_companies, load_landlords
from src.task1_landlord import eda, features, interpret, labeling, modeling, preprocessing

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def section(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def run_eda(landlords: pd.DataFrame, companies: pd.DataFrame) -> None:
    section("1. EDA")
    eda.run_eda(landlords, companies)
    overlap = set(landlords["PreferredIndustry"].unique()) & set(companies["PrimaryType"].unique())
    print("\nPreferredIndustry / PrimaryType overlap:", overlap)


def run_labeling(landlords: pd.DataFrame, companies: pd.DataFrame):
    section("2. Label construction")
    company_success = labeling.compute_company_success(companies)
    print("company success_score describe:\n", company_success["success_score"].describe())
    print("success_label balance:", company_success["success_label"].value_counts(normalize=True).round(3).to_dict())

    long_df = labeling.build_landlord_company_long(landlords, companies)
    connectivity = long_df.groupby("CompanyID").size().rename("n_landlords_linked")
    merged = company_success.merge(connectivity, on="CompanyID", how="left").fillna({"n_landlords_linked": 0})
    print("\n--- multi-landlord confound ---")
    print("corr(success_label, n_landlords_linked):", merged["success_label"].corr(merged["n_landlords_linked"]).round(3))
    print("success rate, exclusive tenants:", merged.loc[merged.n_landlords_linked == 1, "success_label"].mean().round(3))
    print("success rate, hub tenants (5+):", merged.loc[merged.n_landlords_linked >= 5, "success_label"].mean().round(3))

    landlord_target = labeling.aggregate_to_landlord(long_df, company_success)
    print("\nlandlord target describe:\n", landlord_target[["n_companies", "pct_successful_raw", "PctSuccessfulCompanies"]].describe())
    print("GoodLandlord distribution:\n", landlord_target["GoodLandlord"].value_counts())

    return company_success, long_df, landlord_target


def run_features(landlords, companies, long_df, landlord_target) -> pd.DataFrame:
    section("3. Feature engineering")
    feature_table = features.build_feature_table(landlords, companies, long_df, landlord_target)
    print("feature table shape:", feature_table.shape)
    print("null rates (>1%):\n", feature_table.isna().mean().loc[lambda s: s > 0.01].sort_values(ascending=False))
    return feature_table


def run_modeling(feature_table: pd.DataFrame):
    section("4-5. Preprocessing, models")
    feature_table = preprocessing.prepare_features(feature_table)
    numeric_cols, categorical_cols = preprocessing.get_feature_columns(feature_table)
    train_df, test_df = preprocessing.split_landlords(feature_table)
    print(f"{len(numeric_cols)} numeric, {len(categorical_cols)} categorical cols")
    print("train/test:", train_df.shape, test_df.shape)

    model_pipelines = {
        "Ridge (baseline)": modeling.make_baseline(numeric_cols, categorical_cols),
        "HistGBM (primary)": modeling.make_primary_model(numeric_cols, categorical_cols),
        "RandomForest": modeling.make_random_forest(numeric_cols, categorical_cols),
        "XGBoost": modeling.make_xgboost(numeric_cols, categorical_cols),
    }
    cv_results = {name: modeling.cross_validate_model(pipe, feature_table)["mean"] for name, pipe in model_pipelines.items()}
    comparison = pd.DataFrame(cv_results).T
    print("\n5-fold CV comparison:\n", comparison)

    primary_pipeline = model_pipelines["HistGBM (primary)"]
    primary_pipeline.fit(train_df.drop(columns=[preprocessing.TARGET_COL]), train_df[preprocessing.TARGET_COL])
    return primary_pipeline, train_df, test_df


def run_interpretability(primary_pipeline, test_df) -> None:
    section("6. Interpretability (SHAP)")
    X_test = test_df.drop(columns=[preprocessing.TARGET_COL])
    shap_values, X_test_t, feature_names = interpret.compute_shap_values(primary_pipeline, X_test)

    top_features = interpret.top_features_by_mean_abs_shap(shap_values, feature_names, top=15)
    print("Top features by mean |SHAP|:\n", top_features)

    interpret.plot_summary(shap_values, X_test_t, feature_names, save_as="shap_summary.png")
    interpret.plot_dependence(shap_values, X_test_t, feature_names, "PctExclusiveTenants", save_as="shap_dependence_exclusive.png")

    perm_importance = interpret.permutation_importance_baseline(
        primary_pipeline, X_test, test_df[preprocessing.TARGET_COL], n_repeats=10
    )
    print("\nPermutation importance (cross-check):\n", perm_importance.head(10))

    scores = primary_pipeline.predict(X_test)
    test_reset = test_df.reset_index(drop=True)
    example_idx = {
        "highest-scoring": int(np.argmax(scores)),
        "lowest-scoring": int(np.argmin(scores)),
        "borderline": int(np.argmin(np.abs(scores - np.median(scores)))),
    }
    expected_value = interpret.shap.TreeExplainer(primary_pipeline.named_steps["model"]).expected_value
    for label, idx in example_idx.items():
        landlord_id = test_reset.loc[idx, "LandLordID"]
        print(f"\n{label}: {landlord_id} (predicted score={scores[idx]:.3f})")
        interpret.explain_landlord(shap_values, X_test_t, feature_names, expected_value, idx, landlord_id)

    print("\nSaved plots to reports/figures/")


def main() -> None:
    landlords = load_landlords()
    companies = load_companies()

    run_eda(landlords, companies)
    company_success, long_df, landlord_target = run_labeling(landlords, companies)
    feature_table = run_features(landlords, companies, long_df, landlord_target)

    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    DATA_FINAL.mkdir(parents=True, exist_ok=True)
    company_success.to_parquet(DATA_INTERIM / "companies_with_success.parquet", index=False)
    long_df.to_parquet(DATA_INTERIM / "landlord_company_long.parquet", index=False)
    feature_table.to_parquet(DATA_FINAL / "landlord_features.parquet", index=False)

    primary_pipeline, train_df, test_df = run_modeling(feature_table)
    run_interpretability(primary_pipeline, test_df)

    section("Done")


if __name__ == "__main__":
    main()
