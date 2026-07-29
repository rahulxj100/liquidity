"""End-to-end runnable pipeline for Task 1 — Good Landlord vs Bad Landlord.

Mirrors notebooks/task1_landlord_scoring.ipynb but as a plain script: loads
data, builds the label, engineers features, trains/compares models, and
saves SHAP plots to reports/figures/. Run from the repo root:

    python -m src.task1_landlord.pipeline
"""
import matplotlib

matplotlib.use("Agg")

import joblib
import numpy as np
import pandas as pd

from config import DATA_FINAL, DATA_INTERIM, MODELS_DIR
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

    model_factories = {
        "Ridge (baseline)": modeling.make_baseline,
        "HistGBM (primary)": modeling.make_primary_model,
        "RandomForest": modeling.make_random_forest,
        "XGBoost": modeling.make_xgboost,
    }
    cv_results = {
        name: modeling.cross_validate_model(factory(numeric_cols, categorical_cols), feature_table)["mean"]
        for name, factory in model_factories.items()
    }
    comparison = pd.DataFrame(cv_results).T
    print("\n5-fold CV comparison (untuned):\n", comparison)

    section("5b. Hyperparameter tuning")
    tuned_results = {}
    best_params_by_model = {}
    for name, factory in model_factories.items():
        search_pipe = factory(numeric_cols, categorical_cols)
        best_params, _ = modeling.tune_model(search_pipe, modeling.PARAM_DISTRIBUTIONS[name], feature_table, n_iter=25, cv=3)
        best_params_by_model[name] = best_params

        tuned_pipe = factory(numeric_cols, categorical_cols)
        tuned_pipe.set_params(**best_params)
        tuned_results[name] = modeling.cross_validate_model(tuned_pipe, feature_table)["mean"]

    tuned_comparison = pd.DataFrame(tuned_results).T
    print("\nTuned comparison:\n", tuned_comparison)
    print("\nDelta vs. untuned:\n", tuned_comparison - comparison)
    print("\nBest params found:")
    for name, params in best_params_by_model.items():
        print(f"  {name}: {params}")

    primary_pipeline = model_factories["HistGBM (primary)"](numeric_cols, categorical_cols)
    primary_pipeline.fit(train_df.drop(columns=[preprocessing.TARGET_COL]), train_df[preprocessing.TARGET_COL])
    return primary_pipeline, train_df, test_df, numeric_cols, categorical_cols, best_params_by_model["HistGBM (primary)"]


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


def save_final_model(feature_table, numeric_cols, categorical_cols, best_params: dict) -> None:
    """Refits HistGBM (with tuned params) on ALL landlords — not just the
    train split used for CV/interpretability — and persists it for score.py.
    Standard practice: use train/test split to validate generalization, then
    refit the deployed artifact on all available data."""
    section("7. Persisting final model")
    feature_table = preprocessing.prepare_features(feature_table)
    final_pipeline = modeling.make_primary_model(numeric_cols, categorical_cols)
    final_pipeline.set_params(**best_params)
    final_pipeline.fit(
        feature_table.drop(columns=[preprocessing.TARGET_COL]), feature_table[preprocessing.TARGET_COL]
    )

    tertiles = feature_table[preprocessing.TARGET_COL].quantile([1 / 3, 2 / 3])
    bundle = {
        "pipeline": final_pipeline,
        "tertile_low": float(tertiles.iloc[0]),
        "tertile_high": float(tertiles.iloc[1]),
        "trained_on": "full landlord_features.parquet (all landlords, tuned HistGBM params)",
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "landlord_scorer.joblib"
    joblib.dump(bundle, model_path)
    print(f"Saved final model to {model_path}")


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

    primary_pipeline, _, test_df, numeric_cols, categorical_cols, best_params = run_modeling(feature_table)
    run_interpretability(primary_pipeline, test_df)
    save_final_model(feature_table, numeric_cols, categorical_cols, best_params)

    section("Done")


if __name__ == "__main__":
    main()
