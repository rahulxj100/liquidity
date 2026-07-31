"""End-to-end runnable pipeline for Task 3 — Billing/Invoice churn.

Mirrors notebooks/task3_invoice_churn.ipynb but as a plain script: loads
invoices, dedupes, strips setup fees, infers intervals, builds the churn
target/feature table, trains/compares models, runs the with/without-interval
ablation, and persists the final model for score.py. Run from the repo root:

    python -m src.task3_invoices.pipeline
"""
import joblib
import pandas as pd

from config import DATA_FINAL, DATA_INTERIM, MODELS_DIR
from src.data_loading import load_invoices
from src.task3_invoices import churn, eda, features, intervals, modeling

CUTOFF = pd.Timestamp("2025-10-05")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def section(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def run_eda_and_clean(raw: pd.DataFrame) -> pd.DataFrame:
    section("1. Dedup + setup-fee stripping")
    print("Raw:", raw.shape)
    print("Duplicate id count:", raw["id"].duplicated().sum())

    deduped = eda.dedupe_invoices(raw)
    print("Deduped:", deduped.shape)
    print("share of rows with amount == 1.0:", (deduped["amount"] == 1.0).mean())

    invoices = eda.strip_setup_fees(deduped)
    print("After stripping setup fees:", invoices.shape, "(from", deduped.shape, ")")
    return invoices


def run_intervals(invoices: pd.DataFrame) -> pd.DataFrame:
    section("2. Billing interval inference")
    interval_df = intervals.infer_intervals(invoices, CUTOFF)
    print(interval_df.shape)
    print(interval_df["inferred_interval"].value_counts())
    return interval_df


def run_churn(invoices: pd.DataFrame, interval_df: pd.DataFrame) -> pd.DataFrame:
    section("3. Dollar churn target")
    churn_df = churn.compute_dollar_churn(invoices, CUTOFF, interval_df)
    print(churn_df["dollar_churn"].describe())
    return churn_df


def run_features(invoices: pd.DataFrame) -> pd.DataFrame:
    section("4. Feature table assembly")
    feature_table = features.build_feature_table(invoices, CUTOFF)
    print("feature table shape:", feature_table.shape)
    print("null rates:\n", feature_table.isna().mean())
    return feature_table


def run_modeling(feature_table: pd.DataFrame):
    section("5. Models")
    baseline = modeling.make_baseline(modeling.NUMERIC_COLS, modeling.CATEGORICAL_COLS)
    primary = modeling.make_primary_model(modeling.NUMERIC_COLS, modeling.CATEGORICAL_COLS)

    print("=== Baseline (Ridge) ===")
    print(modeling.cross_validate_model(baseline, feature_table))
    print("\n=== Primary (HistGBM) ===")
    print(modeling.cross_validate_model(primary, feature_table))

    section("6. Ablation — does the inferred interval help?")
    ablation = modeling.run_ablation(feature_table)
    print(ablation)

    return primary


def save_final_model(feature_table: pd.DataFrame) -> None:
    """Refits HistGBM on ALL customers — not just CV folds — and persists it
    for score.py. Same practice as Task 1: validate via CV, then refit the
    deployed artifact on all available data."""
    section("7. Persisting final model")
    final_pipeline = modeling.make_primary_model(modeling.NUMERIC_COLS, modeling.CATEGORICAL_COLS)
    final_pipeline.fit(
        feature_table[modeling.NUMERIC_COLS + modeling.CATEGORICAL_COLS], feature_table[modeling.TARGET_COL]
    )

    bundle = {
        "pipeline": final_pipeline,
        "trained_on": "full invoice_churn_features.parquet (all customers)",
        "cutoff_date": str(CUTOFF.date()),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "invoice_churn_scorer.joblib"
    joblib.dump(bundle, model_path)
    print(f"Saved final model to {model_path}")


def main() -> None:
    raw = load_invoices()
    invoices = run_eda_and_clean(raw)
    interval_df = run_intervals(invoices)
    run_churn(invoices, interval_df)
    feature_table = run_features(invoices)

    DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    DATA_FINAL.mkdir(parents=True, exist_ok=True)
    invoices.to_parquet(DATA_INTERIM / "invoices_clean.parquet", index=False)
    feature_table.to_parquet(DATA_FINAL / "invoice_churn_features.parquet", index=False)

    run_modeling(feature_table)
    save_final_model(feature_table)

    section("Done")


if __name__ == "__main__":
    main()
