"""Score individual customers with the trained model from pipeline.py.

Loads the persisted model (models/invoice_churn_scorer.joblib) and the
feature table (data/final/invoice_churn_features.parquet) — run pipeline.py
first to produce both. Usage:

    python -m src.task3_invoices.score --customer-id 00068xDJliwBybA6
    python -m src.task3_invoices.score --all --output data/final/invoice_churn_scores.csv
"""
import argparse
import sys

import joblib
import pandas as pd

from config import DATA_FINAL, MODELS_DIR
from src.task3_invoices import modeling

MODEL_PATH = MODELS_DIR / "invoice_churn_scorer.joblib"
FEATURES_PATH = DATA_FINAL / "invoice_churn_features.parquet"


def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        sys.exit(f"No trained model at {MODEL_PATH} — run `python -m src.task3_invoices.pipeline` first.")
    return joblib.load(MODEL_PATH)


def label_churn(predicted_dollar_churn: float) -> str:
    if predicted_dollar_churn > 0:
        return "Revenue at risk"
    return "Retained / growing"


def score_customers(customer_ids: list[str], feature_table: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    rows = feature_table[feature_table["customerid"].isin(customer_ids)]
    missing = set(customer_ids) - set(rows["customerid"])
    if missing:
        print(f"Warning: not found in invoice_churn_features.parquet, skipped: {sorted(missing)}", file=sys.stderr)
    if rows.empty:
        return pd.DataFrame()

    pipeline = bundle["pipeline"]
    predicted = pipeline.predict(rows[modeling.NUMERIC_COLS + modeling.CATEGORICAL_COLS])

    result = pd.DataFrame(
        {
            "customerid": rows["customerid"].values,
            "inferred_interval": rows["inferred_interval"].values,
            "predicted_dollar_churn": predicted,
            "predicted_label": [label_churn(p) for p in predicted],
            "actual_dollar_churn": rows["dollar_churn"].values,
        }
    )
    return result.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customers with the trained Task 3 churn model.")
    parser.add_argument("--customer-id", nargs="+", help="One or more customerid values to score.")
    parser.add_argument("--all", action="store_true", help="Score every customer in the feature table.")
    parser.add_argument("--output", type=str, help="Optional CSV path to save results.")
    args = parser.parse_args()

    if not args.customer_id and not args.all:
        parser.error("pass --customer-id ID [ID ...] or --all")

    if not FEATURES_PATH.exists():
        sys.exit(f"No feature table at {FEATURES_PATH} — run `python -m src.task3_invoices.pipeline` first.")

    bundle = load_bundle()
    feature_table = pd.read_parquet(FEATURES_PATH)
    customer_ids = feature_table["customerid"].tolist() if args.all else args.customer_id

    results = score_customers(customer_ids, feature_table, bundle)
    if results.empty:
        sys.exit("No matching customers found.")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print(results.to_string(index=False))

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
