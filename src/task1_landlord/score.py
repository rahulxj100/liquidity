"""Score individual landlords with the trained model from pipeline.py.

Loads the persisted model (models/landlord_scorer.joblib) and the feature
table (data/final/landlord_features.parquet) — run pipeline.py first to
produce both. Usage:

    python -m src.task1_landlord.score --landlord-id LANDLORD_0001 LANDLORD_0002
    python -m src.task1_landlord.score --all --output data/final/landlord_scores.csv
"""
import argparse
import sys

import joblib
import pandas as pd

from config import DATA_FINAL, MODELS_DIR
from src.task1_landlord import interpret, preprocessing

MODEL_PATH = MODELS_DIR / "landlord_scorer.joblib"
FEATURES_PATH = DATA_FINAL / "landlord_features.parquet"


def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        sys.exit(f"No trained model at {MODEL_PATH} — run `python -m src.task1_landlord.pipeline` first.")
    return joblib.load(MODEL_PATH)


def bucket_score(score: float, tertile_low: float, tertile_high: float) -> str:
    if score <= tertile_low:
        return "Bad"
    if score >= tertile_high:
        return "Good"
    return "Average"


def score_landlords(landlord_ids: list[str], feature_table: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    rows = feature_table[feature_table["LandLordID"].isin(landlord_ids)]
    missing = set(landlord_ids) - set(rows["LandLordID"])
    if missing:
        print(f"Warning: not found in landlord_features.parquet, skipped: {sorted(missing)}", file=sys.stderr)
    if rows.empty:
        return pd.DataFrame()

    pipeline = bundle["pipeline"]
    predicted = pipeline.predict(rows.drop(columns=[preprocessing.TARGET_COL], errors="ignore"))

    result = pd.DataFrame(
        {
            "LandLordID": rows["LandLordID"].values,
            "predicted_score": predicted,
            "predicted_bucket": [
                bucket_score(s, bundle["tertile_low"], bundle["tertile_high"]) for s in predicted
            ],
            "actual_score": rows[preprocessing.TARGET_COL].values,
            "actual_bucket": rows[preprocessing.REPORT_LABEL_COL].values,
        }
    )
    return result.reset_index(drop=True)


def explain_one(landlord_id: str, feature_table: pd.DataFrame, bundle: dict, top: int = 5) -> None:
    row = feature_table[feature_table["LandLordID"] == landlord_id]
    if row.empty:
        print(f"{landlord_id}: not found, skipping explanation")
        return

    pipeline = bundle["pipeline"]
    X = row.drop(columns=[preprocessing.TARGET_COL], errors="ignore")
    shap_values, X_t, feature_names = interpret.compute_shap_values(pipeline, X)

    contributions = pd.Series(shap_values[0], index=feature_names).sort_values(key=abs, ascending=False)
    print(f"\nTop {top} factors for {landlord_id}:")
    for feature, value in contributions.head(top).items():
        direction = "pushes score up" if value > 0 else "pushes score down"
        print(f"  {feature}: {value:+.4f} ({direction})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score landlords with the trained Task 1 model.")
    parser.add_argument("--landlord-id", nargs="+", help="One or more LandLordID values to score.")
    parser.add_argument("--all", action="store_true", help="Score every landlord in the feature table.")
    parser.add_argument("--explain", action="store_true", help="Print top SHAP factors per landlord.")
    parser.add_argument("--output", type=str, help="Optional CSV path to save results.")
    args = parser.parse_args()

    if not args.landlord_id and not args.all:
        parser.error("pass --landlord-id ID [ID ...] or --all")

    if not FEATURES_PATH.exists():
        sys.exit(f"No feature table at {FEATURES_PATH} — run `python -m src.task1_landlord.pipeline` first.")

    bundle = load_bundle()
    feature_table = preprocessing.prepare_features(pd.read_parquet(FEATURES_PATH))
    landlord_ids = feature_table["LandLordID"].tolist() if args.all else args.landlord_id

    results = score_landlords(landlord_ids, feature_table, bundle)
    if results.empty:
        sys.exit("No matching landlords found.")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print(results.to_string(index=False))

    if args.explain:
        for landlord_id in results["LandLordID"]:
            explain_one(landlord_id, feature_table, bundle)

    if args.output:
        results.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
