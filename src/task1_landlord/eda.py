import ast
from collections import Counter

import pandas as pd


def parse_company_list(landlords: pd.DataFrame) -> pd.Series:
    """AllCompanyID is stored as a stringified Python list, e.g. "['COMPANY_0001', ...]"."""
    return landlords["AllCompanyID"].apply(ast.literal_eval)


def schema_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "null_rate": df.isna().mean().round(4),
            "n_unique": df.nunique(),
        }
    ).sort_values("null_rate", ascending=False)


def categorical_top_values(df: pd.DataFrame, column: str, top: int = 10) -> pd.Series:
    return df[column].value_counts(dropna=False).head(top)


def linked_company_stats(landlords: pd.DataFrame) -> dict:
    """Cross-checks AllCompanyID against ActiveCompanies and Companies.CompanyID coverage."""
    company_lists = parse_company_list(landlords)
    n_linked = company_lists.apply(len)
    mismatch = (n_linked != landlords["ActiveCompanies"]).sum()

    all_linked_ids = Counter(cid for lst in company_lists for cid in lst)
    n_companies_multi_landlord = sum(1 for v in all_linked_ids.values() if v > 1)

    return {
        "n_linked_describe": n_linked.describe(),
        "n_active_vs_linked_mismatch": mismatch,
        "n_landlords": len(landlords),
        "n_unique_companies_referenced": len(all_linked_ids),
        "n_companies_linked_to_multiple_landlords": n_companies_multi_landlord,
    }


def referential_integrity(landlords: pd.DataFrame, companies: pd.DataFrame) -> dict:
    company_lists = parse_company_list(landlords)
    referenced_ids = {cid for lst in company_lists for cid in lst}
    known_ids = set(companies["CompanyID"])

    return {
        "referenced_not_in_companies_table": len(referenced_ids - known_ids),
        "companies_never_referenced_by_any_landlord": len(known_ids - referenced_ids),
        "duplicate_landlord_ids": landlords["LandLordID"].duplicated().sum(),
        "duplicate_company_ids": companies["CompanyID"].duplicated().sum(),
    }


def run_eda(landlords: pd.DataFrame, companies: pd.DataFrame) -> None:
    """Prints the full EDA sweep used to derive labeling.py / features.py assumptions."""
    print("=== Landlords schema ===")
    print(schema_summary(landlords))
    print("\n=== Companies schema ===")
    print(schema_summary(companies))

    print("\n=== CompanyStatus value counts ===")
    print(categorical_top_values(companies, "CompanyStatus", top=15))

    print("\n=== PrimaryType value counts ===")
    print(categorical_top_values(companies, "PrimaryType", top=15))

    print("\n=== PreferredIndustry value counts ===")
    print(categorical_top_values(landlords, "PreferredIndustry", top=15))

    print("\n=== AllCompanyID / ActiveCompanies cross-check ===")
    stats = linked_company_stats(landlords)
    for k, v in stats.items():
        print(f"{k}: {v}")

    print("\n=== Referential integrity ===")
    for k, v in referential_integrity(landlords, companies).items():
        print(f"{k}: {v}")

    print("\n=== LastUpdated distinct values ===")
    print(sorted(landlords["LastUpdated"].unique()))
