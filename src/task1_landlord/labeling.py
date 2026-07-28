import numpy as np
import pandas as pd

from src.task1_landlord.eda import parse_company_list

# CompanyStatus is ~48% missing; where present, it's treated as the strongest
# signal of company outcome. "Acquired/Merged" is scored as a positive exit
# (being bought is a success signal, not a failure), "Out of Business" is a
# hard failure, and the remaining categories are mild positive/negative
# nudges. Missing status applies no adjustment — the financial composite
# below carries the full signal for those rows.
STATUS_ADJUSTMENT = {
    "Out of Business": -3.0,
    "Reducing Activity": -0.75,
    "Not Making New Products": -0.5,
    "Acquired/Merged": 1.5,
    "Acquired/Merged (Operating Subsidiary)": 1.5,
    "Actively Seeking New Employees": 0.5,
    "Will Consider New Projects": 0.5,
    "Other": 0.0,
}

SHRINKAGE_K = 5


def _zscore(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0)


def compute_company_success(companies: pd.DataFrame) -> pd.DataFrame:
    """Derives a continuous success_score and binary success_label per company.

    Only uses fields with near-complete coverage (SalesOf*, Investments,
    ReturningClient, TotalActiveClients, CompanyStatus) as the label's direct
    ingredients. The heavily-null windowed fields (ClientsInTheLastNDays/
    TotalClientsInTheLastNDays, Rank, Monthly budget, YearFounded — all
    47-98% missing per EDA) are deliberately excluded from the label itself
    so they remain eligible, leak-free features later.
    """
    df = companies.copy()

    sales_total = df["SalesOfMainProduct"] + df["SalesOfOtherProduct"]
    financial = pd.DataFrame(
        {
            "sales_z": _zscore(np.log1p(sales_total)),
            "investment_z": _zscore(np.log1p(df["Investments"])),
            "scale_z": _zscore(np.log1p(df["TotalActiveClients"].fillna(0))),
            "retention_z": _zscore(
                (df["ReturningClient"] / df["TotalActiveClients"].replace(0, np.nan)).clip(0, 1)
            ),
        }
    )
    financial_score = financial.mean(axis=1, skipna=True)

    status_bonus = df["CompanyStatus"].map(STATUS_ADJUSTMENT).fillna(0.0)

    success_score = financial_score + status_bonus
    success_label = (success_score >= success_score.median()).astype(int)

    return pd.DataFrame(
        {
            "CompanyID": df["CompanyID"],
            "success_score": success_score,
            "success_label": success_label,
        }
    )


def build_landlord_company_long(landlords: pd.DataFrame, companies: pd.DataFrame) -> pd.DataFrame:
    """One row per (LandLordID, CompanyID) pair, dropping company IDs that
    don't resolve to a Companies.parquet record (~31% of referenced IDs per
    EDA — a real data-quality gap, not a bug: documented and excluded rather
    than imputed, since there's nothing to impute from).
    """
    company_lists = parse_company_list(landlords)
    long_df = pd.DataFrame(
        {
            "LandLordID": landlords["LandLordID"].repeat(company_lists.apply(len)),
            "CompanyID": [cid for lst in company_lists for cid in lst],
        }
    )
    known_ids = set(companies["CompanyID"])
    return long_df[long_df["CompanyID"].isin(known_ids)].reset_index(drop=True)


def aggregate_to_landlord(long_df: pd.DataFrame, company_success: pd.DataFrame) -> pd.DataFrame:
    """Aggregates resolved company outcomes up to one row per landlord.

    NOTE: 53% of companies are linked to more than one landlord (per EDA) —
    this is a many-to-many graph, not a clean tree. Worse, successful
    companies average ~7.5 landlord links vs. ~1.25 for unsuccessful ones
    (corr=0.25 between connectivity and success_label) — a small set of
    highly-connected "anchor" companies appear in nearly every landlord's
    portfolio, which pushes a naive per-landlord success rate to ~1.0 for
    almost everyone (mean 0.87, median 1.0 in the unweighted version) and
    compresses landlord-level differentiation to noise.

    To counter this, each company's vote is down-weighted by its own
    connectivity (1 / n_landlords_linked), similar to inverse-document-
    frequency weighting: a company exclusive to one landlord speaks fully
    for that landlord, while a company shared across ten landlords
    contributes a tenth as much to each. This also nudges the score closer
    to causal attribution, since exclusive tenants' outcomes are more
    plausibly influenced by that specific landlord.
    """
    merged = long_df.merge(company_success, on="CompanyID", how="inner")
    connectivity = long_df.groupby("CompanyID").size().rename("n_landlords_linked")
    merged = merged.merge(connectivity, on="CompanyID", how="left")
    merged["weight"] = 1.0 / merged["n_landlords_linked"]
    merged["weighted_success"] = merged["success_label"] * merged["weight"]

    global_mean = merged["success_label"].mean()

    grouped = merged.groupby("LandLordID").agg(
        n_successful=("success_label", "sum"),
        n_companies=("success_label", "count"),
        weighted_successful=("weighted_success", "sum"),
        weight_total=("weight", "sum"),
    )

    grouped["pct_successful_raw"] = grouped["n_successful"] / grouped["n_companies"]
    grouped["pct_successful_weighted"] = grouped["weighted_successful"] / grouped["weight_total"]
    grouped["PctSuccessfulCompanies"] = (
        grouped["weighted_successful"] + SHRINKAGE_K * global_mean
    ) / (grouped["weight_total"] + SHRINKAGE_K)

    tertiles = grouped["PctSuccessfulCompanies"].quantile([1 / 3, 2 / 3])
    grouped["GoodLandlord"] = np.select(
        [
            grouped["PctSuccessfulCompanies"] <= tertiles.iloc[0],
            grouped["PctSuccessfulCompanies"] >= tertiles.iloc[1],
        ],
        ["Bad", "Good"],
        default="Average",
    )

    return grouped.reset_index()
