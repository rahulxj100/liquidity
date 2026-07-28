import numpy as np
import pandas as pd

from src.task1_landlord.eda import parse_company_list

# Cities/countries are high-cardinality (1862/64 for landlords, 2190/106 for
# companies per EDA). Values below this frequency threshold are bucketed
# into "Other" before one-hot encoding to avoid a sparse-column explosion.
RARE_CATEGORY_THRESHOLD = 0.01

# Columns feeding compute_company_success (labeling.py) are excluded from
# feature aggregation to avoid leaking the target into the features — see
# the leakage rule in labeling.py's module docstring.
LABEL_INGREDIENT_COLUMNS = {
    "SalesOfMainProduct",
    "SalesOfOtherProduct",
    "Investments",
    "TotalActiveClients",
    "ReturningClient",
    "CompanyStatus",
}


def bucket_rare_categories(series: pd.Series, threshold: float = RARE_CATEGORY_THRESHOLD) -> pd.Series:
    freq = series.value_counts(normalize=True)
    rare = freq[freq < threshold].index
    return series.where(~series.isin(rare), "Other")


def build_landlord_direct_features(landlords: pd.DataFrame) -> pd.DataFrame:
    """Features derived directly from Landlords.parquet fields (no join)."""
    df = landlords.copy()
    company_lists = parse_company_list(df)

    snapshot_year = pd.to_datetime(df["LastUpdated"], format="%m/%d/%Y").dt.year
    n_linked = company_lists.apply(len)

    return pd.DataFrame(
        {
            "LandLordID": df["LandLordID"],
            "LandlordTenureYears": snapshot_year - df["YearFounded"],
            "PreferredIndustry": df["PreferredIndustry"],
            "LandlordOriginCity": bucket_rare_categories(df["LandlordOriginCity"]),
            "LandlordOriginCountry": bucket_rare_categories(df["LandlordOriginCountry"]),
            "ActiveCompanies": df["ActiveCompanies"],
            "TotalPopulationAround": df["TotalPopulationAround"],
            "Area": df["Area"],
            "AreaPerActiveCompany": df["Area"] / df["ActiveCompanies"].replace(0, np.nan),
            "PopulationPerArea": df["TotalPopulationAround"] / df["Area"].replace(0, np.nan),
            "NumCompaniesLinked": n_linked,
            "ActiveCompaniesLinkedGap": df["ActiveCompanies"] - n_linked,
        }
    )


def build_landlord_company_agg(
    long_df: pd.DataFrame, companies: pd.DataFrame, landlords: pd.DataFrame
) -> pd.DataFrame:
    """Aggregates each landlord's *resolved, non-label* company signals.

    Also derives PctExclusiveTenants / MeanTenantConnectivity — the number of
    landlords each of a landlord's companies is also linked to. EDA found
    company success is strongly confounded with connectivity (exclusive
    single-landlord tenants succeed 27% of the time vs. 98.5% for tenants
    linked to 5+ landlords — success in this data looks like multi-location
    expansion). Rather than only correcting for this inside the label
    (see labeling.py's inverse-connectivity weighting), it's surfaced here
    as an explicit feature so the model — and SHAP — can show directly
    whether "hosts highly-connected anchor tenants" drives a landlord's
    score, instead of that relationship being invisible.
    """
    connectivity = long_df.groupby("CompanyID").size().rename("n_landlords_linked")

    feature_cols = [c for c in companies.columns if c not in LABEL_INGREDIENT_COLUMNS and c != "CompanyID"]
    joined = long_df.merge(companies[["CompanyID", *feature_cols]], on="CompanyID", how="left")
    joined = joined.merge(connectivity, on="CompanyID", how="left")

    # NOTE: no IndustryMatchRate feature here. PreferredIndustry (40 values,
    # e.g. "Software", "Retail") and PrimaryType (22 values, e.g. "Pets",
    # "Angel (individual)", "Banking") have zero overlapping values in this
    # dataset — confirmed by direct set intersection during EDA. They're
    # disjoint taxonomies, not a landlord-preference-vs-tenant-type match
    # that can ever be computed by equality. Documented as a data-quality/
    # design-limitation finding in the mini report rather than faked.
    landlord_country = landlords.set_index("LandLordID")["LandlordOriginCountry"]
    landlord_city = landlords.set_index("LandLordID")["LandlordOriginCity"]

    joined["country_match"] = joined["OriginCountry"] == joined["LandLordID"].map(landlord_country)
    joined["city_match"] = joined["OriginCity"] == joined["LandLordID"].map(landlord_city)

    numeric_cols = ["Rank", "Monthly budget", "YearFounded", "TodaysClients"]
    agg = joined.groupby("LandLordID").agg(
        **{f"mean_{c.replace(' ', '_')}": (c, "mean") for c in numeric_cols},
        **{f"std_{c.replace(' ', '_')}": (c, "std") for c in numeric_cols},
        CountryMatchRate=("country_match", "mean"),
        CityMatchRate=("city_match", "mean"),
        TenantIndustryDiversity=("PrimaryType", "nunique"),
        MeanTenantConnectivity=("n_landlords_linked", "mean"),
        PctExclusiveTenants=("n_landlords_linked", lambda s: (s == 1).mean()),
    )

    return agg.reset_index()


def build_feature_table(
    landlords: pd.DataFrame, companies: pd.DataFrame, long_df: pd.DataFrame, landlord_target: pd.DataFrame
) -> pd.DataFrame:
    """Assembles the final one-row-per-landlord modeling table."""
    direct = build_landlord_direct_features(landlords)
    agg = build_landlord_company_agg(long_df, companies, landlords)

    features = direct.merge(agg, on="LandLordID", how="inner")
    features = features.merge(
        landlord_target[["LandLordID", "n_companies", "PctSuccessfulCompanies", "GoodLandlord"]],
        on="LandLordID",
        how="inner",
    )
    return features
