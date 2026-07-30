# Task 3 Mini Report — Billing / Invoice Problem

*Full analysis: `notebooks/task3_invoice_churn.ipynb`.*

## Approach and key assumptions

- Raw `Invoices_users.parquet` (22.08M rows) is 95% exact full-row duplicates — deduped to 1,102,529 unique rows before any other processing. This was the single biggest and least expected finding in this task; `account`/`accountid` were also dropped as constant, zero-information columns.
- No ground truth exists for billing intervals (assignment notes this explicitly), so buckets are assigned via the median gap between a customer's consecutive invoice dates, with edges at the midpoints between target interval lengths (30/90/180/365 days) — a reasoned default, not a validated threshold.
- Single-invoice customers (the median customer in this dataset) are `One-time` by definition and stay in the churn model as a distinct segment — excluding them would bias the model against exactly the population (new/first-time customers) a credit team cares most about.
- `dollar_churn` is a forward-window revenue-decline regression target (`expected_forward_revenue - actual_forward_revenue`, over a 180-day window after a 2025-10-05 cutoff), not a binary classification multiplied by a dollar amount after the fact — genuinely denominated in dollars per the assignment's specific ask.

## What the analysis revealed

- Feature table covers 393,064 customers with at least one qualifying trailing invoice. `inferred_interval` is heavily dominated by One-time (266,353 customers, 67.8%), followed by Monthly (107,886, 27.4%), Semi-annual (11,682), Annual (4,693), Quarterly (2,414), and Irregular (36) — consistent with the median customer having exactly one invoice ever.
- Baseline Ridge regression (5-fold CV, `with_interval`): RMSE 8,005, MAE 2,499, R² 0.335, Spearman 0.489.
- Primary HistGradientBoostingRegressor (5-fold CV, `with_interval`): RMSE 3,532, MAE 415, R² 0.870, Spearman 0.705 — a large jump over the linear baseline, indicating meaningful non-linear structure in the trailing-feature → dollar-churn relationship.
- Ablation (HistGBM, with vs. without `inferred_interval`/`interval_confidence` as features): `with_interval` beats `without_interval` on every metric — RMSE 3,532 vs. 3,615, MAE 415 vs. 431, R² 0.870 vs. 0.864, Spearman 0.705 vs. 0.689. The inferred billing interval is doing real, if modest, predictive work.
- Bottom line on the assignment's business question ("is the inferred interval good enough to substitute for the real one?"): **yes** — the ablation shows a consistent, if modest, improvement across all four metrics when the inferred interval is included, so it is reasonable to use it as a stand-in for the missing real billing-interval column in the Continue/No-Go decision, while continuing to treat the underlying bucket assignment as an unvalidated assumption (see below).
- Caveat on the headline R²/Spearman numbers: a meaningful share of that strength comes from the model correctly predicting the ~68% One-time-customer segment's exact-zero `dollar_churn` (no forward invoice expected or observed), which inflates both metrics beyond what the harder recurring-customer prediction problem alone would show; this doesn't affect the ablation's *relative* with/without comparison — the assignment's actual question — since both model variants see the same zero mass.

## What I'd improve given more time

- Validate the interval bucket thresholds against any available ground truth, if one becomes available (e.g., a small manually-labeled sample).
- Try a mixed-effects or per-customer time-series model instead of a single cross-sectional regression, to better capture individual payment rhythm.
- Investigate why the raw file has such extreme duplication — understanding the root cause (an extraction bug vs. an intentional obfuscation) would inform whether this dedup step is safe to rely on for future data refreshes.
