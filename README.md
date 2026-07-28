# liquidity

Data science assignment — see `DS_Assignment.md` for the full spec.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, `xgboost` requires the OpenMP runtime: `brew install libomp`.

Raw data lives in `data/raw/` (gitignored — provided separately, not committed).

## Task 1 — "Good Landlord" vs "Bad Landlord"

Notebook: `notebooks/task1_landlord_scoring.ipynb`. Supporting code in `src/task1_landlord/`.
