from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_FINAL = ROOT / "data" / "final"
REPORTS_FIGURES = ROOT / "reports" / "figures"
MODELS_DIR = ROOT / "models"

RANDOM_SEED = 42
