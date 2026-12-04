"""Global configuration shared by every question (seeds, paths, split sizes)."""
from pathlib import Path

# ---------------------------------------------------------------- reproducibility
SEED = 42  # single global seed; every random operation derives from it

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"             # downloaded datasets
SPLITS = ROOT / "data" / "splits"            # saved row ids of train / val / test
REPORT = ROOT / "report"                     # LaTeX report
TABLES = REPORT / "tables"                   # every table as .csv + .tex (used by the report)
FIGURES = REPORT / "figures"                 # every figure as .pdf + .png (used by the report)
ARTIFACTS = ROOT / "artifacts"               # selections passed between notebooks (best params, ...)

for _p in (DATA_RAW, SPLITS, TABLES, FIGURES, ARTIFACTS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- classification (Bank Marketing)
BANK_TARGET = "y"
# Stratified subsample size (after removing exact duplicates). Applied BEFORE the split,
# consistently for Q1, Q2, Q4 and Q5. Set to None to use all rows.
BANK_SUBSAMPLE_N = 20_000
# Train / validation / test proportions
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.60, 0.20, 0.20
CV_FOLDS = 5

# ---------------------------------------------------------------- regression (Ames House Prices)
AMES_TARGET = "SalePrice"
