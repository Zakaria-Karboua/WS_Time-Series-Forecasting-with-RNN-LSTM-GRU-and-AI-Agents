"""Settings of the oil study (Week 4). The river settings stay in config.py."""
from config import ROOT

# Data: daily Brent price from the U.S. Energy Information Administration (EIA)
PRICE_URL = "https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls"
PRICE_FILE = ROOT / "data" / "brent.csv"  # ignored by git

# A return belongs to the split that contains its date.
# The test period was fixed on 2026-12-29, before any score.
SPLITS = {
    "train": ("2008-01-01", "2015-12-31"),
    "val": ("2016-01-01", "2019-12-31"),
    "test": ("2020-01-01", "2026-09-30"),
}

# How many trading days ahead
HORIZONS = [1, 5]

# Window lengths to compare on validation, in trading days
WINDOWS = [5, 10, 22]
LONGEST_WINDOW = max(WINDOWS)

# Each seed gives other starting weights and another batch order
SEEDS = [0, 1, 2, 3, 4]

# Folders, separate from the river
RESULTS_DIR = ROOT / "results" / "oil"
CHECKPOINT_DIR = ROOT / "checkpoints" / "oil"
