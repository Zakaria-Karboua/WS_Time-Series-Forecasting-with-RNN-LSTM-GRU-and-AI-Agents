"""Settings shared by several files. Settings used by one file stay in that file."""
from pathlib import Path

# Folders
ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FINAL_DIR = RESULTS_DIR / "final"
CHECKPOINT_DIR = ROOT / "checkpoints"

# Dates of the TARGET day in each split
SPLITS = {
    "train": ("1970-10-01", "1989-12-31"),
    "val": ("1990-01-01", "1999-12-31"),
    "test": ("2000-01-01", "2020-12-31"),
}

# What we forecast, and how many days ahead
TARGET = "discharge_vol_obs"
HORIZONS = [1, 7]

# Inputs
INPUTS = [
    "precipitation_mean",
    "temperature_mean",
    "humidity_mean",
    "radiation_global_mean",
    "discharge_vol_obs",
    "water_level_obs",
]
INPUTS_WITHOUT_LEVEL = [name for name in INPUTS if name != "water_level_obs"]

# Each seed gives other starting weights and another batch order
SEEDS = [0, 1, 2, 3, 4]

# First experiments (steps 2.2 to 2.4), in days
START_WINDOW = 30

# Fixed on validation in step 2.5. Do not change them after a test score.
FINAL_WINDOW = 7
NETWORK_INPUTS = INPUTS_WITHOUT_LEVEL
LINEAR_INPUTS = INPUTS
