"""Try window lengths and inputs. Validation period only, in m3/s.

    python src/tune.py        all seeds, one after the other
    python src/tune.py 3      seed 3 only
"""
import sys

from data import INPUTS
from train import RESULTS_DIR, SEEDS, run_seed

# Settings
WINDOWS = [7, 30, 90, 365]
INPUT_SETS = {
    "with": INPUTS,
    "without": [name for name in INPUTS if name != "water_level_obs"],
}
TUNING_DIR = RESULTS_DIR / "tuning"


def tune_seed(seed):
    """Train every setting with one seed. Save each one as soon as it is done."""
    for window in WINDOWS:
        for water_level, inputs in INPUT_SETS.items():
            scores, _ = run_seed(seed, window, inputs)
            scores.insert(0, "Window", window)
            scores.insert(1, "Water level", water_level)
            name = f"window{window}_{water_level}_level_seed{seed}.csv"
            scores.to_csv(TUNING_DIR / name, index=False)
            print("saved", name, flush=True)


if __name__ == "__main__":
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    for seed in [int(seed) for seed in sys.argv[1:]] or SEEDS:
        tune_seed(seed)
