"""Compare the settings tried by src/tune.py and plot them. Validation only.

Linear regression gets the same settings, so the comparison stays fair.
"""
import matplotlib.pyplot as plt
import pandas as pd

from baselines import linear_regression, unscale
from config import HORIZONS, SEEDS
from data import load_station, make_windows, scale
from evaluate import evaluate
from models import CELLS
from tune import INPUT_SETS, TUNING_DIR, WINDOWS

# Settings
COLORS = {"with": "#257de0", "without": "#f47230"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def read_networks():
    """All saved scores. Stop if a run is missing."""
    scores = pd.concat([pd.read_csv(file) for file in TUNING_DIR.glob("window*.csv")])
    expected = len(WINDOWS) * len(INPUT_SETS) * len(CELLS) * len(HORIZONS) * len(SEEDS)
    if len(scores) != expected:
        raise SystemExit(f"Found {len(scores)} runs, expected {expected}: finish src/tune.py")
    return scores


def score_linear():
    """Linear regression with every setting. It has no randomness, so no seeds."""
    scaled, mean, std = scale(load_station())
    rows = []
    for window in WINDOWS:
        for water_level, inputs in INPUT_SETS.items():
            for horizon in HORIZONS:
                X_train, y_train, _ = make_windows(scaled, "train", window, horizon, inputs)
                X_val, y_val, _ = make_windows(scaled, "val", window, horizon, inputs)
                forecast = unscale(linear_regression(X_train, y_train, X_val), mean, std)
                rows.append({"Window": window, "Water level": water_level, "Model": "Linear",
                             "Horizon": horizon, **evaluate(unscale(y_val, mean, std), forecast)})
    return pd.DataFrame(rows)


def read_linear():
    """Reuse the saved linear scores. Delete linear.csv to compute them again."""
    file = TUNING_DIR / "linear.csv"
    if not file.exists():
        score_linear().to_csv(file, index=False)
    return pd.read_csv(file)


def compare_settings(networks):
    """Mean NSE of each setting, and how much it moves from seed to seed."""
    setting = ["Window", "Water level"]
    by_horizon = networks.pivot_table(index=setting, columns="Horizon", values="NSE")
    by_horizon.columns = [f"NSE h={horizon}" for horizon in by_horizon]
    # One average per seed first, so the spread is the seed noise of the setting
    per_seed = networks.groupby(setting + ["Seed"])["NSE"].mean().groupby(setting)
    table = by_horizon.assign(**{"Mean NSE": per_seed.mean(), "Seed std": per_seed.std()})
    return table.sort_values("Mean NSE", ascending=False)


def plot_settings(scores, path):
    """Mean NSE against window length, with bars of one standard deviation."""
    figure, axes = plt.subplots(len(HORIZONS), len(CELLS), figsize=(11, 6),
                                sharex=True, sharey="row", layout="constrained")
    for row, horizon in zip(axes, HORIZONS):
        for ax, model in zip(row, CELLS):
            panel = scores[(scores["Horizon"] == horizon) & (scores["Model"] == model)]
            for water_level, color in COLORS.items():
                nse = panel[panel["Water level"] == water_level].groupby("Window")["NSE"]
                ax.errorbar(range(len(WINDOWS)), nse.mean(), yerr=nse.std().fillna(0), color=color,
                            linewidth=2, elinewidth=1.2, capsize=4, marker="o", markersize=7, markeredgecolor="white",
                            label=f"{water_level.capitalize()} water level")
            days = "1 day" if horizon == 1 else f"{horizon} days"
            ax.set_title(f"{model}, {days} ahead", color=TEXT, fontsize=11, loc="left")
            ax.set_xticks(range(len(WINDOWS)), WINDOWS)
            ax.grid(axis="y", color=GRID, linewidth=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
            ax.tick_params(colors=MUTED, length=0)
        row[0].set_ylabel("Validation NSE", color=MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("Window length (days)", color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", ncols=2, frameon=False, labelcolor=TEXT)
    figure.suptitle(f"Window length and water level: mean of {len(SEEDS)} seeds, bars show ± 1 std", color=TEXT, x=0.01, ha="left")
    figure.savefig(path, dpi=150)


if __name__ == "__main__":
    networks = read_networks()
    linear = read_linear()

    print("Networks: NSE averaged over RNN, LSTM, GRU and the seeds")
    print(compare_settings(networks).to_string(float_format="%.4f"))
    setting = ["Window", "Water level"]
    print("\nNSE per model")
    print(pd.concat([networks, linear]).pivot_table(
        index=setting, columns=["Horizon", "Model"], values="NSE").to_string(float_format="%.3f"))
    plot_settings(networks, TUNING_DIR.parent / "tuning.png")
