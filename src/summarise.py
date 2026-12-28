"""Average the validation scores over the seeds and plot the learning curves.

Run src/train.py first: this file only reads what it saved in results/.
"""
import matplotlib.pyplot as plt
import pandas as pd

from baselines import HORIZONS
from models import CELLS
from train import RESULTS_DIR, SEEDS

# Settings
METRICS = ["NSE", "KGE", "RMSE"]
LINES = {"train_loss": ("Training", "#257de0"), "val_loss": ("Validation", "#f47230")}
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def read_seeds(name):
    """Stack one kind of result file for all the seeds."""
    files = [RESULTS_DIR / f"{name}_seed{seed}.csv" for seed in SEEDS]
    return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)


def mean_and_std(scores):
    """One row per model and horizon, written as mean ± standard deviation."""
    groups = scores.groupby(["Horizon", "Model"], sort=False)[METRICS]
    mean, std = groups.mean(), groups.std()
    return mean.map("{:.3f}".format) + " ± " + std.map("{:.3f}".format)


def draw_panel(ax, curves):
    """One thin line per seed, and a dot at the epoch that was kept."""
    for _, run in curves.groupby("seed"):
        for column, (_, color) in LINES.items():
            ax.plot(run["epoch"], run[column], color=color, linewidth=1.2, alpha=0.8)
        best = run.loc[run["val_loss"].idxmin()]
        ax.plot(best["epoch"], best["val_loss"], "o", color=LINES["val_loss"][1],
                markersize=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)


def plot_curves(curves, path):
    figure, axes = plt.subplots(len(HORIZONS), len(CELLS), figsize=(11, 6.5),
                                sharex="row", sharey="row", layout="constrained")
    for row, horizon in zip(axes, HORIZONS):
        for ax, cell in zip(row, CELLS):
            draw_panel(ax, curves[(curves["horizon"] == horizon) & (curves["model"] == cell)])
            days = "1 day" if horizon == 1 else f"{horizon} days"
            ax.set_title(f"{cell}, {days} ahead", color=TEXT, fontsize=11, loc="left")
        row[0].set_ylim(bottom=0)  # after drawing the whole row, so no line is cut
        row[0].set_ylabel("Loss (MSE, scaled discharge)", color=MUTED)
    for ax in axes[-1]:
        ax.set_xlabel("Epoch", color=MUTED)

    keys = [plt.Line2D([], [], color=color, linewidth=2, label=name) for name, color in LINES.values()]
    keys.append(plt.Line2D([], [], marker="o", linestyle="", markersize=8,
                           color=LINES["val_loss"][1], label="Epoch kept"))
    figure.legend(handles=keys, loc="outside upper right", ncols=3, frameon=False, labelcolor=TEXT)
    figure.suptitle(f"Learning curves, {len(SEEDS)} seeds per network", color=TEXT, x=0.01, ha="left")
    figure.savefig(path, dpi=150)


if __name__ == "__main__":
    scores = read_seeds("validation_scores")
    print(f"Validation scores (m3/s), mean ± standard deviation over {len(SEEDS)} seeds")
    print(mean_and_std(scores).to_string())
    plot_curves(read_seeds("learning_curves"), RESULTS_DIR / "learning_curves.png")
