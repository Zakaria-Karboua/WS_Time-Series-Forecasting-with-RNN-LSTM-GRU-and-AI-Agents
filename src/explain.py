"""Are the reasons given by the agent true? Validation period only.

    python src/explain.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tools
from agent import NAMES
from baselines import HORIZONS
from data import TARGET, load_station, make_windows
from evaluate import nse
from final_test import NETWORK_INPUTS, WINDOW
from train import RESULTS_DIR

# Settings
REPEATS = 10  # shuffles per input
SEED = 0
EXPLAIN_DIR = RESULTS_DIR / "agent"


def validation_windows(table, known, horizon):
    """Scaled windows and the observed flow in m3/s."""
    scaled = table.copy()
    scaled[NETWORK_INPUTS] = (table[NETWORK_INPUTS] - known["mean"]) / known["std"]
    X, _, dates = make_windows(scaled, "val", WINDOW, horizon, NETWORK_INPUTS)
    return X, table[TARGET].loc[dates].to_numpy(), dates


def permutation_importance(X, observed, networks, known, random):
    """NSE lost when the weeks of one input are shuffled between days."""
    def score(windows):
        return nse(observed, tools.ask_networks(windows, networks, known).mean(axis=0))

    normal, losses = score(X), []
    for column in range(X.shape[2]):
        shuffled, scores = X.copy(), []
        for _ in range(REPEATS):
            shuffled[:, :, column] = X[random.permutation(len(X)), :, column]
            scores.append(score(shuffled))
        losses.append(normal - np.mean(scores))
    return np.array(losses)


def swap_effects(X, networks, known, random):
    """What each input adds to each forecast, compared with other real weeks.

    A second way to measure the reasons. It does not use the average week or
    the Shapley orders, so it can confirm or contradict the agent.
    """
    normal = tools.ask_networks(X, networks, known).mean(axis=0)
    effects = np.zeros((len(X), X.shape[2]))
    for column in range(X.shape[2]):
        for _ in range(REPEATS):
            swapped = X.copy()
            swapped[:, :, column] = X[random.permutation(len(X)), :, column]
            answer = tools.ask_networks(swapped, networks, known).mean(axis=0)
            effects[:, column] += (normal - answer) / REPEATS
    return effects


def check_horizon(table, known, horizon):
    """All the checks for one horizon: a table per input, and a few numbers."""
    random = np.random.default_rng(SEED)
    networks = tools.load_networks(horizon)
    X, observed, dates = validation_windows(table, known, horizon)
    average_week, effects = tools.share_effects(X, networks, known)
    forecast = tools.ask_networks(X, networks, known).mean(axis=0)
    second = swap_effects(X, networks, known, random)

    inputs = pd.DataFrame({
        "Horizon": horizon, "Input": [NAMES[name] for name in NETWORK_INPUTS],
        "NSE lost when shuffled": permutation_importance(X, observed, networks, known, random),
        "Average size of the reason": np.abs(effects).mean(axis=0),
        "Daily agreement (correlation)": [np.corrcoef(effects[:, i], second[:, i])[0, 1]
                                          for i in range(X.shape[2])],
    })
    days, top = np.arange(len(X)), np.abs(effects).argmax(axis=1)
    same_sign = np.sign(effects[days, top]) == np.sign(second[days, top])
    today = table[TARGET].loc[dates - pd.Timedelta(days=horizon)].to_numpy()
    rain = effects[:, NETWORK_INPUTS.index(tools.RAIN)]
    numbers = {
        "Horizon": horizon,
        "Largest error in the sum of reasons (m3/s)": np.abs(average_week + effects.sum(axis=1) - forecast).max(),
        "Main reason: both measures say adds, or both say removes (%)": 100 * same_sign.mean(),
        "Days when rain adds 1 m3/s or more": int((rain >= 1).sum()),
        "River really rose on those days (%)": 100 * (observed > today)[rain >= 1].mean(),
        "River rose on all days (%)": 100 * (observed > today).mean(),
    }
    return inputs, numbers


def plot_inputs(inputs, path):
    """Permutation importance beside the reasons of the agent."""
    measures = ["NSE lost when shuffled", "Average size of the reason"]
    order = inputs.groupby("Input")[measures[1]].mean().sort_values().index
    figure, axes = plt.subplots(len(HORIZONS), 2, figsize=(10, 5.5), sharey=True, layout="constrained")
    for row, horizon in zip(axes, HORIZONS):
        part = inputs[inputs["Horizon"] == horizon].set_index("Input").loc[order]
        for ax, measure in zip(row, measures):
            bars = ax.barh(part.index, part[measure], height=0.5, color="#257de0")
            ax.bar_label(bars, fmt="%.2f", padding=4, color="#191919")
            days = "1 day" if horizon == 1 else f"{horizon} days"
            unit = " (m³/s)" if "size" in measure else ""
            ax.set_title(f"{days} ahead: {measure}{unit}", loc="left", fontsize=11, color="#191919")
            ax.margins(x=0.12)
            ax.set_xticks([])
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            ax.spines["left"].set_color("#e4e4e4")
            ax.tick_params(length=0, colors="#666666")
    figure.savefig(path, dpi=150)


if __name__ == "__main__":
    table = load_station()
    known = tools.learn_from_training(table)
    results = [check_horizon(table, known, horizon) for horizon in HORIZONS]
    inputs = pd.concat([result[0] for result in results])
    numbers = pd.DataFrame([result[1] for result in results]).set_index("Horizon").T
    EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)
    inputs.to_csv(EXPLAIN_DIR / "importance.csv", index=False)
    numbers.to_csv(EXPLAIN_DIR / "reason_checks.csv", index_label="Check")
    plot_inputs(inputs, EXPLAIN_DIR / "importance.png")
    print(inputs.to_string(index=False, float_format="%.3f"))
    print("\n" + numbers.to_string(float_format="%.2f"))
