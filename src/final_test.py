"""Train every model with the fixed settings and score it once.

    python src/final_test.py val     rehearsal on the validation period
    python src/final_test.py test    final run, refused if results already exist
"""
import sys
import time

import pandas as pd
import torch

from baselines import HORIZONS, climatology, daily_means, linear_regression, persistence, unscale
from data import INPUTS, SPLITS, TARGET, load_station, make_windows, scale
from evaluate import evaluate, peak_scores
from models import CELLS, Forecaster, count_parameters
from train import DEVICE, RESULTS_DIR, SEEDS, load_tensors, predict, train, train_one_epoch

# Settings fixed on validation in step 2.5. Do not change them after a test score.
WINDOW = 7
NETWORK_INPUTS = [name for name in INPUTS if name != "water_level_obs"]
LINEAR_INPUTS = INPUTS

FINAL_DIR = RESULTS_DIR / "final"
CHECKPOINT_DIR = RESULTS_DIR.parent / "checkpoints"
METRICS = ["NSE", "KGE", "RMSE", "Peak bias %", "Peak error %", "Seconds"]


def forecast_baselines(table, split, horizon):
    """Observed discharge and the three baseline forecasts, in m3/s."""
    scaled, mean, std = scale(table)
    X_train, y_train, _ = make_windows(scaled, "train", WINDOW, horizon, LINEAR_INPUTS)
    X, y, dates = make_windows(scaled, split, WINDOW, horizon, LINEAR_INPUTS)
    start, end = SPLITS["train"]
    means = daily_means(table.loc[start:end, TARGET])
    columns = {
        "Observed": unscale(y, mean, std),
        "Persistence": unscale(persistence(X), mean, std),
        "Climatology": climatology(means, dates),
        "Linear regression": unscale(linear_regression(X_train, y_train, X), mean, std),
    }
    return pd.DataFrame(columns, index=dates)


def warm_up(train_data):
    """One unused epoch per network, so GPU start-up is not counted in the times."""
    for cell in CELLS:
        model = Forecaster(cell, len(NETWORK_INPUTS)).to(DEVICE)
        train_one_epoch(model, torch.optim.Adam(model.parameters()), *train_data)


def save_network(model, cell, horizon, seed, mean, std):
    """Keep all that is needed to forecast later: weights, inputs and scaling."""
    content = {
        "weights": model.state_dict(), "cell": cell, "horizon": horizon, "window": WINDOW,
        "inputs": NETWORK_INPUTS, "mean": mean.to_dict(), "std": std.to_dict(),
    }
    torch.save(content, CHECKPOINT_DIR / f"{cell}_h{horizon}_seed{seed}.pt")


def forecast_networks(table, split, horizon):
    """One forecast column per network and seed, with training time and size."""
    scaled, mean, std = scale(table)
    data = {name: load_tensors(scaled, name, horizon, WINDOW, NETWORK_INPUTS)
            for name in {"train", "val", split}}
    warm_up(data["train"][:2])
    X, _, dates = data[split]
    columns, details = {}, {}
    for cell in CELLS:
        for seed in SEEDS:
            start = time.perf_counter()
            # Early stopping always uses the validation period, never the test period
            model, _, _ = train(cell, data["train"][:2], data["val"][:2], seed)
            seconds = time.perf_counter() - start
            columns[(cell, seed)] = unscale(predict(model, X).cpu().numpy(), mean, std)
            details[(cell, seed)] = {"Seconds": seconds, "Parameters": count_parameters(model)}
            save_network(model, cell, horizon, seed, mean, std)
    return pd.DataFrame(columns, index=dates), details


def score(observed, forecast):
    return {**evaluate(observed, forecast), **peak_scores(observed, forecast, observed.index)}


def run(split):
    """Forecast and score every model. Return the scores and the daily forecasts."""
    table = load_station()
    rows, forecasts = [], {}
    for horizon in HORIZONS:
        baselines = forecast_baselines(table, split, horizon)
        networks, details = forecast_networks(table, split, horizon)
        assert baselines.index.equals(networks.index), "models have different dates"
        observed = baselines["Observed"]
        for model in baselines.columns[1:]:
            rows.append({"Model": model, "Horizon": horizon, **score(observed, baselines[model])})
        for cell, seed in networks:
            rows.append({"Model": cell, "Horizon": horizon, "Seed": seed,
                         **score(observed, networks[(cell, seed)]), **details[(cell, seed)]})
        networks.columns = [f"{cell} seed {seed}" for cell, seed in networks]
        forecasts[horizon] = baselines.join(networks)
    return pd.DataFrame(rows), forecasts


def summary(scores):
    """Mean over the seeds, with ± standard deviation for the networks."""
    groups = scores.groupby(["Horizon", "Model"], sort=False)[METRICS]
    mean, std = groups.mean(), groups.std()
    text = mean.map("{:.3f}".format)
    return text.where(std.isna(), text + " ± " + std.map("{:.3f}".format)).replace("nan", "-")


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else ""
    if split not in ("val", "test"):
        raise SystemExit("Choose val or test")
    scores_file = FINAL_DIR / f"{split}_scores.csv"
    if split == "test" and scores_file.exists():
        raise SystemExit("The test period was already used. Results are in results/final/.")
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)

    scores, forecasts = run(split)
    scores.to_csv(scores_file, index=False)
    for horizon, table in forecasts.items():
        table.to_csv(FINAL_DIR / f"{split}_forecasts_h{horizon}.csv", index_label="date", float_format="%.4f")
    print(f"Scores on the {split} period (m3/s), {len(forecasts[1])} days")
    print(summary(scores).to_string())
