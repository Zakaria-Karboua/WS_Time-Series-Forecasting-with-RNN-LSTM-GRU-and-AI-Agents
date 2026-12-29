"""Extra checks for the report. Validation period only (1990-1999), in m3/s.

    python src/extra_checks.py            all the checks
    python src/extra_checks.py mlp        a. MLP, and b. MLP with perfect weather
    python src/extra_checks.py broken     c. broken data, with a repaired GRU
    python src/extra_checks.py ranges     d. likely range when the flow rises fast
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import tools
from baselines import unscale
from benchmark import FAULTS, WORKERS, run_faults, start_worker
from config import (FINAL_DIR, FINAL_WINDOW, HORIZONS, NETWORK_INPUTS, RESULTS_DIR,
                    SEEDS, SPLITS, TARGET)
from data import load_station, make_windows, scale
from evaluate import evaluate
from models import MLP, count_parameters
from train import DEVICE, fit, predict

# Settings
MLP_DAYS = [1, 3, 7]
WEATHER = [name for name in NETWORK_INPUTS if name != TARGET]
PERFECT = "MLP + perfect weather, upper bound, not a real forecast"
FAST_RISE = 5.0  # m3/s
EXTRA_DIR = RESULTS_DIR / "extra"


def load_validation_table():
    """Daily table without the test period, so it cannot be used by mistake."""
    return load_station().loc[:SPLITS["val"][1]]


# --- a and b. MLP ---

def mlp_data(scaled, split, horizon, days, perfect_weather):
    """The last `days` days in one row, on the same dates as the networks."""
    X, y, dates = make_windows(scaled, split, FINAL_WINDOW, horizon, NETWORK_INPUTS)
    parts = [X[:, -days:].reshape(len(X), -1)]
    if perfect_weather:
        # Observed weather of days t+1 to t+h: nobody knows it on day t
        weather, last = scaled[WEATHER].to_numpy("float32"), scaled.index.get_indexer(dates)
        parts += [weather[last - ahead] for ahead in range(horizon)]
    X = np.concatenate(parts, axis=1)
    return torch.tensor(X, device=DEVICE), torch.tensor(y, device=DEVICE)


def check_mlp():
    """Train the MLP with 5 seeds, with and without the weather of the coming days."""
    scaled, mean, std = scale(load_validation_table())
    rows = []
    for horizon in HORIZONS:
        for perfect_weather in (False, True):
            for days in MLP_DAYS:
                train_data = mlp_data(scaled, "train", horizon, days, perfect_weather)
                X_val, y_val = mlp_data(scaled, "val", horizon, days, perfect_weather)
                observed = unscale(y_val.cpu().numpy(), mean, std)
                for seed in SEEDS:
                    torch.manual_seed(seed)
                    model, _, best_epoch = fit(MLP(X_val.shape[1]).to(DEVICE), train_data, (X_val, y_val))
                    forecast = unscale(predict(model, X_val).cpu().numpy(), mean, std)
                    rows.append({"Model": PERFECT if perfect_weather else "MLP", "Days": days,
                                 "Horizon": horizon, "Seed": seed, **evaluate(observed, forecast),
                                 "Best epoch": best_epoch, "Parameters": count_parameters(model)})
    scores = pd.DataFrame(rows)
    scores.to_csv(EXTRA_DIR / "mlp_scores.csv", index=False)
    saved = pd.read_csv(FINAL_DIR / "val_scores.csv").assign(Days=FINAL_WINDOW)
    networks = saved[~saved["Model"].isin(["Persistence", "Climatology"])]
    print_mean_and_std(pd.concat([networks, scores]))


def print_mean_and_std(scores):
    groups = scores.groupby(["Horizon", "Model", "Days"], sort=False)[["NSE", "KGE", "RMSE"]]
    mean, std = groups.mean(), groups.std()
    text = mean.map("{:.3f}".format)
    print("\nMLP AGAINST THE NETWORKS (mean ± standard deviation over the seeds)")
    print(text.where(std.isna(), text + " ± " + std.map("{:.3f}".format)).sort_index(level=0, sort_remaining=False).to_string())


# --- c. Broken data ---

def gru_forecasts(table, dates, known, networks, fault, repair):
    """The 5 GRUs, 1 day ahead, with the same broken values on every date."""
    values = table[NETWORK_INPUTS].to_numpy()
    today = table.index.get_indexer(dates) - 1
    windows = np.stack([values[today - back] for back in range(FINAL_WINDOW - 1, -1, -1)], axis=1)
    if fault:
        name, wrong, count = FAULTS[fault]
        column = NETWORK_INPUTS.index(name)
        # The last good value is the one just before the broken days
        last_good = values[today - count, column][:, None]
        windows[:, -count:, column] = last_good if repair else wrong
    scaled = (windows - known["mean"].to_numpy()) / known["std"].to_numpy()
    return tools.ask_networks(scaled, networks, known)


def score_broken(method, runs, observed, flood):
    """Mean over the runs: answers, errors, floods caught and false alarms."""
    floods, rows = observed >= flood, []
    for forecast in runs:
        answered = ~np.isnan(forecast)
        error = np.where(answered, forecast - observed, np.nan)
        if answered.any():
            rows.append([np.sqrt(np.nanmean(error**2)), np.sqrt(np.nanmean(error[floods] ** 2)),
                         (forecast[floods] >= flood).sum(), (forecast[~floods] >= flood).sum()])
    scores = np.mean(rows, axis=0) if rows else [np.nan, np.nan, 0, 0]
    return {"Method": method, "Answers %": 100 * np.mean([~np.isnan(run) for run in runs]),
            "RMSE, all days": scores[0], "RMSE, flood days": scores[1], "Floods caught": scores[2],
            "False alarms": scores[3]}


def check_broken():
    """Agent, plain GRU and GRU + last good value, on every validation day."""
    table = load_validation_table()
    known = tools.learn_from_training(table)
    networks = {name: model for name, model in tools.load_networks(1).items() if name.startswith("GRU")}
    dates = pd.date_range(*SPLITS["val"])
    observed = table[TARGET][dates].to_numpy()

    years = [list(days) for _, days in dates.to_series().groupby(dates.year)]
    jobs = [(fault, days) for fault in FAULTS for days in years]
    with Pool(WORKERS, initializer=start_worker) as pool:
        agent = pd.DataFrame(sum(pool.map(run_faults, jobs, chunksize=1), []))

    healthy = pd.read_csv(FINAL_DIR / "val_forecasts_h1.csv", index_col="date", parse_dates=True)
    average = healthy[[name for name in healthy if "seed" in name]].mean(axis=1).clip(lower=0)
    rows = [{"Data": "good", **score_broken("Agent", [average.to_numpy()], observed, known["flood"])},
            {"Data": "good", **score_broken("GRU, plain call", gru_forecasts(
                table, dates, known, networks, None, False), observed, known["flood"])}]
    for fault in FAULTS:
        ours = agent[agent["fault"] == fault].set_index("date")["Agent"][dates].to_numpy()
        plain = gru_forecasts(table, dates, known, networks, fault, repair=False)
        repaired = gru_forecasts(table, dates, known, networks, fault, repair=True)
        for method, runs in (("Agent", [ours]), ("GRU, plain call", plain),
                             ("GRU + last good value", repaired)):
            rows.append({"Data": fault, **score_broken(method, runs, observed, known["flood"])})
    scores = pd.DataFrame(rows)
    scores.to_csv(EXTRA_DIR / "broken_data.csv", index=False)
    print(f"\nBROKEN DATA, 1 day ahead, {len(dates)} days, {(observed >= known['flood']).sum()} flood days")
    print(scores.to_string(index=False, float_format="%.2f"))


# --- d. Likely range when the flow rises fast ---

def check_ranges():
    """How often the observed flow is inside the range the agent gave (1991-1999)."""
    daily = pd.read_csv(RESULTS_DIR / "agent" / "benchmark_val_daily.csv", parse_dates=["date"])
    flow = load_validation_table()[TARGET]
    rows = []
    for horizon, days in daily.groupby("horizon"):
        today = days["date"] - pd.Timedelta(days=horizon)
        observed, now = flow[days["date"]].to_numpy(), flow[today].to_numpy()
        yesterday = flow[today - pd.Timedelta(days=1)].to_numpy()
        inside = (observed >= days["low"]) & (observed <= days["high"])
        above = observed > days["high"]
        groups = {
            "all days": np.full(len(days), True),
            f"flow rises over {FAST_RISE:.0f} from today to the target day": observed - now > FAST_RISE,
            f"flow already rose over {FAST_RISE:.0f} since yesterday": now - yesterday > FAST_RISE,
        }
        for name, chosen in groups.items():
            rows.append({"Horizon": horizon, "Days": name, "Count": int(chosen.sum()),
                         "Inside range %": 100 * inside[chosen].mean(), "Above range %": 100 * above[chosen].mean()})
    scores = pd.DataFrame(rows)
    scores.to_csv(EXTRA_DIR / "range_when_rising.csv", index=False)
    print("\nLIKELY RANGE (goal: 80 % inside)")
    print(scores.to_string(index=False, float_format="%.1f"))


CHECKS = {"mlp": check_mlp, "broken": check_broken, "ranges": check_ranges}

if __name__ == "__main__":
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or CHECKS:
        CHECKS[name]()
