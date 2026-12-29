"""Compare the agent with the plain GRU call and persistence, every day.

    python src/benchmark.py val     rehearsal on 1991-1999
    python src/benchmark.py test    2000-2020, refused if results already exist
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import tools
from agent import RiverAgent
from baselines import HORIZONS
from data import SPLITS, TARGET, load_station
from evaluate import evaluate
from final_test import FINAL_DIR
from train import RESULTS_DIR, SEEDS

# Settings
PERIODS = {"val": ("1991-01-08", "1999-12-31"), "test": SPLITS["test"]}  # target days
WORKERS = 4
FAULT_DAYS = 200  # random days on which the data are broken on purpose
SEED = 0
BENCHMARK_DIR = RESULTS_DIR / "agent"
FAULTS = {  # name: (input, value written, on how many of the last days)
    "rain missing today": (tools.RAIN, np.nan, 1),
    "flow missing today": (TARGET, np.nan, 1),
    "flow sensor at -5": (TARGET, -5.0, 1),
    "temperature sensor at 99": ("temperature_mean", 99.0, 1),
    "flow missing all week": (TARGET, np.nan, 7),
}
agent = None  # each worker loads its own agent


def start_worker():
    global agent
    torch.set_num_threads(1)
    agent = RiverAgent(load_station())


def run_agent(job):
    """Run the real agent on a list of target days."""
    horizon, days = job
    rows = []
    for day in days:
        result = agent.run(day - pd.Timedelta(days=horizon), horizon)
        limits = result.get("range") or {}
        rows.append({"date": day, "horizon": horizon, "forecast": result["forecast"],
                     "low": limits.get("low"), "high": limits.get("high"),
                     "alert": result["alert"], "confidence": result["confidence"],
                     "closer look": bool(result.get("worries"))})
    return rows


def run_faults(job):
    """Same broken data for the agent and for a plain GRU call, 1 day ahead."""
    fault, days = job
    column, value, count = FAULTS[fault]
    healthy, networks = agent.table, agent.networks[1]
    gru = {"GRU": networks["GRU_h1_seed0"]}
    rows = []
    for day in days:
        today = day - pd.Timedelta(days=1)
        broken = healthy.loc[:today].copy()
        broken.loc[today - pd.Timedelta(days=count - 1):, column] = value
        agent.table = broken
        plain = tools.ask_networks([tools.last_window(broken, agent.known)], gru, agent.known)
        rows.append({"fault": fault, "date": day, "observed": healthy[TARGET][day],
                     "Agent": agent.run(today, 1)["forecast"], "GRU, plain call": plain[0, 0]})
        agent.table = healthy
    return rows


def load_forecasts(split, horizon):
    """Week 2 forecasts of the plain models on the benchmark days."""
    file = FINAL_DIR / f"{split}_forecasts_h{horizon}.csv"
    table = pd.read_csv(file, index_col="date", parse_dates=True)
    return table.loc[PERIODS[split][0]:PERIODS[split][1]]


def compare_accuracy(daily, models):
    """Scores in m3/s. The GRU line is the mean of its 5 seeds, each used alone."""
    rows = []
    for horizon in HORIZONS:
        observed = models[horizon]["Observed"]
        ours = daily[daily["horizon"] == horizon].set_index("date")["forecast"]
        seeds = [models[horizon][f"GRU seed {seed}"] for seed in SEEDS]
        gru = pd.DataFrame([evaluate(observed, seed) for seed in seeds]).mean()
        yearly = lambda forecast: ((forecast - observed) ** 2).groupby(observed.index.year).sum()
        better = yearly(ours) < sum(yearly(seed) for seed in seeds) / len(seeds)
        rows.append({"Horizon": horizon, "Method": "Agent", **evaluate(observed, ours),
                     "Years better than GRU": f"{better.sum()} of {len(better)}"})
        rows.append({"Horizon": horizon, "Method": "GRU, plain call", **gru})
        rows.append({"Horizon": horizon, "Method": "Persistence",
                     **evaluate(observed, models[horizon]["Persistence"])})
    return pd.DataFrame(rows).fillna("-")


def compare_alerts(daily, models, flood):
    """Flood days caught and false alarms, 1 day ahead."""
    table, ours = models[1], daily[daily["horizon"] == 1].set_index("date")
    real = table["Observed"] >= flood
    alarms = {
        "Agent, warning": ours["alert"] == "WARNING",
        "Agent, warning or watch": ours["alert"].isin(["WARNING", "WATCH"]),
        "GRU, plain call": [table[f"GRU seed {seed}"] >= flood for seed in SEEDS],
        "Persistence": table["Persistence"] >= flood,
    }
    rows = []
    for method, alarm in alarms.items():
        runs = alarm if isinstance(alarm, list) else [alarm]
        rows.append({"Method": method, "Flood days": int(real.sum()),
                     "Caught": np.mean([(run & real).sum() for run in runs]),
                     "False alarms": np.mean([(run & ~real).sum() for run in runs])})
    return pd.DataFrame(rows)


def check_ranges(daily, models):
    """How often the observation is inside the likely range, and errors by confidence."""
    rows = []
    for horizon in HORIZONS:
        ours = daily[daily["horizon"] == horizon].set_index("date")
        observed = models[horizon]["Observed"]
        inside = (observed >= ours["low"]) & (observed <= ours["high"])
        rows.append({"Horizon": horizon, "Days": "all", "Count": len(ours), "Inside range %": 100 * inside.mean(),
                     "RMSE": evaluate(observed, ours["forecast"])["RMSE"]})
        for level in ("high", "medium", "low"):
            days = ours.index[ours["confidence"] == level]
            if len(days):
                error = ours["forecast"][days] - observed[days]
                rows.append({"Horizon": horizon, "Days": f"{level} confidence", "Count": len(days),
                             "Inside range %": 100 * inside[days].mean(), "RMSE": np.sqrt((error**2).mean())})
    return pd.DataFrame(rows)


def compare_faults(faults):
    """With broken data: how often is there an answer, and how wrong is it?"""
    rows = []
    for fault, table in faults.groupby("fault", sort=False):
        for method in ("Agent", "GRU, plain call"):
            answered = table[table[method].notna()]
            error = answered[method] - answered["observed"]
            rows.append({"Fault": fault, "Method": method, "Answers %": 100 * len(answered) / len(table),
                         "RMSE": np.sqrt((error**2).mean()) if len(answered) else np.nan})
    return pd.DataFrame(rows)


def measure_time(days):
    """Milliseconds per forecast, one at a time, after loading."""
    start_worker()
    gru = {"GRU": agent.networks[1]["GRU_h1_seed0"]}
    start = time.perf_counter()
    run_agent((1, days))
    middle = time.perf_counter()
    for day in days:
        history = agent.table.loc[: day - pd.Timedelta(days=1)]
        tools.ask_networks([tools.last_window(history, agent.known)], gru, agent.known)
    end = time.perf_counter()
    return pd.DataFrame({"Method": ["Agent", "GRU, plain call"],
                         "ms per forecast": [1000 * (middle - start) / len(days), 1000 * (end - middle) / len(days)]})


def run_everything(split):
    models = {horizon: load_forecasts(split, horizon) for horizon in HORIZONS}
    jobs = [(horizon, list(days)) for horizon in HORIZONS
            for _, days in models[horizon].index.to_series().groupby(models[horizon].index.year)]
    chosen = np.random.default_rng(SEED).choice(models[1].index, FAULT_DAYS, replace=False)
    fault_jobs = [(fault, list(pd.DatetimeIndex(chosen))) for fault in FAULTS]
    with Pool(WORKERS, initializer=start_worker) as pool:
        daily = pd.DataFrame(sum(pool.map(run_agent, jobs, chunksize=1), []))
        faults = pd.DataFrame(sum(pool.map(run_faults, fault_jobs, chunksize=1), []))
    flood = tools.learn_from_training(load_station())["flood"]
    tables = {
        "accuracy": compare_accuracy(daily, models), "alerts": compare_alerts(daily, models, flood),
        "ranges": check_ranges(daily, models), "faults": compare_faults(faults),
        "time": measure_time(list(pd.DatetimeIndex(chosen))),
    }
    return daily, tables


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else ""
    if split not in PERIODS:
        raise SystemExit("Choose val or test")
    daily_file = BENCHMARK_DIR / f"benchmark_{split}_daily.csv"
    if split == "test" and daily_file.exists():
        raise SystemExit("The benchmark on the test period was already done. See results/agent/.")
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    daily, tables = run_everything(split)
    daily.to_csv(daily_file, index=False, float_format="%.4f")
    for name, table in tables.items():
        table.to_csv(BENCHMARK_DIR / f"benchmark_{split}_{name}.csv", index=False)
        print(f"\n{name.upper()}\n" + table.to_string(index=False, float_format="%.3f"))
