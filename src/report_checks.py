"""Numbers of the Week 2 and Week 3 reports that no other script prints.

It only reads saved forecasts. It trains nothing and runs no model.

    python src/report_checks.py
"""
import numpy as np
import pandas as pd

import tools
from config import FINAL_DIR, HORIZONS, RESULTS_DIR
from data import load_station

# Settings
SEED = 0
DRAWS = 5000
COMPARISONS = [  # (model, compared with)
    ("RNN", "Linear regression"), ("LSTM", "Linear regression"), ("GRU", "Linear regression"),
    ("GRU", "LSTM"), ("GRU", "RNN"), ("LSTM", "RNN"), ("Agent", "GRU"),
]
CHECKS_DIR = RESULTS_DIR / "report"


def read_forecasts(split, horizon):
    """Saved forecasts of every model, with the agent's forecast, range and alert."""
    forecasts = pd.read_csv(FINAL_DIR / f"{split}_forecasts_h{horizon}.csv",
                            index_col="date", parse_dates=True)
    agent = pd.read_csv(RESULTS_DIR / "agent" / f"benchmark_{split}_daily.csv",
                        index_col="date", parse_dates=True)
    agent = agent[agent["horizon"] == horizon].rename(columns={"forecast": "Agent"})
    return forecasts.join(agent[["Agent", "low", "high", "alert"]], how="inner")


def runs_of(table, model):
    """The 5 columns of a network, or the single column of another method."""
    return table[[name for name in table if name == model or name.startswith(f"{model} seed")]]


# --- 95 % intervals, test period ---

def yearly_errors(table, model):
    """Sum of squared errors of each year, averaged over the seeds."""
    squared = runs_of(table, model).sub(table["Observed"], axis=0) ** 2
    return squared.mean(axis=1).groupby(table.index.year).sum().to_numpy()


def check_intervals():
    """Draw whole years again and again: does the NSE gain stay above zero?"""
    random, rows = np.random.default_rng(SEED), []
    for horizon in HORIZONS:
        table = read_forecasts("test", horizon)
        observed = table["Observed"]
        spread = ((observed - observed.mean()) ** 2).groupby(table.index.year).sum().to_numpy()
        years = random.integers(0, len(spread), (DRAWS, len(spread)))  # one row = one draw of years
        for model, other in COMPARISONS:
            errors, other_errors = yearly_errors(table, model), yearly_errors(table, other)
            # NSE = 1 - errors / spread, so the gain is the difference of the errors / spread
            gains = (other_errors - errors)[years].sum(axis=1) / spread[years].sum(axis=1)
            low, high = np.percentile(gains, [2.5, 97.5])
            rows.append({"Horizon": horizon, "Model": model, "Compared with": other,
                         "NSE gain": (other_errors - errors).sum() / spread.sum(),
                         "Low": low, "High": high, "Clear": low > 0 or high < 0,
                         "Years better": int((errors < other_errors).sum()), "Years": len(spread)})
    return pd.DataFrame(rows)


# --- Floods, 1 day ahead ---

def find_floods(table, flood):
    """Flood days, and first days: a flood day after a day without flood."""
    is_flood = table["Observed"] >= flood
    return is_flood, is_flood & (table["Persistence"] < flood)  # persistence = flow of the day before


def check_test_floods(flood):
    """Flood days, first flood days and false alarms on the test period."""
    table = read_forecasts("test", 1)
    is_flood, is_first = find_floods(table, flood)
    methods = {
        "Agent, warning": table[["alert"]] == "WARNING",
        "Agent, warning or watch": table[["alert"]].isin(["WARNING", "WATCH"]),
        "GRU, plain call (mean of 5)": runs_of(table, "GRU") >= flood,
        "Persistence": runs_of(table, "Persistence") >= flood,
    }
    return pd.DataFrame([{
        "Method": name,
        "Flood days": is_flood.sum(), "Caught": alarms[is_flood].sum().mean(),
        "First days": is_first.sum(), "First days caught": alarms[is_first].sum().mean(),
        "False alarms": alarms[~is_flood].sum().mean(),
    } for name, alarms in methods.items()])


def check_flood_starts(flood):
    """The first flood days of 1991-1999, with the agent's answer the day before."""
    table = read_forecasts("val", 1)
    _, is_first = find_floods(table, flood)
    starts = table.loc[is_first, ["Persistence", "Agent", "low", "high", "alert", "Observed"]]
    starts = starts.rename(columns={"Persistence": "Flow the day before", "Agent": "Forecast",
                                    "low": "Low", "high": "High", "alert": "Alert"})
    starts["Range held"] = starts["Observed"].between(starts["Low"], starts["High"])
    starts["Warning and range held"] = (starts["Alert"] == "WARNING") & starts["Range held"]
    return starts


if __name__ == "__main__":
    CHECKS_DIR.mkdir(parents=True, exist_ok=True)
    flood = tools.learn_from_training(load_station())["flood"]

    intervals = check_intervals()
    intervals.to_csv(CHECKS_DIR / "test_intervals.csv", index=False)
    print(f"NSE GAIN, test 2000-2020, 95 % interval from {DRAWS} draws of whole years")
    print(intervals.to_string(index=False, float_format="%.4f"))

    floods = check_test_floods(flood)
    floods.to_csv(CHECKS_DIR / "test_floods.csv", index=False)
    print(f"\nFLOODS, test 2000-2020, 1 day ahead, {flood:.1f} m3/s or more")
    print(floods.to_string(index=False, float_format="%.1f"))

    starts = check_flood_starts(flood)
    starts.to_csv(CHECKS_DIR / "val_flood_starts.csv")
    print(f"\nFLOOD STARTS, 1991-1999: {len(starts)}, with a warning: {(starts['Alert'] == 'WARNING').sum()}, "
          f"with a warning and a range that held: {starts['Warning and range held'].sum()}")
    print(starts.to_string(float_format="%.1f"))
