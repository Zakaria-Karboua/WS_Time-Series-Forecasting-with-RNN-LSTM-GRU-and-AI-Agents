"""The tools of the river agent. Each one answers a single question.

They only look at `history`: the data up to today. The agent cuts off the
future before calling them.
"""
import itertools

import numpy as np
import pandas as pd
import torch

from baselines import climatology, daily_means
from config import CHECKPOINT_DIR, FINAL_DIR, FINAL_WINDOW, NETWORK_INPUTS, SPLITS, TARGET
from models import Forecaster

# Settings
RAIN = "precipitation_mean"
TREND = 0.10  # a change of more than 10 % in one day is rising or falling
SIMILAR_FORECASTS = 100  # past forecasts used to find the likely range
MIN_PAST_FORECASTS = 365  # below this, the agent says the range is unknown
SIMILAR_WEEKS = 5
EXTRA_RAIN = 20.0  # mm, for the "what if" question


# --- What the agent knows before it starts ---

def load_networks(horizon):
    """The 15 trained networks of one horizon (3 types x 5 seeds)."""
    networks = {}
    for file in sorted(CHECKPOINT_DIR.glob(f"*_h{horizon}_seed*.pt")):
        saved = torch.load(file, map_location="cpu", weights_only=True)
        model = Forecaster(saved["cell"], len(saved["inputs"]))
        model.load_state_dict(saved["weights"])
        networks[file.stem] = model.eval()
    if not networks:
        raise SystemExit("No trained networks: run python src/final_test.py val")
    return networks


def load_past_forecasts(horizon):
    """What the networks forecast in 1990-1999, and what really happened."""
    file = FINAL_DIR / f"val_forecasts_h{horizon}.csv"
    table = pd.read_csv(file, index_col="date", parse_dates=True)
    runs = table[[name for name in table if "seed" in name]]
    return pd.DataFrame({"observed": table["Observed"],
                         "forecast": runs.mean(axis=1).clip(lower=0),
                         "spread": runs.std(axis=1)})


def learn_from_training(table):
    """Normal values of the river, from 1970-1989 only."""
    start, end = SPLITS["train"]
    train = table.loc[start:end]
    flow, rain = train[TARGET], train[RAIN].rolling(3).sum()
    return {
        "train": train,
        "mean": train[NETWORK_INPUTS].mean(),
        "std": train[NETWORK_INPUTS].std(),
        "low": flow.quantile(0.25),
        "high": flow.quantile(0.75),
        "flood": flow.quantile(0.99),  # our own limit, not an official alert level
        "some rain": rain.quantile(0.5),
        "wet": rain.quantile(0.75),
        "very wet": rain.quantile(0.95),
        "daily means": daily_means(flow),
    }


# --- Tools ---

def last_week(history, today):
    """The last days of the network inputs. An absent day becomes missing values."""
    return history[NETWORK_INPUTS].reindex(pd.date_range(end=today, periods=FINAL_WINDOW))


def find_bad_values(week, known):
    """True where a value is missing or impossible."""
    smallest, largest = known["train"][NETWORK_INPUTS].min(), known["train"][NETWORK_INPUTS].max()
    margin = largest - smallest  # further out than this is a broken sensor
    never_negative = smallest >= 0
    return (week.isna() | (week > largest + margin) | (week < smallest - margin)
            | ((week < 0) & never_negative))


def check_data(history, today, known):
    """Look for broken or never-seen values in the last days."""
    week = last_week(history, today)
    bad = find_bad_values(week, known)
    good, train = week.mask(bad), known["train"][NETWORK_INPUTS]
    unusual = (good > train.max()).any() | (good < train.min()).any()
    return {"broken": {name: int(days) for name, days in bad.sum().items() if days},
            "unusual": [name for name in NETWORK_INPUTS if unusual[name]]}


def repair_data(history, today, known):
    """Replace broken rain by its average, and other inputs by the last good value.

    Chosen on validation: these gave the smallest errors. If the flow is broken
    all week, it stays missing and the agent must not use the networks.
    """
    week = last_week(history, today)
    week = week.mask(find_bad_values(week, known))
    week[RAIN] = week[RAIN].fillna(known["mean"][RAIN])
    week = week.ffill().bfill()
    weather = [name for name in NETWORK_INPUTS if name != TARGET]
    return week.fillna(known["mean"][weather])


def describe_river(history, known):
    """Level, trend and recent rain, in words and numbers."""
    flow = history[TARGET].iloc[-1]
    change = flow / max(history[TARGET].iloc[-2], 0.05) - 1
    rain = history[RAIN].tail(3).sum()
    level = ("flood" if flow >= known["flood"] else "high" if flow >= known["high"]
             else "low" if flow < known["low"] else "normal")
    trend = "rising" if change > TREND else "falling" if change < -TREND else "steady"
    weather = ("very wet" if rain >= known["very wet"] else "wet" if rain >= known["wet"]
               else "some rain" if rain >= known["some rain"] else "mostly dry")
    return {"flow": flow, "level": level, "trend": trend, "change %": 100 * change,
            "rain 3 days": rain, "weather": weather}


def last_window(history, known):
    """The last days, scaled as in training."""
    return ((history[NETWORK_INPUTS].tail(FINAL_WINDOW) - known["mean"]) / known["std"]).to_numpy()


def ask_networks(windows, networks, known):
    """Forecast of every network for every window, in m3/s: (networks, windows)."""
    windows = torch.tensor(np.asarray(windows), dtype=torch.float32)
    with torch.no_grad():
        scaled = np.array([model(windows).numpy() for model in networks.values()])
    return scaled * known["std"][TARGET] + known["mean"][TARGET]


def forecast(history, networks, known):
    """Average of the 15 networks, and how much they disagree."""
    runs = ask_networks([last_window(history, known)], networks, known)[:, 0]
    return {"forecast": max(runs.mean(), 0.0), "spread": runs.std(ddof=1),
            "lowest": max(runs.min(), 0.0), "highest": max(runs.max(), 0.0)}


def simple_forecasts(history, today, horizon, known):
    """Persistence and the usual flow of that calendar day."""
    target_day = today + pd.Timedelta(days=horizon)
    return {"persistence": history[TARGET].iloc[-1],
            "usual for the date": climatology(known["daily means"], [target_day])[0]}


def likely_range(answer, past, today):
    """Where 8 out of 10 past observations fell, after a forecast of this size.

    Only forecasts whose result was already known today are used. When the
    networks disagree more than usual, the range is stretched by the same factor.
    """
    finished = past[past.index <= today]
    if len(finished) < MIN_PAST_FORECASTS:
        return None
    size = max(answer["forecast"], 0.05)
    past_size = finished["forecast"].clip(lower=0.05)
    nearest = np.log(past_size / size).abs().nsmallest(SIMILAR_FORECASTS).index
    ratio = finished["observed"][nearest] / past_size[nearest]
    past_spread = finished["spread"][nearest] / past_size[nearest]
    spread = answer["spread"] / size
    disagree = bool(spread > past_spread.quantile(0.9))
    stretch = spread / past_spread.median() if disagree else 1.0
    low, high = 1 + (ratio.quantile([0.1, 0.9]) - 1) * stretch
    return {"low": max(size * low, 0.0), "high": size * high, "networks disagree": disagree}


def share_effects(windows, networks, known):
    """Share each forecast between the inputs (Shapley values), in m3/s.

    Start from an average week (0 after scaling) and add the real inputs one by
    one. What an input changes depends on the order, so average all the orders.
    Returns the forecast for an average week, and one row of effects per window.
    """
    windows, count = np.asarray(windows), len(NETWORK_INPUTS)
    # 1 = real values, 0 = average week: 32 combinations of the 5 inputs
    cases = list(itertools.product([0, 1], repeat=count))
    mixed = np.concatenate([windows * np.array(case) for case in cases])
    answers = ask_networks(mixed, networks, known).mean(axis=0).reshape(len(cases), -1)
    answers = dict(zip(cases, answers))
    orders = list(itertools.permutations(range(count)))
    effects = np.zeros((len(windows), count))
    for order in orders:
        case = [0] * count
        for column in order:
            before = answers[tuple(case)]
            case[column] = 1
            effects[:, column] += (answers[tuple(case)] - before) / len(orders)
    return answers[(0,) * count][0], effects


def find_reasons(history, networks, known):
    """What each input adds to the forecast, compared with an average week."""
    average_week, effects = share_effects([last_window(history, known)], networks, known)
    effects = pd.Series(effects[0], index=NETWORK_INPUTS).sort_values(key=abs, ascending=False)
    return {"average week": average_week, "effects": effects.to_dict()}


def find_similar_weeks(history, horizon, known):
    """The most similar weeks of 1970-1989, and the flow that followed them."""
    train = known["train"]
    scaled = ((train[NETWORK_INPUTS] - known["mean"]) / known["std"]).to_numpy()
    weeks = np.lib.stride_tricks.sliding_window_view(scaled, FINAL_WINDOW, axis=0)
    weeks = weeks[: len(weeks) - horizon].transpose(0, 2, 1)
    distance = np.sqrt(((weeks - last_window(history, known)) ** 2).sum(axis=(1, 2)))
    found = []
    for start in np.argsort(distance):
        # Keep different events: at least one window between two weeks
        if all(abs(start - other) >= FINAL_WINDOW for other in found):
            found.append(start)
        if len(found) == SIMILAR_WEEKS:
            break
    last_days = np.array(found) + FINAL_WINDOW - 1
    flow = train[TARGET]
    return [{"day": str(flow.index[i].date()), "flow": flow.iloc[i],
             "flow after": flow.iloc[i + horizon]} for i in last_days]


def what_if_more_rain(history, networks, known):
    """Forecast if EXTRA_RAIN mm more had fallen today."""
    wetter = history.tail(FINAL_WINDOW).copy()
    wetter.loc[wetter.index[-1], RAIN] += EXTRA_RAIN
    return forecast(wetter, networks, known)["forecast"]
