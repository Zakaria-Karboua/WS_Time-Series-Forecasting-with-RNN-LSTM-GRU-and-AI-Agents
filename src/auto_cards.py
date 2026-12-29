"""One card per series: all that the general code must know about it.

A card is a plain dictionary. This is the only file of the agent that names a series.
The data are cut at the end of validation when they are loaded.
"""
from functools import partial

import pandas as pd

import config
import evaluate
import oil_config
import oil_evaluate
from auto_models import AVERAGE, CLIMATOLOGY, CONSTANT, LINEAR
from auto_train import NETWORK
from data import load_station
from oil_baselines import (fit_garch, fit_har_qlike, garch_forecast, har_forecast,
                           har_inputs, load_returns, observed_variance)
from oil_data import make_windows


# --- Networks, simplest first ---

def networks(**settings):
    """The four networks, with the same settings. A list means: choose on validation."""
    return {cell: {"method": NETWORK, "cell": cell, **settings}
            for cell in ["MLP", "RNN", "GRU", "LSTM"]}


# --- Oil: data, target and the two models that only oil uses ---

def load_oil():
    """Daily returns in % from 2008, their size and their squares."""
    returns = load_returns().loc[oil_config.SPLITS["train"][0]:]
    return pd.DataFrame({"return": returns, "absolute return": returns.abs(),
                         "squared return": returns**2})


def oil_observed(data, split, horizon):
    """For each forecast day t: average squared return of the next days."""
    return observed_variance(data["return"], split, horizon)


def fit_har(data, card, horizon, settings):
    X, y, _ = make_windows(data["return"], "train", horizon=horizon)
    return {"coefficients": fit_har_qlike(har_inputs(X), y)}


def forecast_har(fitted, history):
    window = history[["return"]].iloc[-oil_config.LONGEST_WINDOW:].to_numpy()
    return har_forecast(har_inputs(window[None]), fitted["coefficients"])[0]


def fit_garch_card(data, card, horizon, settings):
    start, end = card["splits"]["train"]
    return {"garch": fit_garch(data.loc[start:end, "return"])}


def forecast_garch(fitted, history):
    """Reads the whole history, because GARCH remembers older returns."""
    return garch_forecast(history["return"], fitted["garch"], fitted["horizon"]).iloc[-1]


# --- River: data and target ---

def load_river(station):
    return load_station(station).loc[: config.SPLITS["val"][1]]


def river_observed(data, split, horizon):
    """For each forecast day t: flow of day t+horizon. The split is by target date."""
    start, end = config.SPLITS[split]
    flow = data[config.TARGET].loc[start:end]
    flow.index = flow.index - pd.Timedelta(days=horizon)  # from target day to day t
    return flow[flow.index >= data.index[0]]


def squared_error(observed, forecast):
    return (observed - forecast) ** 2


# --- The cards. Models go from the simplest to the most complex ---

OIL = {
    "name": "Brent oil volatility",
    "unit": "%²",
    "load": load_oil,
    "observed": oil_observed,
    "horizons": oil_config.HORIZONS,
    "splits": oil_config.SPLITS,
    "daily value": "squared return",
    "floor days": 22,
    "scores": oil_evaluate.evaluate,
    "daily loss": oil_evaluate.qlike_per_day,
    "models": {
        "Constant": {"method": CONSTANT},
        "5-day average": {"method": AVERAGE, "days": 5},
        "22-day average": {"method": AVERAGE, "days": 22},
        "HAR": {"method": (fit_har, forecast_har)},
        "GARCH": {"method": (fit_garch_card, forecast_garch)},
        **networks(inputs=["return", "absolute return"], days=oil_config.WINDOWS,
                   loss=["MSE", "QLIKE"], positive=True, seeds=oil_config.SEEDS),
    },
}

DE214030 = {
    "name": "River flow at Neukenroth",
    "unit": "m³/s",
    "load": partial(load_river, "DE214030"),
    "observed": river_observed,
    "horizons": config.HORIZONS,
    "splits": config.SPLITS,
    "daily value": config.TARGET,
    "floor days": 7,
    "scores": evaluate.evaluate,
    "daily loss": squared_error,
    "models": {
        "Persistence": {"method": AVERAGE, "days": 1},
        "Climatology": {"method": CLIMATOLOGY},
        "Linear regression": {"method": LINEAR, "days": config.FINAL_WINDOW,
                              "inputs": config.LINEAR_INPUTS},
        # Fixed in Week 2, never tuned again
        **networks(inputs=config.NETWORK_INPUTS, days=config.FINAL_WINDOW, loss="MSE",
                   positive=False, seeds=config.SEEDS),
    },
}

CARDS = {"oil": OIL, "DE214030": DE214030}
