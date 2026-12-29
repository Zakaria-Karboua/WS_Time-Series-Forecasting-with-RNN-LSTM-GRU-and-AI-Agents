"""One card per series: all that the general code must know about it.

A card is a plain dictionary. This is the only file of the agent that names a series.
The data are cut when they are loaded: at the end of validation, or at the last day we give.
"""
from functools import partial

import numpy as np
import pandas as pd

import config
import evaluate
import oil_config
import oil_evaluate
from auto_models import AVERAGE, CLIMATOLOGY, CONSTANT, LINEAR
from auto_tools import LAST_GOOD_VALUE, REMOVE_DAY
from auto_train import NETWORK
from data import load_station
from oil_baselines import (fit_garch, fit_har_qlike, garch_forecast, har_forecast,
                           har_inputs, observed_variance)
from oil_data import load_prices, make_returns, make_windows

# Settings
WHOLE_HISTORY = slice(None)  # for the groups of the reasons
PRICE_FALL = 5  # %, for the "what if" of oil
MORE_RAIN = 20.0  # mm, for the "what if" of the rivers
OIL_COLUMNS = ["return", "absolute return", "squared return"]
RAIN = "precipitation_mean"
FAST_RISE = 5.0  # m³/s, as in Week 3


# --- Networks, simplest first ---

def networks(**settings):
    """The four networks, with the same settings. A list means: choose on validation."""
    return {cell: {"method": NETWORK, "cell": cell, **settings}
            for cell in ["MLP", "RNN", "GRU", "LSTM"]}


# --- Oil: data, target and the two models that only oil uses ---

def oil_table(returns):
    """Daily returns in %, their size and their squares."""
    return pd.DataFrame({"return": returns, "absolute return": returns.abs(),
                         "squared return": returns**2})


def load_oil(last_day=oil_config.SPLITS["val"][1]):
    """From 2008. Later prices are removed before anything is computed."""
    returns = make_returns(load_prices().loc[:last_day])
    return oil_table(returns.loc[oil_config.SPLITS["train"][0]:])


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


# --- Oil: what the tools need ---

def oil_possible(train):
    """A price 10 times higher or lower than the day before is a typing error."""
    limit = 100 * np.log(10)
    return pd.DataFrame({"low": -limit, "high": limit}, index=["return"])


def oil_quarters(days, horizon):
    return days.to_period("Q")


def oil_neutral(history, train):
    """A move of average size every day: up today, down yesterday, and so on."""
    days_ago = np.arange(len(history))[::-1]
    signs = np.where(days_ago % 2 == 0, 1.0, -1.0)
    return oil_table(pd.Series(signs * train["absolute return"].mean(), index=history.index))


def oil_price_fall(history):
    """Today's return is replaced."""
    returns = history["return"].copy()
    returns.iloc[-1] = 100 * np.log(1 - PRICE_FALL / 100)
    return oil_table(returns)


def oil_jump(data, observed):
    """Volatility at least 2 times that of the last 22 days, so 4 times the variance."""
    return observed >= 4 * data["squared return"].rolling(22).mean()[observed.index]


# --- River: data and target ---

def load_river(station, last_day=config.SPLITS["val"][1]):
    return load_station(station).loc[:last_day]


def river_observed(data, split, horizon):
    """For each forecast day t: flow of day t+horizon. The split is by target date."""
    start, end = config.SPLITS[split]
    flow = data[config.TARGET].loc[start:end]
    flow.index = flow.index - pd.Timedelta(days=horizon)  # from target day to day t
    return flow[flow.index >= data.index[0]]


def squared_error(observed, forecast):
    return (observed - forecast) ** 2


# --- River: what the tools need ---

def river_possible(train):
    """As in Week 3: one training range further than any training value is a broken sensor."""
    smallest, largest = train.min(), train.max()
    low = smallest - (largest - smallest)
    low = low.where(smallest < 0, low.clip(lower=0))  # never negative in training
    return pd.DataFrame({"low": low, "high": largest + (largest - smallest)})


def river_years(days, horizon):
    """Year of the target day: 10 whole years. By forecast day, 1989 would be a tiny 11th block."""
    return (days + pd.Timedelta(days=horizon)).to_period("Y")


def river_neutral(history, train):
    """The training mean of each input, every day."""
    values = np.tile(train.mean().to_numpy(), (len(history), 1))
    return pd.DataFrame(values, index=history.index, columns=history.columns)


def river_more_rain(history):
    wetter = history.copy()
    wetter.loc[wetter.index[-1], RAIN] += MORE_RAIN
    return wetter


def river_jump(data, observed):
    return observed - data[config.TARGET][observed.index] > FAST_RISE


def unchanged(value):
    return value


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
    "blocks": oil_quarters,
    "shown": np.sqrt,
    "shown unit": "% per day",
    "every calendar day": False,  # no price on weekends and holidays
    "recent days": 22,
    "possible": oil_possible,
    "repair": REMOVE_DAY,
    "alert": {"horizon": 5, "quantile": 0.90},
    "neutral": oil_neutral,
    "groups": {  # name: (days, columns). Together they cover the whole table
        "today": (slice(-1, None), OIL_COLUMNS),
        "rest of the week": (slice(-5, -1), OIL_COLUMNS),
        "older days": (slice(None, -5), OIL_COLUMNS),
    },
    "what if": {"words": f"the price had fallen {PRICE_FALL} % today", "change": oil_price_fall},
    "jump": {"words": "volatility at least 2 times that of the last 22 days", "days": oil_jump},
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
    "blocks": river_years,
    "shown": unchanged,
    "shown unit": "m³/s",
    "every calendar day": True,
    "recent days": config.FINAL_WINDOW,
    "possible": river_possible,
    "repair": LAST_GOOD_VALUE,
    "alert": {"horizon": 1, "quantile": 0.99},
    "neutral": river_neutral,
    "groups": {
        "rain": (WHOLE_HISTORY, [RAIN]),
        "temperature": (WHOLE_HISTORY, ["temperature_mean"]),
        "air humidity": (WHOLE_HISTORY, ["humidity_mean"]),
        "sunlight": (WHOLE_HISTORY, ["radiation_global_mean"]),
        "flow": (WHOLE_HISTORY, [config.TARGET]),
        "water level": (WHOLE_HISTORY, ["water_level_obs"]),
    },
    "what if": {"words": f"{MORE_RAIN:.0f} mm more rain had fallen today", "change": river_more_rain},
    "jump": {"words": f"flow rises over {FAST_RISE:.0f} m³/s from today to the target day",
             "days": river_jump},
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
