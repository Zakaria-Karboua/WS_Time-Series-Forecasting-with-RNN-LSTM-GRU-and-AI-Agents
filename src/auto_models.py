"""Simple models for any daily series. Each model has the same two functions.

    fit(name, data, card, horizon)   learns from the training period only
    forecast(fitted, history)        returns one number; history stops at day t

The card (see auto_cards.py) describes the series. Nothing here names one.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from baselines import daily_means


def training_part(data, card):
    start, end = card["splits"]["train"]
    return data.loc[start:end]


# --- One pair of functions per model: learn, then predict ---

def fit_constant(data, card, horizon, settings):
    return {"mean": card["observed"](data, "train", horizon).mean()}


def forecast_constant(fitted, history):
    return fitted["mean"]


def fit_average(data, card, horizon, settings):
    """Nothing to learn: only remember which column to average."""
    return {"column": card["daily value"]}


def forecast_average(fitted, history):
    """Average of the last days. With 1 day, this is persistence."""
    return history[fitted["column"]].iloc[-fitted["days"]:].mean()


def fit_climatology(data, card, horizon, settings):
    return {"means": daily_means(training_part(data, card)[card["daily value"]])}


def forecast_climatology(fitted, history):
    """Usual value of the target date. Needs a series with every calendar day."""
    target_day = history.index[-1] + pd.Timedelta(days=fitted["horizon"])
    return fitted["means"][(target_day.month, target_day.day)]


def last_days(history, settings):
    """The inputs of the last days, in one row of numbers."""
    return history[settings["inputs"]].iloc[-settings["days"]:].to_numpy().ravel()


def fit_linear(data, card, horizon, settings):
    observed = card["observed"](data, "train", horizon)
    observed = observed[data.index[settings["days"] - 1]:]  # first day with a full window
    X = np.array([last_days(data.loc[:day], settings) for day in observed.index])
    model = LinearRegression().fit(X, observed)
    return {"constant": model.intercept_, "weights": model.coef_}


def forecast_linear(fitted, history):
    return fitted["constant"] + last_days(history, fitted) @ fitted["weights"]


# The names used by the cards
CONSTANT = (fit_constant, forecast_constant)
AVERAGE = (fit_average, forecast_average)
CLIMATOLOGY = (fit_climatology, forecast_climatology)
LINEAR = (fit_linear, forecast_linear)


# --- The same two functions for every model ---

def fit(name, data, card, horizon):
    """Return a dictionary with the settings of the model and what it learned."""
    settings = card["models"][name]
    learn, _ = settings["method"]
    return {"name": name, "horizon": horizon, **settings, **learn(data, card, horizon, settings)}


def forecast(fitted, history):
    """One forecast, made on the last day of the history. No floor applied."""
    _, predict = fitted["method"]
    return float(predict(fitted, history))


def forecast_days(fitted, data, days):
    """One forecast per day. Each one receives only the data up to its day."""
    return pd.Series([forecast(fitted, data.loc[:day]) for day in days], index=days)


def lowest_forecast(data, card):
    """Floor: the smallest average over some days, in the training period."""
    daily = training_part(data, card)[card["daily value"]]
    return daily.rolling(card["floor days"]).mean().min()
