"""Scores for variance forecasts, and the interval of a gain.

    python src/oil_evaluate.py        checks on small examples
"""
import numpy as np
import pandas as pd

from evaluate import rmse  # same RMSE as the river, here on the variance (%²)

# Settings of the interval
DRAWS = 10_000
DRAW_SEED = 0


def qlike_per_day(observed, forecast):
    """QLIKE of each day. Both are variances. Lower is better."""
    return np.log(forecast) + observed / forecast


def qlike(observed, forecast):
    """Average QLIKE. Lower is better."""
    return np.mean(qlike_per_day(observed, forecast))


def evaluate(observed, forecast):
    return {"QLIKE": qlike(observed, forecast), "RMSE": rmse(observed, forecast)}


def qlike_by_year(observed, forecast):
    """Average QLIKE for each year of the forecast day."""
    daily = qlike_per_day(observed, forecast)
    return daily.groupby(daily.index.year).mean()


def gain_interval(observed, forecast, reference):
    """QLIKE gain over a reference model, with its 95 % interval.

    Positive: the forecast is better than the reference.
    We draw whole quarters with replacement, because neighbouring days are linked.
    """
    daily_gain = qlike_per_day(observed, reference) - qlike_per_day(observed, forecast)
    quarters = daily_gain.groupby(daily_gain.index.to_period("Q")).agg(["sum", "count"])
    random = np.random.default_rng(DRAW_SEED)
    drawn = random.integers(len(quarters), size=(DRAWS, len(quarters)))
    sums = quarters["sum"].to_numpy()[drawn].sum(axis=1)
    counts = quarters["count"].to_numpy()[drawn].sum(axis=1)
    low, high = np.percentile(sums / counts, [2.5, 97.5])
    return {"Gain": daily_gain.mean(), "Low": low, "High": high}


if __name__ == "__main__":
    print("QLIKE with an observed variance of 4")
    for forecast, expected in [(4, 2.386), (2, 2.693), (8, 2.579)]:
        print(f"  forecast {forecast}: {qlike(4, forecast):.3f}, expected {expected}")

    # Invented data: two years of days, true variance 4
    days = pd.bdate_range("2001-01-01", "2002-12-31")
    observed = pd.Series(4 * np.random.default_rng(1).chisquare(1, len(days)), index=days)
    right, double = observed * 0 + 4, observed * 0 + 8
    print("Invented data, true variance 4")
    print("  same model twice, expected 0:", gain_interval(observed, right, right))
    print("  forecast 4 against 8, expected about +0.193:", gain_interval(observed, right, double))
