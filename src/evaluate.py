"""Scores that compare forecasts with observed discharge.

Always give these functions values in m3/s, not scaled values.
"""
import numpy as np
import pandas as pd


def rmse(observed, predicted):
    """Typical size of an error, in m3/s. Best value: 0."""
    errors = predicted - observed
    return np.sqrt(np.mean(errors**2))


def nse(observed, predicted):
    """Nash-Sutcliffe efficiency. Best value: 1. Always predicting the mean gives 0."""
    model_error = np.sum((observed - predicted) ** 2)
    mean_error = np.sum((observed - observed.mean()) ** 2)
    return 1 - model_error / mean_error


def kge(observed, predicted):
    """Kling-Gupta efficiency (2009 version). Best value: 1."""
    correlation = np.corrcoef(observed, predicted)[0, 1]
    spread_ratio = predicted.std() / observed.std()
    mean_ratio = predicted.mean() / observed.mean()
    distance = np.sqrt(
        (correlation - 1) ** 2 + (spread_ratio - 1) ** 2 + (mean_ratio - 1) ** 2
    )
    return 1 - distance


def evaluate(observed, predicted):
    """Return the three scores together."""
    observed = np.asarray(observed, dtype="float64")
    predicted = np.asarray(predicted, dtype="float64")
    return {
        "NSE": nse(observed, predicted),
        "KGE": kge(observed, predicted),
        "RMSE": rmse(observed, predicted),
    }


def peak_scores(observed, predicted, dates):
    """Errors on the highest day of each year, in % of the observed peak.

    Bias keeps the sign (negative: floods forecast too low), so errors can cancel.
    Error ignores the sign: it is the typical size of a miss.
    """
    table = pd.DataFrame({"observed": observed, "predicted": predicted}, index=dates)
    peak_days = table.groupby(table.index.year)["observed"].idxmax()
    peaks = table.loc[peak_days]
    errors = 100 * (peaks["predicted"] - peaks["observed"]) / peaks["observed"]
    return {"Peak bias %": errors.mean(), "Peak error %": errors.abs().mean()}


if __name__ == "__main__":
    # Small example to check by hand: every forecast is 1 m3/s too high
    observed = [1, 2, 3, 4]
    predicted = [2, 3, 4, 5]
    for name, value in evaluate(observed, predicted).items():
        print(f"{name}: {value:.3f}")

    # Two years with peaks 10 and 20, forecast as 5 and 22: errors -50 % and +10 %
    dates = pd.to_datetime(["2001-01-01", "2001-01-02", "2002-01-01", "2002-01-02"])
    print(peak_scores([1, 10, 20, 2], [9, 5, 22, 30], dates), "expected: -20 and 30")
