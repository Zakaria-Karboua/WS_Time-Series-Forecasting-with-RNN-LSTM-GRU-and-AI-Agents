"""Scores that compare forecasts with observed discharge.

Always give these functions values in m3/s, not scaled values.
"""
import numpy as np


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


if __name__ == "__main__":
    # Small example to check by hand: every forecast is 1 m3/s too high
    observed = [1, 2, 3, 4]
    predicted = [2, 3, 4, 5]
    for name, value in evaluate(observed, predicted).items():
        print(f"{name}: {value:.3f}")
