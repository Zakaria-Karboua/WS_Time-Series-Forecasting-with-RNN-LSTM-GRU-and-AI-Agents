"""Three simple forecasts that the neural networks must beat.

Scores are computed on the validation period only, in m3/s.
"""
import pandas as pd
from sklearn.linear_model import LinearRegression

from config import HORIZONS, INPUTS, SPLITS, START_WINDOW, TARGET
from data import load_station, make_windows, scale
from evaluate import evaluate

# Settings
CHECK_DATE = "1995-01-26"  # target date used to check persistence by hand


def unscale(values, mean, std):
    """Turn scaled discharge back into m3/s."""
    return values * std[TARGET] + mean[TARGET]


def persistence(X):
    """Forecast = discharge on the last day of the window (still scaled)."""
    return X[:, -1, INPUTS.index(TARGET)]


def daily_means(train_discharge):
    """Mean discharge for each (month, day) of the training period."""
    days = train_discharge.index
    means = train_discharge.groupby([days.month, days.day]).mean()
    # 29 February has only 5 training values, so use its two neighbours
    means[(2, 29)] = (means[(2, 28)] + means[(3, 1)]) / 2
    return means


def climatology(means, dates):
    """Forecast = training mean of the same calendar day, in m3/s."""
    return [means[(date.month, date.day)] for date in dates]


def linear_regression(X_train, y_train, X_new):
    """Fit on the training windows, then forecast the new ones (still scaled)."""
    X_train = X_train.reshape(len(X_train), -1).astype("float64")
    X_new = X_new.reshape(len(X_new), -1).astype("float64")
    return LinearRegression().fit(X_train, y_train).predict(X_new)


def forecast_validation(table, horizon):
    """Return observed discharge and the three forecasts, one row per target date."""
    scaled, mean, std = scale(table)
    X_train, y_train, _ = make_windows(scaled, "train", START_WINDOW, horizon)
    X_val, y_val, dates = make_windows(scaled, "val", START_WINDOW, horizon)
    start, end = SPLITS["train"]
    means = daily_means(table.loc[start:end, TARGET])

    return pd.DataFrame(
        {
            "Observed": unscale(y_val, mean, std),
            "Persistence": unscale(persistence(X_val), mean, std),
            "Climatology": climatology(means, dates),
            "Linear regression": unscale(
                linear_regression(X_train, y_train, X_val), mean, std
            ),
        },
        index=dates,
    )


def score_table(forecasts):
    """One row of scores per model and horizon."""
    rows = []
    for model in ["Persistence", "Climatology", "Linear regression"]:
        for horizon, table in forecasts.items():
            scores = evaluate(table["Observed"], table[model])
            rows.append({"Model": model, "Horizon": horizon, **scores})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    data = load_station()
    forecasts = {h: forecast_validation(data, h) for h in HORIZONS}

    for h, table in forecasts.items():
        first, last = table.index[0].date(), table.index[-1].date()
        print(f"h={h}: {len(table)} validation days, {first} to {last}")
        print(f"  persistence for {CHECK_DATE}: {table.loc[CHECK_DATE, 'Persistence']:.3f} m3/s")

    print("\nValidation scores (m3/s)")
    print(score_table(forecasts).to_string(index=False, float_format="%.3f"))
