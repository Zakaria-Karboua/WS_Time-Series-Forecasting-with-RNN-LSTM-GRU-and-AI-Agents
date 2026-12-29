"""Load one CAMELS-DE station, check gaps, and build training windows."""
import numpy as np
import pandas as pd

from config import INPUTS, ROOT, SPLITS, TARGET

# Settings
DATA_DIR = ROOT / "CAMELS_DE"
STATION = "DE214030"  # Neukenroth


def load_station(station=STATION):
    """Return a daily table from the first training day to the last test day."""
    path = DATA_DIR / "timeseries" / f"CAMELS_DE_hydromet_timeseries_{station}.csv"
    table = pd.read_csv(path, index_col="date", parse_dates=True)
    first_day = SPLITS["train"][0]
    last_day = SPLITS["test"][1]
    all_days = pd.date_range(first_day, last_day, freq="D")
    # A day that is absent from the file becomes a row of missing values
    return table.reindex(all_days)[INPUTS]


def count_missing(table):
    """Exact number of missing days for each column in each split."""
    counts = {}
    for name, (start, end) in SPLITS.items():
        counts[name] = table.loc[start:end].isna().sum()
    return pd.DataFrame(counts)


def scale(table):
    """Standardise every column using the training period only."""
    start, end = SPLITS["train"]
    mean = table.loc[start:end].mean()
    std = table.loc[start:end].std()
    return (table - mean) / std, mean, std


def make_windows(table, split, length=30, horizon=1, inputs=INPUTS):
    """Build inputs X (days t-length+1 to t) and targets y (day t+horizon).

    A window belongs to a split according to its target date.
    Windows with any missing value are skipped.
    """
    start, end = SPLITS[split]
    values = table[inputs].to_numpy(dtype="float32")
    target = table[TARGET].to_numpy(dtype="float32")

    X, y, dates = [], [], []
    for t in range(length - 1, len(table) - horizon):
        target_date = table.index[t + horizon]
        if not pd.Timestamp(start) <= target_date <= pd.Timestamp(end):
            continue
        window = values[t - length + 1 : t + 1]
        answer = target[t + horizon]
        if np.isnan(window).any() or np.isnan(answer):
            continue
        X.append(window)
        y.append(answer)
        dates.append(target_date)
    return np.array(X), np.array(y), pd.DatetimeIndex(dates)


if __name__ == "__main__":
    data = load_station()
    print("Missing days per column:")
    print(count_missing(data))

    scaled, _, _ = scale(data)
    for split in SPLITS:
        X, y, _ = make_windows(scaled, split, length=30, horizon=1)
        print(split, X.shape, y.shape)
