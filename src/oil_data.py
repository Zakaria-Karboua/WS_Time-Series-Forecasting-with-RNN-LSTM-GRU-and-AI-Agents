"""Download the Brent price and build returns, targets, windows and splits.

    python src/oil_data.py        prints the counts and four checks

The checks never print the size of a move in the test period.
"""
import hashlib
import math

import numpy as np
import pandas as pd

from oil_config import HORIZONS, LONGEST_WINDOW, PRICE_FILE, PRICE_URL, SPLITS

# Settings of the checks
EXAMPLE_DAY = "2012-03-01"  # a training day, for the target computed by hand


def download_prices():
    """Save the EIA prices up to the last test day. Later days are not kept."""
    table = pd.read_excel(PRICE_URL, sheet_name="Data 1", skiprows=2, engine="calamine")
    table.columns = ["date", "price"]
    last_day = SPLITS["test"][1]
    PRICE_FILE.parent.mkdir(exist_ok=True)
    table[table["date"] <= last_day].to_csv(PRICE_FILE, index=False, lineterminator="\n")


def load_prices():
    """All known prices, up to the last test day.

    Prices before 2008 are kept only because the first training return needs
    the last price of 2007. make_windows never uses an older return.
    """
    if not PRICE_FILE.exists():
        download_prices()
    prices = pd.read_csv(PRICE_FILE, index_col="date", parse_dates=True)["price"]
    return prices.dropna()  # an empty day is removed, never filled


def make_returns(prices):
    """Return in %, from one known price to the next. Dated on the second day."""
    return (100 * np.log(prices / prices.shift(1))).dropna()


def make_targets(returns, horizon):
    """For each day t: average squared return of days t+1 to t+horizon."""
    squared = returns**2
    return sum(squared.shift(-k) for k in range(1, horizon + 1)) / horizon


def make_windows(returns, split, length=LONGEST_WINDOW, horizon=1):
    """Build inputs X (days t-length+1 to t), targets y and the forecast days t.

    Only the returns of the split are used, for inputs and for targets.
    The first forecast day is the same for every window length.
    """
    start, end = SPLITS[split]
    own = returns.loc[start:end]
    inputs = np.column_stack([own, own.abs()])  # the return and its size
    targets = make_targets(own, horizon).to_numpy()

    days = range(LONGEST_WINDOW - 1, len(own) - horizon)
    X = np.array([inputs[t - length + 1 : t + 1] for t in days])
    y = np.array([targets[t] for t in days])
    return X, y, own.index[days]


# Checks

def count_days(prices, returns):
    """Prices, empty weekdays, returns and windows in each split."""
    rows = {}
    for split, (start, end) in SPLITS.items():
        known = prices.loc[start:end]
        weekdays = pd.bdate_range(start, end)
        rows[split] = {
            "prices": len(known),
            "empty weekdays": len(weekdays.difference(known.index)),
            "returns": len(returns.loc[start:end]),
        }
        for horizon in HORIZONS:
            _, _, days = make_windows(returns, split, horizon=horizon)
            rows[split][f"windows h={horizon}"] = len(days)
            rows[split][f"first forecast h={horizon}"] = days[0].date()
    return pd.DataFrame(rows)


def uses_only_own_returns(returns, split, horizon):
    """Erase every return outside the split: the windows must not change."""
    start, end = SPLITS[split]
    erased = returns.copy()
    erased[(returns.index < start) | (returns.index > end)] = np.nan
    X, y, _ = make_windows(returns, split, horizon=horizon)
    X_erased, y_erased, _ = make_windows(erased, split, horizon=horizon)
    return np.array_equal(X, X_erased) and np.array_equal(y, y_erased)


def count_shared_returns(returns):
    """Number of returns whose date is in two splits."""
    dates = [returns.loc[start:end].index for start, end in SPLITS.values()]
    return sum(len(a.intersection(b)) for a, b in zip(dates, dates[1:]))


def count_changed_windows(prices, split):
    """For every forecast day t, change all prices after t and rebuild.

    Return how many input windows changed (goal: 0) and how many targets
    changed (goal: all, which proves that the prices were really changed).
    """
    random = np.random.default_rng(0)
    X, y, days = make_windows(make_returns(prices), split)
    changed_inputs = changed_targets = 0
    for i, day in enumerate(days):
        future = prices.index > day
        other = prices.copy()
        other[future] *= random.uniform(0.5, 1.5, future.sum())
        X_new, y_new, _ = make_windows(make_returns(other), split)
        changed_inputs += not np.array_equal(X[i], X_new[i])
        changed_targets += y[i] != y_new[i]
    return changed_inputs, changed_targets, len(days)


def show_target_by_hand(prices, returns):
    """Compute one 5-day target from six raw prices, without make_targets."""
    first = prices.index.get_loc(EXAMPLE_DAY)
    six = prices.iloc[first : first + 6]
    total = 0
    print(f"  {six.index[0].date()}  price {six.iloc[0]:.2f}  (day t)")
    for k in range(1, 6):
        move = 100 * math.log(six.iloc[k] / six.iloc[k - 1])
        total += move**2
        print(f"  {six.index[k].date()}  price {six.iloc[k]:.2f}"
              f"  return {move:+.3f} %  squared {move**2:.3f}")
    _, y, days = make_windows(returns, "train", horizon=5)
    print(f"  by hand:      {total:.6f} / 5 = {total / 5:.6f}")
    print(f"  make_windows: {y[days.get_loc(EXAMPLE_DAY)]:.6f}")
    print(f"  volatility:   {math.sqrt(total / 5):.3f} % per day")


if __name__ == "__main__":
    prices = load_prices()
    returns = make_returns(prices)
    checksum = hashlib.sha256(PRICE_FILE.read_bytes()).hexdigest()
    print(f"{PRICE_FILE.name}, SHA-256 {checksum}")

    print("\n1. Days in each split")
    print(count_days(prices, returns).to_string())
    used = prices.loc[SPLITS["train"][0] :]
    print("Longest gap between two prices:", used.index.diff().max().days, "calendar days")
    print("Prices at or below zero:", (used <= 0).sum())

    print("\n2. No return is shared")
    print("Returns in two splits:", count_shared_returns(returns))
    for split in SPLITS:
        own_only = all(uses_only_own_returns(returns, split, h) for h in HORIZONS)
        print(f"{split}: same windows without the other splits: {own_only}")

    print("\n3. Changing all prices after day t (1 day ahead)")
    for split in SPLITS:
        inputs, targets, total = count_changed_windows(prices, split)
        print(f"{split}: {inputs} of {total} input windows changed, {targets} targets changed")

    print("\n4. One 5-day target by hand")
    show_target_by_hand(prices, returns)
