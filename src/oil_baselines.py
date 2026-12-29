"""Simple volatility models that the networks must beat.

Everything is fitted on 2008-2015 and scored on validation (2016-2019).
Prices after 2019 are removed before anything is computed.

    python src/oil_baselines.py
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression

from oil_config import HORIZONS, LONGEST_WINDOW, RESULTS_DIR, SPLITS
from oil_data import load_prices, make_returns, make_windows
from oil_evaluate import evaluate, gain_interval, qlike, qlike_by_year

# Settings
HAR_DAYS = [1, 5, 22]  # last day, last week, last month
HAR_NAMES = ["HAR, squared error", "HAR, QLIKE"]
SIGN_MODEL = "GJR-GARCH"  # reference only: it is not in the card, so the agent cannot choose it
MODELS = ["Constant", "5-day average", "22-day average", *HAR_NAMES, "GARCH", SIGN_MODEL]


def load_returns():
    """Returns up to the last validation day. The test period is cut first."""
    prices = load_prices().loc[: SPLITS["val"][1]]
    return make_returns(prices)


# --- HAR ---

def har_inputs(X):
    """Average squared return of the last 1, 5 and 22 days of each window."""
    squared = X[:, :, 0] ** 2
    return np.column_stack([squared[:, -days:].mean(axis=1) for days in HAR_DAYS])


def fit_har_squared_error(inputs, y):
    """Ordinary linear regression. Return the constant, then the three weights."""
    model = LinearRegression().fit(inputs, y)
    return np.array([model.intercept_, *model.coef_])


def fit_har_qlike(inputs, y):
    """Same formula, but minimise QLIKE. All coefficients stay at 0 or above."""
    start = [0.1 * y.mean(), 0.3, 0.3, 0.3]
    bounds = [(1e-6, None), (0, None), (0, None), (0, None)]
    result = minimize(lambda c: qlike(y, har_forecast(inputs, c)), start,
                      bounds=bounds, method="L-BFGS-B", options={"ftol": 1e-12})
    return result.x


def har_forecast(inputs, coefficients):
    return coefficients[0] + inputs @ coefficients[1:]


# --- GARCH, and GJR-GARCH, which adds a weight gamma after a fall ---

def garch_model(returns, sign=False):
    """GARCH(1,1) with zero mean, because the target is the raw squared return."""
    return arch_model(returns, mean="Zero", vol="GARCH", p=1, o=int(sign), q=1, rescale=False)


def fit_garch(train_returns, sign=False):
    """Fit with arch. The variance of the first day is kept as a fitted value."""
    result = garch_model(train_returns, sign).fit(disp="off")
    assert result.convergence_flag == 0, "the fit did not converge"
    first = result.conditional_volatility.iloc[0] ** 2
    return {"omega": result.params["omega"], "alpha": result.params["alpha[1]"],
            "gamma": result.params["gamma[1]"] if sign else 0.0,
            "beta": result.params["beta[1]"], "first variance": first}


def garch_next_variance(returns, garch):
    """For each day t: variance forecast for day t+1, from returns up to day t."""
    variance = garch["first variance"]
    forecasts = []
    for squared, fall in zip((returns**2).tolist(), (returns < 0).tolist()):
        shock_weight = garch["alpha"] + garch["gamma"] * fall
        variance = garch["omega"] + shock_weight * squared + garch["beta"] * variance
        forecasts.append(variance)
    return pd.Series(forecasts, index=returns.index)


def garch_forecast(returns, garch, horizon):
    """Average of the variance forecasts for days t+1 to t+horizon."""
    step = garch_next_variance(returns, garch)
    steps = [step]
    for _ in range(horizon - 1):
        # The next squared return is unknown: its expected value is the variance.
        # Its sign is unknown too: a fall one time out of two
        step = garch["omega"] + (garch["alpha"] + garch["gamma"] / 2 + garch["beta"]) * step
        steps.append(step)
    return sum(steps) / horizon


# --- All models together ---

def fit_all(returns):
    """Learn every parameter from the training period only."""
    start, end = SPLITS["train"]
    train_returns = returns.loc[start:end]
    month_variance = (train_returns**2).rolling(LONGEST_WINDOW).mean()
    fitted = {"floor": month_variance.min(), "GARCH": fit_garch(train_returns),
              SIGN_MODEL: fit_garch(train_returns, sign=True)}
    for horizon in HORIZONS:
        X, y, _ = make_windows(returns, "train", horizon=horizon)
        inputs = har_inputs(X)
        fitted[horizon] = {
            "Constant": y.mean(),
            "HAR, squared error": fit_har_squared_error(inputs, y),
            "HAR, QLIKE": fit_har_qlike(inputs, y),
        }
    return fitted


def forecast_all(returns, split, horizon, fitted):
    """Forecasts of every model before the floor, one row per forecast day."""
    X, _, days = make_windows(returns, split, horizon=horizon)
    inputs = har_inputs(X)
    from_2008 = returns.loc[SPLITS["train"][0] :]  # GARCH remembers older returns
    table = pd.DataFrame(index=days)
    table["Constant"] = fitted[horizon]["Constant"]
    table["5-day average"] = inputs[:, HAR_DAYS.index(5)]
    table["22-day average"] = inputs[:, HAR_DAYS.index(22)]
    for name in HAR_NAMES:
        table[name] = har_forecast(inputs, fitted[horizon][name])
    for name in ["GARCH", SIGN_MODEL]:
        table[name] = garch_forecast(from_2008, fitted[name], horizon)
    return table


def observed_variance(returns, split, horizon):
    _, y, days = make_windows(returns, split, horizon=horizon)
    return pd.Series(y, index=days)


def choose_har(observed, forecasts):
    """The HAR version with the lowest validation QLIKE."""
    return min(HAR_NAMES, key=lambda name: qlike(observed, forecasts[name]))


def score_table(observed, forecasts):
    """Scores, gain over the chosen HAR and QLIKE of each year."""
    reference = forecasts[choose_har(observed, forecasts)]
    rows = {}
    for model in MODELS:
        rows[model] = {
            **evaluate(observed, forecasts[model]),
            **gain_interval(observed, forecasts[model], reference),
            **qlike_by_year(observed, forecasts[model]),
        }
    return pd.DataFrame(rows).T


# --- Checks ---

def compare_with_arch(returns, garch, sign):
    """Largest relative difference between our GARCH forecasts and those of arch."""
    from_2008 = returns.loc[SPLITS["train"][0] :]
    names = ["omega", "alpha", "gamma", "beta"] if sign else ["omega", "alpha", "beta"]
    fixed = garch_model(from_2008, sign).fix([garch[name] for name in names])
    steps = fixed.forecast(horizon=max(HORIZONS), start=0, reindex=False).variance
    differences = {}
    for horizon in HORIZONS:
        theirs = steps.iloc[:, :horizon].mean(axis=1)
        ours = garch_forecast(from_2008, garch, horizon)
        differences[horizon] = (ours / theirs - 1).abs().max()
    return differences, len(from_2008)


def count_changed_forecasts(returns, split, horizon, fitted):
    """For every day t, change all returns after t and forecast again.

    Goal: 0 changed forecasts. The targets must all change, which proves that
    the returns were really changed. Fitted parameters are not refitted here.
    """
    random = np.random.default_rng(0)
    before = forecast_all(returns, split, horizon, fitted)
    targets = observed_variance(returns, split, horizon)
    changed = changed_targets = 0
    for day in before.index:
        future = returns.index > day
        other = returns.copy()
        other[future] = random.normal(0, 10, future.sum())
        after = forecast_all(other, split, horizon, fitted)
        changed += (after.loc[day] != before.loc[day]).sum()
        changed_targets += observed_variance(other, split, horizon)[day] != targets[day]
    return changed, before.size, changed_targets, len(before)


def same_parameters_without_validation(returns, fitted):
    """Refit after replacing every return after 2015: nothing must move."""
    other = returns.copy()
    other.loc[SPLITS["val"][0] :] = 99.0
    return str(fit_all(other)) == str(fitted)


def show_parameters(fitted):
    print(f"Floor: {fitted['floor']:.4f} %^2, volatility {fitted['floor'] ** 0.5:.2f} % per day")
    for horizon in HORIZONS:
        print(f"h={horizon}  Constant: {fitted[horizon]['Constant']:.4f}")
        for name in HAR_NAMES:
            constant, day, week, month = fitted[horizon][name]
            print(f"h={horizon}  {name}: constant {constant:.4f}, day {day:.4f}, "
                  f"week {week:.4f}, month {month:.4f}")
    for model in ["GARCH", SIGN_MODEL]:
        garch = fitted[model]
        print(f"{model}: " + ", ".join(f"{name} {value:.5f}" for name, value in garch.items()))
        print(f"{model}: alpha + gamma / 2 + beta = "
              f"{garch['alpha'] + garch['gamma'] / 2 + garch['beta']:.5f}")


if __name__ == "__main__":
    returns = load_returns()
    print("Last return used:", returns.index[-1].date())
    fitted = fit_all(returns)

    print("\n1. Parameters, fitted on 2008-2015")
    show_parameters(fitted)
    print("Same parameters if all later returns change:",
          same_parameters_without_validation(returns, fitted))

    print("\n2. Our GARCH against arch")
    for model in ["GARCH", SIGN_MODEL]:
        differences, count = compare_with_arch(returns, fitted[model], sign=model == SIGN_MODEL)
        for horizon, difference in differences.items():
            print(f"{model}, h={horizon}: largest relative difference {difference:.1e} on {count} days")

    print("\n3. Changing all returns after day t")
    cases = [(returns, split, horizon, fitted) for split in ["train", "val"] for horizon in HORIZONS]
    with Pool(len(cases)) as pool:  # one process per case, to save time
        results = pool.starmap(count_changed_forecasts, cases)
    for (_, split, horizon, _), (changed, total, targets, days) in zip(cases, results):
        print(f"{split}, h={horizon}: {changed} of {total} forecasts changed, "
              f"{targets} of {days} targets changed")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for horizon in HORIZONS:
        observed = observed_variance(returns, "val", horizon)
        raw = forecast_all(returns, "val", horizon, fitted)
        forecasts = raw.clip(lower=fitted["floor"])

        print(f"\n4. Validation, {horizon} day(s) ahead")
        print(f"Same {len(observed)} days for every model:",
              raw.index.equals(observed.index) and not raw.isna().any().any(),
              f"({raw.index[0].date()} to {raw.index[-1].date()})")
        print("Forecasts raised to the floor:", (raw < fitted["floor"]).sum().to_dict())
        print("HAR kept:", choose_har(observed, forecasts))
        scores = score_table(observed, forecasts)
        print(scores.to_string(float_format="%.3f"))

        scores.to_csv(RESULTS_DIR / f"baseline_scores_val_h{horizon}.csv", index_label="Model")
        forecasts.insert(0, "Observed", observed)
        forecasts.to_csv(RESULTS_DIR / f"baseline_forecasts_val_h{horizon}.csv", index_label="Forecast day")
