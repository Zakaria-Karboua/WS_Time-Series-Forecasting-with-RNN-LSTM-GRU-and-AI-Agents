"""Check the cards and the simple models. Validation only, nothing is saved.

    python src/auto_checks.py
"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config
import oil_config
from auto_cards import CARDS
from auto_models import fit, forecast_days, lowest_forecast

# Settings
OLD_NAMES = {"HAR": "HAR, QLIKE"}  # name of the same model in the files of day 2
FORBIDDEN_WORDS = ["oil", "river", "de2"]
OIL_LIMIT = 1e-5  # the optimizer gives differences up to 7e-7 on another computer
RIVER_LIMIT = 0.001  # largest NSE difference allowed, fixed in the plan


def saved_scores(series, horizon):
    """Scores of day 2 for oil, and of Week 2 for the river."""
    if series == "oil":
        return pd.read_csv(oil_config.RESULTS_DIR / f"baseline_scores_val_h{horizon}.csv", index_col="Model")
    table = pd.read_csv(config.FINAL_DIR / "val_scores.csv", index_col="Model")
    return table[table["Horizon"] == horizon]


def compare_scores(series, card, horizon, observed, forecasts, floor):
    """New score, saved score and difference. Only the oil scores use the floor."""
    saved = saved_scores(series, horizon)
    rows = {}
    for name in card["models"]:
        values = forecasts[name].clip(lower=floor) if series == "oil" else forecasts[name]
        for score, new in card["scores"](observed, values).items():
            old = saved.loc[OLD_NAMES.get(name, name), score]
            rows[(name, score)] = {"new": new, "saved": old, "difference": abs(new - old)}
    return pd.DataFrame(rows).T


def random_like(data):
    """A table with the same days and columns, but random values."""
    values = np.random.default_rng(0).normal(0, 100, data.shape)
    return pd.DataFrame(values, index=data.index, columns=data.columns)


def replace_after(data, noise, day):
    """Keep the data up to this day, then use the random values."""
    return pd.concat([data.loc[:day], noise[noise.index > day]])


def count_changed(data, card, horizon, models, forecasts, observed):
    """For every validation day t, replace all values after t and forecast again."""
    noise = random_like(data)
    changed = changed_targets = 0
    for day in observed.index:
        other = replace_after(data, noise, day)
        for name, fitted in models.items():
            changed += forecast_days(fitted, other, [day])[day] != forecasts.loc[day, name]
        changed_targets += card["observed"](other, "val", horizon)[day] != observed[day]
    return changed, changed_targets


def fitted_on_training_only(data, card, horizon, forecasts):
    """Replace every value after training and fit again: same forecasts expected."""
    other = replace_after(data, random_like(data), card["splits"]["train"][1])
    again = {name: forecast_days(fit(name, other, card, horizon), data, forecasts.index)
             for name in card["models"]}
    return forecasts.equals(pd.DataFrame(again))


def check(series, horizon):
    """All the checks of one card and one horizon, as text."""
    card = CARDS[series]
    data = card["load"]()
    observed = card["observed"](data, "val", horizon)
    models = {name: fit(name, data, card, horizon) for name in card["models"]}
    forecasts = pd.DataFrame({name: forecast_days(fitted, data, observed.index)
                              for name, fitted in models.items()})
    floor = lowest_forecast(data, card)
    scores = compare_scores(series, card, horizon, observed, forecasts, floor)
    changed, targets = count_changed(data, card, horizon, models, forecasts, observed)
    lines = [
        f"\n{series}, h={horizon}: {len(observed)} forecast days, "
        f"{observed.index[0].date()} to {observed.index[-1].date()}",
        f"Last day loaded: {data.index[-1].date()}, "
        f"end of validation: {card['splits']['val'][1]}",
        f"Lowest forecast allowed: {floor:.4f} {card['unit']}",
        scores.to_string(formatters={"new": "{:.6f}".format, "saved": "{:.6f}".format,
                                     "difference": "{:.1e}".format}),
        f"Values after day t replaced: {changed} of {forecasts.size} forecasts changed, "
        f"{targets} of {len(observed)} targets changed",
        "Same forecasts when values after training are replaced before fitting: "
        f"{fitted_on_training_only(data, card, horizon, forecasts)}",
    ]
    if series == "oil":
        lines.append(f"Same scores as day 2: {(scores['difference'] < OIL_LIMIT).all()}")
    else:
        nse = scores.xs("NSE", level=1)["difference"]
        lines.append(f"NSE within {RIVER_LIMIT} of Week 2: {(nse < RIVER_LIMIT).all()}")
    return "\n".join(lines)


if __name__ == "__main__":
    text = Path(__file__).with_name("auto_models.py").read_text(encoding="utf-8").lower()
    print("Forbidden words in auto_models.py:", {word: text.count(word) for word in FORBIDDEN_WORDS})
    cases = [(series, h) for series, card in CARDS.items() for h in card["horizons"]]
    with Pool(len(cases)) as pool:  # one process per case, to save time
        for report in pool.starmap(check, cases):
            print(report)
