"""Tables of the oil study, from the saved files. Validation only, no training.

    python src/oil_tables.py        after: python src/oil_baselines.py
                                    and:   python src/auto_train.py oil
"""
import json

import pandas as pd

from auto_train import compare, folders, network_names
from auto_cards import OIL
from oil_baselines import SIGN_MODEL
from oil_config import HORIZONS
from oil_config import RESULTS_DIR as BASELINES_DIR
from oil_evaluate import evaluate, gain_interval, qlike_by_year

# Settings
RESULTS_DIR, _ = folders("oil")
REFERENCE = "HAR"


def settings_table(runs):
    """One row per window and loss: QLIKE of each network, mean of its seeds."""
    rows = {}
    for (window, loss), group in runs.groupby(["Window", "Loss"], sort=False):
        noise = compare(group, "Window").loc[window]
        rows[(window, loss)] = {
            **group.groupby("Model", sort=False)["QLIKE"].mean(),
            "Mean QLIKE": noise["Mean loss"], "Seed noise": noise["Seed noise"],
            "Mean RMSE": group["RMSE"].mean(), "Best epoch": group["Best epoch"].median(),
            "Days raised": group["Days raised"].mean()}
    return pd.DataFrame(rows).T.rename_axis(["Window", "Loss"])


def models_table(forecasts, runs, kept):
    """Every model on the same days. A network is the mean of its 5 seeds."""
    observed, rows = forecasts["Observed"], {}
    runs = runs[(runs["Window"] == kept["days"]) & (runs["Loss"] == kept["loss"])]
    for name in [*OIL["models"], SIGN_MODEL]:
        rows[name] = {**evaluate(observed, forecasts[name]),
                      **gain_interval(observed, forecasts[name], forecasts[REFERENCE])}
        if name in network_names(OIL):
            seeds = runs[runs["Model"] == name]["QLIKE"]
            rows[name] |= {"One seed, mean": seeds.mean(), "One seed, std": seeds.std()}
        rows[name] |= dict(qlike_by_year(observed, forecasts[name]))
    return pd.DataFrame(rows).T.rename_axis("Model")


def read_forecasts(horizon):
    """The models of the card, and the reference model, which is not in the card."""
    files = [RESULTS_DIR / f"forecasts_val_h{horizon}.csv", BASELINES_DIR / f"baseline_forecasts_val_h{horizon}.csv"]
    ours, baselines = [pd.read_csv(file, index_col=0, parse_dates=True) for file in files]
    assert ours["Observed"].equals(baselines["Observed"]), "the files have different days or targets"
    return ours.assign(**{SIGN_MODEL: baselines[SIGN_MODEL]})


def sign_table(forecasts):
    """Gain of GARCH and of each network over the model that also sees the sign."""
    observed = forecasts["Observed"]
    rows = {name: gain_interval(observed, forecasts[name], forecasts[SIGN_MODEL])
            for name in ["GARCH", *network_names(OIL)]}
    return pd.DataFrame(rows).T.rename_axis("Model")


if __name__ == "__main__":
    all_runs = pd.read_csv(RESULTS_DIR / "runs.csv")
    settings = json.loads((RESULTS_DIR / "settings.json").read_text())
    print(f"{len(all_runs)} runs, validation only. QLIKE and RMSE: lower is better.")
    for horizon in HORIZONS:
        runs, kept = all_runs[all_runs["Horizon"] == horizon], settings[str(horizon)]
        forecasts = read_forecasts(horizon)
        tried, models = settings_table(runs), models_table(forecasts, runs, kept)
        tried.to_csv(RESULTS_DIR / f"settings_h{horizon}.csv")
        models.to_csv(RESULTS_DIR / f"scores_val_h{horizon}.csv")
        print(f"\n{horizon} day(s) ahead, every setting. Kept: window {kept['days']}, {kept['loss']}")
        print(tried.to_string(float_format="%.4f"))
        print(f"\n{horizon} day(s) ahead, all models, {len(forecasts)} days. Gain over {REFERENCE}, 95 % interval")
        print(models.to_string(float_format="%.3f", na_rep="-"))
        against = sign_table(forecasts)
        against.to_csv(RESULTS_DIR / f"against_gjr_h{horizon}.csv")
        print(f"\n{horizon} day(s) ahead, gain over {SIGN_MODEL} (reference only, not in the card)")
        print(against.to_string(float_format="%.3f"))
