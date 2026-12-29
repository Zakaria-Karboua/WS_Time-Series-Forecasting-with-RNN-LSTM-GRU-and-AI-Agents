"""Check the cards, the simple models and the saved networks. Validation only, nothing is saved.

    python src/auto_checks.py            all the checks
    python src/auto_checks.py models     scores, training only
    python src/auto_checks.py future     values after day t replaced, every validation day
    python src/auto_checks.py memorise   learn 32 windows by heart
    python src/auto_checks.py repeat     train seed 0 again

Train the networks first: python src/auto_train.py <series>
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config
import oil_config
from auto_cards import CARDS
from auto_models import fit, forecast_days, lowest_forecast
from auto_train import (DEVICE, LEARNING_RATE, LOSSES, build_network, fix_networks, folders,
                        learn_scaling, load_networks, load_tensors, network_names, score_runs,
                        train_one_epoch)
from train import predict

# Settings
OLD_NAMES = {"HAR": "HAR, QLIKE"}  # name of the same model in the files of day 2
FORBIDDEN_WORDS = ["oil", "river", "de2"]
OIL_LIMIT = 1e-5  # the optimizer gives differences up to 7e-7 on another computer
RIVER_LIMIT = 0.001  # largest NSE difference allowed, fixed in the plan
NETWORK_LIMIT = 0.01  # the same for the networks and the MLP
REPEAT_LIMIT = 1e-6  # for a second training with the same seed
WINDOWS_TO_LEARN = 32
LEARNING_EPOCHS = 1500  # 700 is not enough for the LSTM
LEARNED = 0.05  # memorised: at most 5 % of the error of the best constant is left
WORKERS = 6
PARTS = 3  # the days of the leakage check are shared between 3 processes


def saved_scores(series, horizon):
    """Scores of day 2 for oil, and of Week 2 for the river."""
    if series == "oil":
        return pd.read_csv(oil_config.RESULTS_DIR / f"baseline_scores_val_h{horizon}.csv", index_col="Model")
    table = pd.read_csv(config.FINAL_DIR / "val_scores.csv", index_col="Model")
    return table[table["Horizon"] == horizon]


def simple_names(card):
    return [name for name in card["models"] if name not in network_names(card)]


def compare_scores(series, card, horizon, observed, forecasts, floor):
    """New score, saved score and difference. Only the oil scores use the floor."""
    saved = saved_scores(series, horizon)
    rows = {}
    for name in simple_names(card):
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
             for name in simple_names(card)}
    return forecasts[simple_names(card)].equals(pd.DataFrame(again))


# --- Networks ---

def read_runs(series, horizon):
    runs = pd.read_csv(folders(series)[0] / "runs.csv")
    return runs[runs["Horizon"] == horizon]


def load_kept_networks(series, card, horizon):
    """The networks with the window and the loss kept on validation."""
    kept = json.loads((folders(series)[0] / "settings.json").read_text())[str(horizon)]
    return {name: load_networks(series, name, horizon, **kept) for name in network_names(card)}


def compare_with_week_2(series, horizon):
    """Largest NSE difference, seed by seed, before the floor."""
    networks = pd.read_csv(config.FINAL_DIR / "val_scores.csv").dropna(subset="Seed")
    mlp = pd.read_csv(config.RESULTS_DIR / "extra" / "mlp_scores.csv")
    mlp = mlp[(mlp["Model"] == "MLP") & (mlp["Days"] == config.FINAL_WINDOW)]
    key = ["Model", "Horizon", "Seed"]
    old = pd.concat([networks, mlp]).set_index(key)["NSE"]
    new = read_runs(series, horizon).set_index(key)["NSE, no floor"]
    difference = (new - old.reindex(new.index)).abs()
    assert not difference.isna().any(), "a run has no equivalent in Week 2"
    return (f"Networks against Week 2, before the floor: {len(new)} runs, largest NSE difference "
            f"{difference.max():.1e}, within {NETWORK_LIMIT}: {(difference < NETWORK_LIMIT).all()}")


def scaling_from_training_only(data, card, horizon, networks):
    """Replace every value after training: the saved scaling must be found again."""
    other = replace_after(data, random_like(data), card["splits"]["train"][1])
    return all(learn_scaling(other, card, horizon, fitted) == fitted["scaling"]
               for fitted in networks.values())


def check_memorise(series, horizon, loss):
    """Small networks must learn 32 training windows by heart, with the real training step."""
    card = CARDS[series]
    data = card["load"]()
    lines = []
    for name, kept in load_kept_networks(series, card, horizon).items():
        X, y = load_tensors(data, card, "train", horizon, kept, kept["scaling"])
        if loss == "QLIKE":  # with an observed variance of 0, QLIKE has no lowest value
            X, y = X[y > 0], y[y > 0]
        chosen = torch.linspace(0, len(X) - 1, WINDOWS_TO_LEARN, device=DEVICE).long()
        X, y = X[chosen], y[chosen]
        network = build_network(kept).to(DEVICE)
        optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
        for _ in range(LEARNING_EPOCHS):
            train_one_epoch(network, optimizer, X, y, LOSSES[loss])
        lowest = LOSSES[loss](y, y)  # the loss of perfect forecasts
        constant = LOSSES[loss](y.mean().expand(len(y)), y)
        left = ((LOSSES[loss](predict(network, X), y) - lowest) / (constant - lowest)).item()
        lines.append(f"{name} {100 * left:.2f} % ({left < LEARNED})")
    return f"{series}, h={horizon}, {loss}: error left after memorising: " + ", ".join(lines)


def check_repeat(series, horizon, days, loss):
    """Train seed 0 again, with one setting, and compare with the saved scores."""
    card = fix_networks(CARDS[series], days=days, loss=loss, seeds=[0])
    data = card["load"]()
    observed, floor = card["observed"](data, "val", horizon), lowest_forecast(data, card)
    again = pd.DataFrame([row for name in network_names(card) for row in
                          score_runs(fit(name, data, card, horizon), data, card, observed, floor)])
    saved = read_runs(series, horizon)
    saved = saved[(saved["Window"] == days) & (saved["Loss"] == loss) & (saved["Seed"] == 0)]
    scores = list(card["scores"](observed, observed + 1)) + ["Best epoch"]
    again, saved = again.set_index("Model")[scores], saved.set_index("Model")[scores]
    difference = (again - saved).abs().max().max()
    return (f"{series}, h={horizon}, window {days}, {loss}: seed 0 trained again, {len(again)} networks, "
            f"largest difference {difference:.1e}, same: {difference < REPEAT_LIMIT}")


def all_models(series, card, data, horizon):
    """Simple models fitted now, and networks loaded from their files."""
    simple = {name: fit(name, data, card, horizon) for name in simple_names(card)}
    return {**simple, **load_kept_networks(series, card, horizon)}


def check_future(series, horizon, part):
    """The leakage check on one day out of PARTS. Together, the parts cover every day."""
    card = CARDS[series]
    data = card["load"]()
    observed = card["observed"](data, "val", horizon).iloc[part::PARTS]
    models = all_models(series, card, data, horizon)
    forecasts = pd.DataFrame({name: forecast_days(fitted, data, observed.index)
                              for name, fitted in models.items()})
    changed, targets = count_changed(data, card, horizon, models, forecasts, observed)
    return (f"{series}, h={horizon}, part {part + 1} of {PARTS}: values after day t replaced, "
            f"{changed} of {forecasts.size} forecasts changed ({len(models)} models), "
            f"{targets} of {len(observed)} targets changed")


def check_models(series, horizon):
    """Scores and training-only checks of one card and one horizon, as text."""
    card = CARDS[series]
    data = card["load"]()
    observed = card["observed"](data, "val", horizon)
    models = all_models(series, card, data, horizon)
    networks = {name: models[name] for name in network_names(card)}
    forecasts = pd.DataFrame({name: forecast_days(fitted, data, observed.index)
                              for name, fitted in models.items()})
    floor = lowest_forecast(data, card)
    scores = compare_scores(series, card, horizon, observed, forecasts, floor)
    saved = pd.read_csv(folders(series)[0] / f"forecasts_val_h{horizon}.csv", index_col=0, parse_dates=True)
    gap = (saved[list(models)] / forecasts.clip(lower=floor) - 1).abs().max().max()
    runs = read_runs(series, horizon)
    lines = [
        f"\n{series}, h={horizon}: {len(observed)} forecast days, "
        f"{observed.index[0].date()} to {observed.index[-1].date()}",
        f"Last day loaded: {data.index[-1].date()}, "
        f"end of validation: {card['splits']['val'][1]}",
        f"Lowest forecast allowed: {floor:.4f} {card['unit']}",
        scores.to_string(formatters={"new": "{:.6f}".format, "saved": "{:.6f}".format,
                                     "difference": "{:.1e}".format}),
        "Simple models: same forecasts when values after training are replaced before fitting: "
        f"{fitted_on_training_only(data, card, horizon, forecasts)}",
        "Networks: same scaling and target mean when values after training are replaced: "
        f"{scaling_from_training_only(data, card, horizon, networks)}",
        f"Saved forecasts found again from the loaded networks: largest relative gap {gap:.1e}",
    ]
    if series == "oil":
        lines.append(f"Same scores as day 2: {(scores['difference'] < OIL_LIMIT).all()}")
        lines.append(f"Lowest variance forecast of the {len(runs)} runs, before the floor: "
                     f"{runs['Lowest forecast'].min():.4f}, all positive: {(runs['Lowest forecast'] > 0).all()}")
    else:
        nse = scores.xs("NSE", level=1)["difference"]
        lines.append(f"NSE within {RIVER_LIMIT} of Week 2: {(nse < RIVER_LIMIT).all()}")
        lines.append(compare_with_week_2(series, horizon))
    return "\n".join(lines)


def model_jobs():
    return [(check_models, (series, h)) for series, card in CARDS.items() for h in card["horizons"]]


def future_jobs():
    return [(check_future, (series, h, part)) for series, card in CARDS.items()
            for h in card["horizons"] for part in range(PARTS)]


def cases_from_runs(check, columns):
    """One job for each different case in the saved runs."""
    jobs = []
    for series in CARDS:
        cases = pd.read_csv(folders(series)[0] / "runs.csv")[columns].drop_duplicates()
        jobs += [(check, (series, *case)) for case in cases.itertuples(index=False, name=None)]
    return jobs


def memorise_jobs():
    return cases_from_runs(check_memorise, ["Horizon", "Loss"])


def repeat_jobs():
    return cases_from_runs(check_repeat, ["Horizon", "Window", "Loss"])


JOBS = {"models": model_jobs, "future": future_jobs,
        "memorise": memorise_jobs, "repeat": repeat_jobs}

if __name__ == "__main__":
    for file in ["auto_models.py", "auto_train.py"]:
        text = Path(__file__).with_name(file).read_text(encoding="utf-8").lower()
        print(f"Forbidden words in {file}:", {word: text.count(word) for word in FORBIDDEN_WORDS})
    jobs = [job for part in sys.argv[1:] or JOBS for job in JOBS[part]()]
    with Pool(WORKERS, initializer=torch.set_num_threads, initargs=(1,)) as pool:  # to save time
        for result in [pool.apply_async(*job) for job in jobs]:
            print(result.get(), flush=True)
