"""Train the MLP, RNN, GRU and LSTM of any card, and choose their window and loss.

    python src/auto_train.py <series>        a name of CARDS, in auto_cards.py

Learns from the training period. Validation is used to stop early and to choose.
Every run is saved in results/auto/<series>/ and checkpoints/auto/<series>/.
"""
import copy
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from torch import nn

import config
from auto_models import fit, forecast_days, lowest_forecast, training_part
from models import MLP, Forecaster, count_parameters
# Same training rules as in Week 2
from train import (BATCH_SIZE, DEVICE, LEARNING_RATE, MAX_EPOCHS, MAX_GRADIENT,
                   PATIENCE, predict)

# Settings
WORKERS = 4  # models trained at the same time; this does not change the scores


# --- Loss and output ---

def qlike_loss(forecast, observed):
    """ln(f) + v / f. Too low costs more than too high. Needs positive forecasts."""
    return (torch.log(forecast) + observed / forecast).mean()


LOSSES = {"MSE": nn.functional.mse_loss, "QLIKE": qlike_loss}


class PositiveOutput(nn.Module):
    """Any network, then a softplus, ln(1 + e^x): the forecast is always positive."""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, windows):
        return nn.functional.softplus(self.network(windows))


def build_network(settings, seed=0):
    """A new network. The seed gives its starting weights and its batch order."""
    torch.manual_seed(seed)
    input_count = len(settings["inputs"])
    if settings["cell"] == "MLP":
        network = nn.Sequential(nn.Flatten(), MLP(input_count * settings["days"]))
    else:
        network = Forecaster(settings["cell"], input_count)
    return PositiveOutput(network) if settings["positive"] else network


# --- Data ---

def learn_scaling(data, card, horizon, settings):
    """Everything used for scaling, from the training period only."""
    train = training_part(data, card)
    if settings["positive"]:  # divide by the mean only, so the target stays positive
        shift, size = 0.0, card["observed"](data, "train", horizon).mean()
    else:
        daily = train[card["daily value"]]
        shift, size = daily.mean(), daily.std()
    inputs = train[settings["inputs"]]
    return {"mean": inputs.mean().to_dict(), "std": inputs.std().to_dict(),
            "target shift": float(shift), "target size": float(size)}


def make_windows(data, days, settings, scaling):
    """Scaled inputs of the last days, for each forecast day: (forecasts, days, inputs)."""
    names = settings["inputs"]
    mean, std = ([scaling[key][name] for name in names] for key in ("mean", "std"))
    values = ((data[names].to_numpy() - mean) / std).astype("float32")
    last = data.index.get_indexer(days)
    return np.stack([values[last - back] for back in reversed(range(settings["days"]))], axis=1)


def load_tensors(data, card, split, horizon, settings, scaling):
    """Windows and scaled targets of one split, on the GPU (or CPU)."""
    observed = card["observed"](data, split, horizon)
    observed = observed[data.index[settings["days"] - 1]:]  # first day with a full window
    target = (observed - scaling["target shift"]) / scaling["target size"]
    X = make_windows(data, observed.index, settings, scaling)
    return (torch.tensor(X, device=DEVICE),
            torch.tensor(target.to_numpy("float32"), device=DEVICE))


# --- Training loop, the same for every network and every loss ---

def train_one_epoch(network, optimizer, X, y, loss_function):
    """Show every training window once, in random order. Return the mean loss."""
    network.train()
    total = 0.0
    for batch in torch.randperm(len(X), device=DEVICE).split(BATCH_SIZE):
        loss = loss_function(network(X[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), MAX_GRADIENT)
        optimizer.step()
        total += loss.item() * len(batch)
    return total / len(X)


def train(network, train_data, val_data, loss_function):
    """Stop early, and keep the epoch with the lowest validation loss (same loss)."""
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    X_val, y_val = val_data
    best_loss, best_epoch = float("inf"), 0
    best_weights = copy.deepcopy(network.state_dict())
    curve = []
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(network, optimizer, *train_data, loss_function)
        val_loss = loss_function(predict(network, X_val), y_val).item()
        curve.append({"Epoch": epoch, "Training loss": train_loss, "Validation loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(network.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break
    network.load_state_dict(best_weights)
    return network, pd.DataFrame(curve), best_epoch


# --- The two functions of a network model ---

def fit_networks(data, card, horizon, settings):
    """Train one network per seed, with one window and one loss."""
    if isinstance(settings["days"], list) or isinstance(settings["loss"], list):
        raise ValueError("The card gives several windows or losses: use fix_networks first")
    scaling = learn_scaling(data, card, horizon, settings)
    train_data = load_tensors(data, card, "train", horizon, settings, scaling)
    val_data = load_tensors(data, card, "val", horizon, settings, scaling)
    networks, runs, curves = [], [], []
    for seed in settings["seeds"]:
        start = time.perf_counter()
        network, curve, best_epoch = train(build_network(settings, seed).to(DEVICE),
                                           train_data, val_data, LOSSES[settings["loss"]])
        runs.append({"Seed": seed, "Best epoch": best_epoch, "Epochs": len(curve),
                     "Seconds": time.perf_counter() - start,
                     "Parameters": count_parameters(network)})
        curves.append(curve.assign(Seed=seed))
        networks.append(network.cpu().eval())
    return {"scaling": scaling, "networks": networks, "runs": runs, "curves": pd.concat(curves)}


def forecast_seeds(fitted, data, days):
    """Forecasts of each seed (columns) for several days, in the unit of the series."""
    scaling = fitted["scaling"]
    windows = torch.tensor(make_windows(data, days, fitted, scaling))
    with torch.no_grad():
        columns = {seed: network(windows).numpy().astype("float64")
                   for seed, network in zip(fitted["seeds"], fitted["networks"])}
    return pd.DataFrame(columns, index=days) * scaling["target size"] + scaling["target shift"]


def forecast_networks(fitted, history):
    """A network model is the mean of its seeds."""
    window = history.iloc[-fitted["days"]:]
    return forecast_seeds(fitted, window, window.index[-1:]).to_numpy().mean()


NETWORK = (fit_networks, forecast_networks)  # the name used by the cards


def forecast_many(fitted, data, days):
    """Same as forecast_days, but a network reads all its windows at once, to save time."""
    if "networks" in fitted:
        return forecast_seeds(fitted, data, days).mean(axis=1)
    return forecast_days(fitted, data, days)


# --- Choice of the window and the loss ---

def network_names(card):
    return [name for name, settings in card["models"].items() if "cell" in settings]


def fix_networks(card, **chosen):
    """Copy of the card where all the networks use the chosen settings."""
    models = {name: {**settings, **chosen} if "cell" in settings else settings
              for name, settings in card["models"].items()}
    return {**card, "models": models}


def options(card, setting):
    """The values to try for one setting, simplest first."""
    value = card["models"][network_names(card)[0]][setting]
    return value if isinstance(value, list) else [value]


def score_runs(fitted, data, card, observed, floor):
    """One row per seed: scores with the floor, then without it."""
    forecasts = forecast_seeds(fitted, data, observed.index)
    rows = []
    for run in fitted["runs"]:
        raw = forecasts[run["Seed"]]
        final = raw.clip(lower=floor)
        without_floor = {f"{score}, no floor": value
                         for score, value in card["scores"](observed, raw).items()}
        rows.append({"Model": fitted["name"], "Horizon": fitted["horizon"],
                     "Window": fitted["days"], "Loss": fitted["loss"], **run,
                     "Mean loss": card["daily loss"](observed, final).mean(),
                     **card["scores"](observed, final), **without_floor,
                     "Lowest forecast": raw.min(), "Days raised": int((raw < floor).sum())})
    return rows


def compare(runs, setting):
    """Loss of each option, averaged over the networks, and its seed noise."""
    # One average per seed first, so the spread is the seed noise (as in Week 2).
    # A failed run counts as infinitely bad, it is not skipped.
    losses = runs.assign(**{"Mean loss": runs["Mean loss"].fillna(np.inf)})
    per_seed = losses.groupby([setting, "Seed"])["Mean loss"].mean().groupby(setting)
    return pd.DataFrame({"Mean loss": per_seed.mean(), "Seed noise": per_seed.std()})


def choose(runs, setting, values):
    """Lowest loss. A simpler value wins if its gap is within the noise of the best."""
    table = compare(runs, setting)
    best = table["Mean loss"].idxmin()
    for value in values:  # simplest first
        gap = table.loc[value, "Mean loss"] - table.loc[best, "Mean loss"]
        if value == best or gap <= table.loc[best, "Seed noise"]:
            return value


# --- Save and load ---

def folders(series):
    results = config.RESULTS_DIR / "auto" / series
    checkpoints = config.CHECKPOINT_DIR / "auto" / series
    return results, checkpoints


def network_file(series, name, horizon, days, loss):
    return folders(series)[1] / f"{name}_h{horizon}_window{days}_{loss}.pt"


def save_networks(series, fitted):
    """Weights of the seeds, with all that is needed to forecast later."""
    content = {key: value for key, value in fitted.items()
               if key not in ("method", "networks", "curves")}
    content["weights"] = [network.state_dict() for network in fitted["networks"]]
    torch.save(content, network_file(series, fitted["name"], fitted["horizon"],
                                     fitted["days"], fitted["loss"]))


def load_networks(series, name, horizon, days, loss):
    """The same dictionary as fit, without training again."""
    fitted = torch.load(network_file(series, name, horizon, days, loss), weights_only=True)
    networks = []
    for weights in fitted.pop("weights"):
        network = build_network(fitted)
        network.load_state_dict(weights)
        networks.append(network.eval())
    return {**fitted, "method": NETWORK, "networks": networks}


# --- One series, from the card to the saved files ---

def train_and_save(series, card, name, horizon, days, loss):
    """One model with one setting, 5 seeds. Return its scores and learning curves."""
    data = card["load"]()
    fitted = fit(name, data, fix_networks(card, days=days, loss=loss), horizon)
    save_networks(series, fitted)
    observed = card["observed"](data, "val", horizon)
    runs = score_runs(fitted, data, card, observed, lowest_forecast(data, card))
    curves = fitted["curves"].assign(Model=name, Horizon=horizon, Window=days, Loss=loss)
    return pd.DataFrame(runs), curves


def forecast_validation(series, card, name, horizon, days, loss):
    """Validation forecasts of one model, with the floor. Networks are loaded."""
    data = card["load"]()
    if name in network_names(card):
        fitted = load_networks(series, name, horizon, days, loss)
    else:
        fitted = fit(name, data, card, horizon)
    observed = card["observed"](data, "val", horizon)
    return forecast_days(fitted, data, observed.index).clip(lower=lowest_forecast(data, card))


def run_series(series, card, pool):
    """Choose the window with the first loss, then the loss. Save every run."""
    results, _ = folders(series)
    windows, losses = options(card, "days"), options(card, "loss")
    runs, curves = [], []

    def try_settings(settings):
        """Several models at the same time. Saved after each stage."""
        jobs = [(series, card, name, *setting) for setting in settings for name in network_names(card)]
        for scores, curve in pool.starmap(train_and_save, jobs, chunksize=1):
            runs.append(scores)
            curves.append(curve)
        pd.concat(runs).to_csv(results / "runs.csv", index=False)
        pd.concat(curves).to_csv(results / "curves.csv", index=False)
        return pd.concat(runs)

    table = try_settings([(horizon, days, losses[0]) for horizon in card["horizons"] for days in windows])
    kept = {horizon: choose(table[table["Horizon"] == horizon], "Window", windows)
            for horizon in card["horizons"]}
    if len(losses) > 1:
        table = try_settings([(horizon, days, loss) for horizon, days in kept.items() for loss in losses[1:]])
    chosen = {}
    for horizon, days in kept.items():
        same_window = table[(table["Horizon"] == horizon) & (table["Window"] == days)]
        chosen[horizon] = {"days": days, "loss": choose(same_window, "Loss", losses)}
    (results / "settings.json").write_text(json.dumps(chosen, indent=2) + "\n")
    return chosen


def save_forecasts(series, card, chosen, pool):
    """One file per horizon: what happened, and the forecast of every model."""
    data = card["load"]()
    jobs = [(series, card, name, horizon, setting["days"], setting["loss"])
            for horizon, setting in chosen.items() for name in card["models"]]
    forecasts = dict(zip([(job[3], job[2]) for job in jobs],
                         pool.starmap(forecast_validation, jobs, chunksize=1)))
    for horizon in chosen:
        columns = {"Observed": card["observed"](data, "val", horizon),
                   **{name: forecasts[(horizon, name)] for name in card["models"]}}
        file = folders(series)[0] / f"forecasts_val_h{horizon}.csv"
        pd.DataFrame(columns).to_csv(file, index_label="Forecast day")


def train_series(series, card):
    """Train every network of the card and save everything. Return the settings kept."""
    for folder in folders(series):
        folder.mkdir(parents=True, exist_ok=True)
    with Pool(WORKERS, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        chosen = run_series(series, card, pool)
        save_forecasts(series, card, chosen, pool)
    return chosen


def main(series):
    from auto_cards import CARDS  # here, because the cards import this file

    if series not in CARDS:
        raise SystemExit(f"Choose one of: {', '.join(CARDS)}")
    print(f"{CARDS[series]['name']}, on {DEVICE}")
    print("Settings kept for each horizon:", train_series(series, CARDS[series]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) == 2 else "")
