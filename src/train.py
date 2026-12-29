"""Train the RNN, LSTM and GRU with the same settings.

Scores are computed on the validation period only, in m3/s.
    python src/train.py        all seeds, one after the other
    python src/train.py 3      seed 3 only
"""
import copy
import sys
import time

import pandas as pd
import torch
from torch import nn

from baselines import unscale
from config import HORIZONS, INPUTS, RESULTS_DIR, SEEDS, START_WINDOW
from data import load_station, make_windows, scale
from evaluate import evaluate
from models import CELLS, Forecaster, count_parameters

# Settings
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
MAX_EPOCHS = 200
PATIENCE = 15  # stop after this many epochs without a better validation loss
MAX_GRADIENT = 1.0  # longer gradients are shortened to this length
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_tensors(scaled, split, horizon, window=START_WINDOW, inputs=INPUTS):
    """Windows and targets on the GPU (or CPU), and the target dates."""
    X, y, dates = make_windows(scaled, split, window, horizon, inputs)
    return torch.tensor(X, device=DEVICE), torch.tensor(y, device=DEVICE), dates


def train_one_epoch(model, optimizer, X, y):
    """Show every training window once, in random order. Return the mean loss."""
    model.train()
    total = 0.0
    for batch in torch.randperm(len(X), device=DEVICE).split(BATCH_SIZE):
        loss = nn.functional.mse_loss(model(X[batch]), y[batch])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), MAX_GRADIENT)
        optimizer.step()
        total += loss.item() * len(batch)
    return total / len(X)


def predict(model, X):
    """Forecast in batches, so that long windows fit in the GPU memory."""
    model.eval()
    with torch.no_grad():
        return torch.cat([model(batch) for batch in X.split(BATCH_SIZE)])


def train(cell, train_data, val_data, seed):
    """Train one network. Return its best version and its learning curve."""
    torch.manual_seed(seed)
    input_count = train_data[0].shape[2]
    return fit(Forecaster(cell, input_count).to(DEVICE), train_data, val_data)


def fit(model, train_data, val_data):
    """Training loop with early stopping, the same for every model."""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    X_val, y_val = val_data

    best_loss, best_epoch, best_weights = float("inf"), 0, None
    curve = []
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, optimizer, *train_data)
        val_loss = nn.functional.mse_loss(predict(model, X_val), y_val).item()
        curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_weights)
    return model, pd.DataFrame(curve), best_epoch


def run_seed(seed, window=START_WINDOW, inputs=INPUTS):
    """Train the three networks at each horizon. Return scores and curves."""
    scaled, mean, std = scale(load_station())
    rows, curves = [], []
    for horizon in HORIZONS:
        X_train, y_train, _ = load_tensors(scaled, "train", horizon, window, inputs)
        X_val, y_val, _ = load_tensors(scaled, "val", horizon, window, inputs)
        observed = unscale(y_val.cpu().numpy(), mean, std)
        for cell in CELLS:
            start = time.perf_counter()
            model, curve, best_epoch = train(cell, (X_train, y_train), (X_val, y_val), seed)
            seconds = time.perf_counter() - start
            forecast = unscale(predict(model, X_val).cpu().numpy(), mean, std)
            rows.append(
                {
                    "Model": cell,
                    "Horizon": horizon,
                    "Seed": seed,
                    **evaluate(observed, forecast),
                    "Best epoch": best_epoch,
                    "Seconds": seconds,
                    "Parameters": count_parameters(model),
                }
            )
            curves.append(curve.assign(model=cell, horizon=horizon, seed=seed))
    return pd.DataFrame(rows), pd.concat(curves)


if __name__ == "__main__":
    seeds = [int(seed) for seed in sys.argv[1:]] or SEEDS
    RESULTS_DIR.mkdir(exist_ok=True)
    for seed in seeds:
        scores, curves = run_seed(seed)
        scores.to_csv(RESULTS_DIR / f"validation_scores_seed{seed}.csv", index=False)
        curves.to_csv(RESULTS_DIR / f"learning_curves_seed{seed}.csv", index=False)
        print(f"\nSeed {seed} on {DEVICE}, validation scores (m3/s)")
        print(scores.to_string(index=False, float_format="%.3f"))
