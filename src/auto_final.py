"""The final scores of one series: every model, and the choice of the agent.

    python src/auto_final.py <series> val       rehearsal on validation, as often as we want
    python src/auto_final.py <series> test      the single run on the test period

Nothing is trained and nothing is chosen here. The networks and the models kept
come from validation: run src/auto_agent.py first.
"""
import json
import sys
from datetime import datetime

import pandas as pd

from auto_agent import describe, forecast_period, prepare_models, read_settings, to_plain, why_train
from auto_cards import CARDS
from auto_tools import (KEPT, check_data, learn_limits, mean_interval, ranges_and_alerts,
                        score_alerts, score_ranges)
from auto_train import folders, forecast_seeds


# --- Permission. Nothing is loaded here ---

def final_folder(series):
    return folders(series)[0] / "final"


def why_refuse(series, card):
    """The reason to refuse the test period, or None."""
    if card["test period"] == "never":
        return "the card says that its test period is never used again"
    if any(final_folder(series).glob("test_*")):
        return f"the test period was already used once. See {final_folder(series)}"
    return None


def ask_permission(series, card):
    """Stop here if the test run is not allowed or not confirmed."""
    reason = why_refuse(series, card)
    if reason:
        raise SystemExit(f"Refused: {reason}.")
    print(f"{card['name']}: this is the SINGLE run on {' to '.join(card['splits']['test'])}.")
    if input("Type the name of the series to confirm: ").strip() != series:
        raise SystemExit("Refused: the name is different. Nothing was loaded.")


# --- What was fixed on validation ---

def read_choice(series, card):
    """The model that the agent kept at each horizon. It is read, never chosen again."""
    file = folders(series)[0] / "log.json"
    if not file.exists():
        raise SystemExit("Run src/auto_agent.py first: no choice is saved.")
    kept = json.loads(file.read_text(encoding="utf-8"))["models kept"]
    return {horizon: kept[str(horizon)] for horizon in card["horizons"]}


def with_references(card):
    """Same card, with the models that are scored but that the agent cannot choose."""
    return {**card, "models": {**card["models"], **card["references"]}}


# --- Scores of one horizon ---

def role(name, card, kept):
    if name in card["references"]:
        return "reference"
    return "kept by the agent" if name == kept else "candidate"


def score_models(table, card, horizon, kept):
    """One row per model, with its mean loss for each year."""
    observed, rows = table["Observed"], []
    year = card["blocks"](table.index, horizon).year
    for name in table.columns.drop("Observed"):
        loss = card["daily loss"](observed, table[name])
        rows.append({"Horizon": horizon, "Model": name, "Role": role(name, card, kept),
                     "Days": len(table), **card["scores"](observed, table[name]),
                     "Mean loss": loss.mean(), **loss.groupby(year).mean().add_prefix("Loss ")})
    return pd.DataFrame(rows)


def score_seeds(models, data, card, observed, horizon, floor):
    """Scores of each single network, to show the noise between seeds."""
    rows = []
    for name, fitted in models.items():
        if "networks" in fitted:
            for seed, values in forecast_seeds(fitted, data, observed.index).clip(lower=floor).items():
                rows.append({"Horizon": horizon, "Model": name, "Seed": seed,
                             **card["scores"](observed, values)})
    return pd.DataFrame(rows)


def score_gains(table, card, horizon):
    """How much each model wins over the ones named in the card, with a 95 % interval."""
    blocks, rows = card["blocks"](table.index, horizon), []
    losses = table.drop(columns="Observed").apply(lambda values: card["daily loss"](table["Observed"], values))
    for reference in card["gains over"]:
        for name in losses.columns.drop(reference):
            gain = losses[reference] - losses[name]  # positive: better than the reference
            low, high = mean_interval(gain, blocks)
            rows.append({"Horizon": horizon, "Model": name, "Over": reference,
                         "Gain": gain.mean(), "Low": low, "High": high})
    return pd.DataFrame(rows)


# --- The whole period ---

def score_period(series, card, split):
    """All the tables of one period. The rehearsal and the single run use the same code."""
    kept, settings = read_choice(series, card), read_settings(series)
    reason = why_train(series, card, card["load"]())  # validation data only
    if reason:
        raise SystemExit(f"Run src/auto_agent.py first: {reason}.")

    raw = card["load"](card["splits"][split][1])  # the only line that can load the test period
    data, problems = check_data(raw, card, learn_limits(raw, card))
    broken = [problem for problem in problems if problem["action"] != KEPT]
    known, everyone = learn_limits(data, card), with_references(card)

    parts = {name: [] for name in ["scores", "seeds", "gains", "ranges", "alerts"]}
    forecasts = {}
    for horizon, name in kept.items():
        models = prepare_models(series, everyone, data, horizon, settings)
        table = forecast_period(models, data, card, split, horizon, known["floor"])
        earlier = None if split == "val" else forecast_period({name: models[name]}, data, card, "val",
                                                              horizon, known["floor"])
        answers = ranges_and_alerts(table, name, card, data, known, horizon, earlier, broken)
        observed = table["Observed"]
        parts["scores"].append(score_models(table, card, horizon, name))
        parts["seeds"].append(score_seeds(models, data, card, observed, horizon, known["floor"]))
        parts["gains"].append(score_gains(table, card, horizon))
        parts["ranges"].append(score_ranges(observed, answers, card, data).reset_index()
                               .assign(Horizon=horizon, Model=name))
        if horizon == card["alert"]["horizon"]:
            parts["alerts"].append(score_alerts(observed, answers, known["alert limit"])
                                   .assign(Horizon=horizon, Model=name))
        forecasts[horizon] = table.join(answers.rename(columns={"low": "Range low", "high": "Range high",
                                                                "alert": "Alert"}))
    about = {"series": series, "period": card["splits"][split], "time": datetime.now().isoformat(timespec="seconds"),
             "models kept on validation": kept, "network settings": settings,
             "alert limit": known["alert limit"], "lowest allowed": known["floor"],
             "repaired values": describe(broken)}
    return {name: pd.concat(tables, ignore_index=True) for name, tables in parts.items()}, forecasts, about


def save(tables, forecasts, about, folder, split):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{split}_{name}.csv", index=False)
    for horizon, table in forecasts.items():
        table.to_csv(folder / f"{split}_forecasts_h{horizon}.csv", index_label="Forecast day")
    (folder / f"{split}_about.json").write_text(json.dumps(to_plain(about), indent=1, ensure_ascii=False) + "\n",
                                                encoding="utf-8")


def show(tables, about, card):
    print(f"{card['name']}, {' to '.join(about['period'])}. "
          f"Repaired values: {len(about['repaired values'])}")
    titles = {"scores": "Every model. The agent is the line 'kept by the agent'",
              "gains": "Gain in mean loss (positive: better), with its 95 % interval",
              "ranges": "Likely range of the agent (goal: 80 % inside)", "alerts": "Alerts of the agent"}
    for name, title in titles.items():
        print(f"\n{title}\n{tables[name].to_string(index=False, float_format='%.3f')}")


def main(arguments):
    if len(arguments) != 2 or arguments[0] not in CARDS or arguments[1] not in ("val", "test"):
        raise SystemExit(f"Give a series ({', '.join(CARDS)}), then val or test")
    series, split = arguments
    card = CARDS[series]
    if split == "test":
        ask_permission(series, card)
    tables, forecasts, about = score_period(series, card, split)
    save(tables, forecasts, about, final_folder(series), split)  # before a score is printed
    show(tables, about, card)


if __name__ == "__main__":
    main(sys.argv[1:])
