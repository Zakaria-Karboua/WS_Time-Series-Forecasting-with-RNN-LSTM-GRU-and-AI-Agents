"""Check the cards, the simple models and the saved networks. Validation only, nothing is saved.

    python src/auto_checks.py            all the checks
    python src/auto_checks.py models     scores, training only
    python src/auto_checks.py future     values after day t replaced, every validation day
    python src/auto_checks.py memorise   learn 32 windows by heart
    python src/auto_checks.py repeat     train seed 0 again
    python src/auto_checks.py agent      refusals, saved networks, three oil days
    python src/auto_checks.py final      the rehearsal against the saved scores

Run first, for each series: python src/auto_agent.py <series>
and, for the last part: python src/auto_final.py <series> val

Every card of CARDS is checked in the same way. A card can say where its older
scores are ("older scores"). If it has none, this comparison is skipped.
"""
import contextlib
import io
import json
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

import auto_agent
import auto_final
from auto_cards import CARDS, oil_table
from auto_models import fit, forecast_days, lowest_forecast
from auto_tools import MIN_PAST_FORECASTS
from auto_train import (DEVICE, LEARNING_RATE, LOSSES, build_network, fix_networks, folders,
                        learn_scaling, load_networks, load_tensors, network_names, score_runs,
                        train_one_epoch)
from train import predict

# Settings
FORBIDDEN_WORDS = ["oil", "river", "de2"]
REPEAT_LIMIT = 1e-6  # for a second training with the same seed
WINDOWS_TO_LEARN = 32
LEARNING_EPOCHS = 1500  # 700 is not enough for the LSTM
LEARNED = 0.05  # memorised: at most 5 % of the error of the best constant is left
WORKERS = 6
PARTS = 3  # the days of the leakage check are shared between 3 processes
SAME = 1e-5  # largest difference between a rehearsal score and a saved one
TYPING_ERROR = 100  # the broken price is 100 times too high


# --- Older scores ---

def older_scores(series, card):
    """What the card says about its older scores: {} if there are none, or if they are of another series."""
    older = card.get("older scores") or {}
    return older if older.get("series") == series else {}


def simple_names(card):
    return [name for name in card["models"] if name not in network_names(card)]


def within_limits(differences, limits):
    """One sentence per score that has a limit. The differences are indexed by score."""
    return ", ".join(f"{score} within {limit}: {(differences.loc[[score]] < limit).all()}"
                     for score, limit in limits.items())


def compare_simple(older, card, horizon, observed, forecasts, floor):
    """New score, saved score and difference of each simple model."""
    if "simple models" not in older:
        return "Simple models: no older scores in the card, comparison skipped"
    saved, rows = older["simple models"](horizon), {}
    for name in simple_names(card):
        values = forecasts[name].clip(lower=floor) if older["with floor"] else forecasts[name]
        for score, new in card["scores"](observed, values).items():
            old = saved.loc[name, score]
            rows[(name, score)] = {"new": new, "saved": old, "difference": abs(new - old)}
    table = pd.DataFrame(rows).T
    text = table.to_string(formatters={"new": "{:.6f}".format, "saved": "{:.6f}".format,
                                       "difference": "{:.1e}".format})
    checked = within_limits(table["difference"].droplevel(0), older["limits"])
    return f"{text}\nSimple models against {older['from']}: {checked}"


def compare_networks(older, runs, horizon):
    """Seed by seed, before the floor."""
    if "networks" not in older:
        return "Networks: no older scores in the card, comparison skipped"
    old = older["networks"](horizon)
    new = runs.set_index(["Model", "Seed"])[f"{old.name}, no floor"]
    difference = (new - old.reindex(new.index)).abs()
    assert not difference.isna().any(), "a run has no equivalent in the older scores"
    checked = within_limits(difference.set_axis([old.name] * len(new)), older["network limits"])
    return (f"Networks against {older['from']}, before the floor: {len(new)} runs, "
            f"largest difference {difference.max():.1e}, {checked}")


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
    saved = pd.read_csv(folders(series)[0] / f"forecasts_val_h{horizon}.csv", index_col=0, parse_dates=True)
    gap = (saved[list(models)] / forecasts.clip(lower=floor) - 1).abs().max().max()
    runs, older = read_runs(series, horizon), older_scores(series, card)
    return "\n".join([
        f"\n{series}, h={horizon}: {len(observed)} forecast days, "
        f"{observed.index[0].date()} to {observed.index[-1].date()}",
        f"Last day loaded: {data.index[-1].date()}, "
        f"end of validation: {card['splits']['val'][1]}",
        f"Lowest forecast allowed: {floor:.4f} {card['unit']}",
        compare_simple(older, card, horizon, observed, forecasts, floor),
        compare_networks(older, runs, horizon),
        f"Lowest forecast of the {len(runs)} runs, before the floor: {runs['Lowest forecast'].min():.4f} "
        f"{card['unit']}. Raised to the lowest allowed: {runs['Days raised'].mean():.0f} days per run",
        "Simple models: same forecasts when values after training are replaced before fitting: "
        f"{fitted_on_training_only(data, card, horizon, forecasts)}",
        "Networks: same scaling and target mean when values after training are replaced: "
        f"{scaling_from_training_only(data, card, horizon, networks)}",
        f"Saved forecasts found again from the loaded networks: largest relative gap {gap:.1e}",
    ])


# --- The agent ---

def no_loading(last_day=None):
    raise AssertionError("data loaded")


def answer_of(action, *arguments):
    """The message of a refusal, or what happened instead."""
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            action(list(arguments))
        except SystemExit as stop:
            return str(stop)
        except AssertionError as stop:
            return f"ACCEPTED ({stop})"
    return "ACCEPTED"


def check_refusals(series):
    """The loaders are replaced by an error, so a test period cannot be loaded here."""
    card = CARDS[series]
    first_train_day, last_val_day, first_test_day = [card["splits"][split][side] for split, side in
                                                     [("train", 0), ("val", 1), ("test", 0)]]
    lines = [f"{series}, refusals. Its card says: test period, {card['test period']}. "
             "Loading any data is an error here:"]
    with (mock.patch.dict(CARDS, {series: {**card, "load": no_loading}}),
          tempfile.TemporaryDirectory() as folder,  # empty: as if the test period was never used
          mock.patch("auto_final.final_folder", return_value=Path(folder)),
          mock.patch("builtins.input", return_value="yes") as typed):
        lines += [f"  agent, a test day: {answer_of(auto_agent.main, series, first_test_day)}",
                  f"  agent, not a date: {answer_of(auto_agent.main, series, '20 November')}",
                  f"  agent, unknown series: {answer_of(auto_agent.main, 'gold')}",
                  f"  final, wrong name typed: {answer_of(auto_final.main, series, 'test')}"]
        typed.return_value = series
        lines.append(f"  final, right name typed: {answer_of(auto_final.main, series, 'test')}")
        (Path(folder) / "test_scores.csv").touch()
        lines.append(f"  final, results exist: {answer_of(auto_final.main, series, 'test')}")
    lines.append("With the validation data:")
    with mock.patch("auto_agent.save"):  # a check never writes a report
        for words, day in [("last validation day", last_val_day), ("first training day", first_train_day)]:
            lines.append(f"  agent, {words}, {day}: {answer_of(auto_agent.main, series, day)}")
    return "\n".join(lines)


def check_reuse(series):
    """Which changes make the agent train again? Nothing is trained here."""
    card = CARDS[series]
    data = card["load"]()
    cases = {"same card": (card, data),
             "other windows": (fix_networks(card, days=[3, 4]), data),
             "other loss": (fix_networks(card, loss="other"), data),
             "one seed": (fix_networks(card, seeds=[0]), data),
             "other output": (fix_networks(card, positive=None), data),
             "other training data": (card, 1.01 * data)}
    return f"{series}, train again?\n" + "\n".join(
        f"  {words}: {auto_agent.why_train(series, *case) or 'no'}" for words, case in cases.items())


def oil_days():
    """Calm and nervous: lowest and highest 5-day forecast, among the days with a range."""
    table = pd.read_csv(folders("oil")[0] / "forecasts_val_h5.csv", index_col=0, parse_dates=True)
    kept = auto_final.read_choice("oil", CARDS["oil"])[5]
    forecasts = table[kept].iloc[MIN_PAST_FORECASTS + 5:]
    return {"calm": forecasts.idxmin(), "nervous": forecasts.idxmax(), "broken": forecasts.idxmax()}


def log_is_complete(result):
    """Every decision has its four parts, and the log can be written and read again."""
    log = json.loads(json.dumps(auto_agent.make_log(result), allow_nan=False))
    return all(step["what"] and step["why"] and step["time"] and "numbers" in step
               for step in log["decisions"]), len(log["decisions"])


def check_oil_day(kind):
    """Run the whole agent on one day. The broken day is the nervous one, with a wrong price."""
    day, raw = oil_days()[kind], CARDS["oil"]["load"]()
    if kind == "broken":
        returns = raw["return"].copy()
        returns[day] = 100 * np.log(TYPING_ERROR)
        raw = oil_table(returns)
    result = auto_agent.run("oil", day, raw)
    complete, count = log_is_complete(result)
    report = auto_agent.write_report(result)
    return (f"\n=== {kind} day, {day.date()} ===\n{report[:report.index('## 3.')]}"
            f"Log: {count} decisions, all with what, why, numbers and time: {complete}")


# --- The final run ---

def largest_gap(new, saved):
    """Largest difference between two tables with the same lines."""
    gap = (new - saved.loc[new.index, new.columns]).abs()
    assert not gap.isna().any().any(), "a score is missing"
    return gap.max().max()


def check_rehearsal(series, horizon):
    """The scores of the rehearsal against those saved when the models were trained."""
    card, (results, _) = CARDS[series], folders(series)
    read = {name: pd.read_csv(results / "final" / f"val_{name}.csv") for name in ["scores", "seeds", "gains"]}
    new = {name: table[table["Horizon"] == horizon].set_index("Model") for name, table in read.items()}
    forecasts = pd.read_csv(results / f"forecasts_val_h{horizon}.csv", index_col=0, parse_dates=True)
    observed = forecasts.pop("Observed")
    names = list(card["scores"](observed, observed + 1))
    saved = pd.DataFrame({name: card["scores"](observed, forecasts[name]) for name in forecasts}).T
    gaps = {"models": largest_gap(new["scores"].loc[list(card["models"]), names], saved)}

    kept = auto_agent.read_settings(series)[horizon]
    runs = read_runs(series, horizon)
    runs = runs[(runs["Window"] == kept["days"]) & (runs["Loss"] == kept["loss"])]
    key = ["Model", "Seed"]
    gaps["single networks"] = largest_gap(new["seeds"].reset_index().set_index(key)[names],
                                          runs.set_index(key)[names])
    older, skipped = older_scores(series, card), ""
    if "all models" in older:  # this table also has the reference models and the gains
        old = older["all models"](horizon)
        gaps["table with the reference models"] = largest_gap(new["scores"][names], old)
        gains = new["gains"][new["gains"]["Over"] == older["gains over"]][["Gain", "Low", "High"]]
        gaps[f"gains over {older['gains over']}"] = largest_gap(gains, old)
    else:
        skipped = " Reference models and gains: no older table in the card, comparison skipped."
    role = new["scores"]["Role"]
    return (f"{series}, h={horizon}, rehearsal against the saved scores, largest difference: "
            + ", ".join(f"{words} {gap:.0e}" for words, gap in gaps.items())
            + f". Same: {max(gaps.values()) < SAME}. Kept by the agent: "
            + ", ".join(role.index[role == "kept by the agent"]) + "." + skipped)


def cut_validation(card):
    """Validation cut in two at a new year. The second half plays the test period."""
    start, end = pd.to_datetime(card["splits"]["val"])
    middle = pd.Timestamp(year=(start.year + end.year + 1) // 2, month=1, day=1)
    assert start < middle <= end, "validation must have at least two years"
    days = [start, middle - pd.Timedelta(days=1), middle, end]
    first, before, second, last = [str(day.date()) for day in days]
    return {"val": (first, before), "test": (second, last)}


def check_pretend_test(series):
    """Run the test mode on the end of validation: it must find the same forecasts."""
    end_of_validation = CARDS[series]["splits"]["val"][1]

    def safe_load(last_day=end_of_validation):
        assert last_day <= end_of_validation, "a test day was asked"
        return CARDS[series]["load"](last_day)

    card, pretend = {**CARDS[series], "load": safe_load}, cut_validation(CARDS[series])
    with mock.patch.dict(card["splits"], pretend):  # the loaders read the same dates
        _, forecasts, about = auto_final.score_period(series, card, "test")
    lines = [f"{series}, test mode tried on {' to '.join(about['period'])}:"]
    for horizon, table in forecasts.items():
        file = auto_final.final_folder(series) / f"val_forecasts_h{horizon}.csv"
        saved = pd.read_csv(file, index_col=0, parse_dates=True, keep_default_na=False,
                            na_values=[""]).loc[table.index]
        models = table.columns[:table.columns.get_loc("Range low")]
        gap = (table[models] / saved[models].replace(0, np.nan) - 1).abs().max().max()
        ranges = ["Range low", "Range high"]
        same = np.isclose(table[ranges], saved[ranges], rtol=SAME, equal_nan=True).all(axis=1).sum()
        lines.append(f"  h={horizon}: {len(table)} days, largest relative gap of the forecasts {gap:.0e}, "
                     f"same range on {same} days, {table['Range low'].isna().sum()} days without a range")
    return "\n".join(lines)


def agent_jobs():
    return ([(check, (series,)) for check in [check_refusals, check_reuse] for series in CARDS]
            + [(check_oil_day, (kind,)) for kind in ["calm", "nervous", "broken"]])


def final_jobs():
    return ([(check_rehearsal, (series, h)) for series, card in CARDS.items() for h in card["horizons"]]
            + [(check_pretend_test, (series,)) for series in CARDS])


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
        "memorise": memorise_jobs, "repeat": repeat_jobs, "agent": agent_jobs, "final": final_jobs}

if __name__ == "__main__":
    for file in ["auto_models.py", "auto_train.py", "auto_agent.py", "auto_final.py"]:
        text = Path(__file__).with_name(file).read_text(encoding="utf-8").lower()
        print(f"Forbidden words in {file}:", {word: text.count(word) for word in FORBIDDEN_WORDS})
    jobs = [job for part in sys.argv[1:] or JOBS for job in JOBS[part]()]
    with Pool(WORKERS, initializer=torch.set_num_threads, initargs=(1,)) as pool:  # to save time
        for result in [pool.apply_async(*job) for job in jobs]:
            print(result.get(), flush=True)
