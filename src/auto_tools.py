"""The tools of the agent, for any card and any model.

    python src/auto_tools.py        all the checks, validation only, nothing is saved

The tools never look inside a model: they only call forecast(fitted, history).
The card (see auto_cards.py) says all that is special about the series.
"""
import itertools
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from auto_models import fit, forecast, lowest_forecast, training_part

# Settings of the tools
DRAWS = 10_000  # draws of whole blocks, for the choice rule
DRAW_SEED = 0
SIMILAR_FORECASTS = 100  # past forecasts used for the likely range
MIN_PAST_FORECASTS = 250  # below this, there is no range
RANGE_PARTS = [0.1, 0.9]  # 8 results out of 10 are between these two
KEPT = "kept, it can be real"

# Settings of the checks
REASON_DAYS = 100  # days per model, spread over validation
FAULT_DAYS = 20  # days on which each value is broken on purpose
SUM_LIMIT = 1e-6  # largest gap allowed in the sum of the reasons
WORKERS = 8


# --- What the tools learn from the training period ---

def learn_limits(data, card):
    """Lowest forecast, alert limit, and the values already seen or possible."""
    train, alert = training_part(data, card), card["alert"]
    possible = card["possible"](train)
    seen = train[possible.index]
    observed = card["observed"](data, "train", alert["horizon"])
    return {"train": train, "floor": lowest_forecast(data, card), "possible": possible,
            "smallest": seen.min(), "largest": seen.max(),
            "alert limit": observed.quantile(alert["quantile"])}


# --- Data check and repair ---

def remove_day(data, broken):
    return data[~broken.any(axis=1)]


def last_good_value(data, broken):
    good = data.copy()
    good[broken.columns] = data[broken.columns].mask(broken).ffill()
    return good


# The names used by the cards: the function, and the words for the report
REMOVE_DAY = (remove_day, "day removed")
LAST_GOOD_VALUE = (last_good_value, "last good value used")


def find_broken(data, known):
    """True where a value is missing or impossible."""
    possible = known["possible"]
    values = data[possible.index]
    return values.isna() | (values < possible["low"]) | (values > possible["high"])


def list_problems(flags, data, action):
    """One line per flagged value: day, input, value, problem, what was done."""
    problems = []
    for row, column in zip(*np.nonzero(flags.to_numpy())):
        name = flags.columns[column]
        value = data[name].iloc[row]
        problem = ("never seen in training" if action == KEPT
                   else "missing" if pd.isna(value) else "impossible")
        problems.append({"day": data.index[row], "input": name, "value": value,
                         "problem": problem, "action": action})
    return problems


def check_data(history, card, known):
    """Return the repaired history, and the list of the problems found."""
    double = history.index.duplicated()
    problems = [{"day": day, "input": "all", "value": np.nan, "problem": "day written twice",
                 "action": "first one kept"} for day in history.index[double]]
    data = history[~double]
    if card["every calendar day"]:
        data = data.asfreq("D")  # an absent day becomes a day of missing values
    broken = find_broken(data, known)
    repair, words = card["repair"]
    problems += list_problems(broken, data, words)
    data = repair(data, broken)
    recent = data[broken.columns].iloc[-card["recent days"]:]
    unseen = (recent < known["smallest"]) | (recent > known["largest"])
    return data, problems + list_problems(unseen, recent, KEPT)


def repaired_recently(problems, data, card):
    """True if one of the last days was repaired: then the agent gives no range."""
    first = data.index[-card["recent days"]]
    return any(problem["action"] != KEPT and problem["day"] >= first for problem in problems)


# --- Choice rule ---

def mean_interval(daily, blocks):
    """95 % interval of a daily average. Whole blocks are drawn: near days are linked."""
    parts = daily.groupby(blocks).agg(["sum", "count"])
    random = np.random.default_rng(DRAW_SEED)
    drawn = random.integers(len(parts), size=(DRAWS, len(parts)))
    sums = parts["sum"].to_numpy()[drawn].sum(axis=1)
    counts = parts["count"].to_numpy()[drawn].sum(axis=1)
    return np.percentile(sums / counts, [2.5, 97.5])


def choose_model(observed, forecasts, card, horizon):
    """The simplest model that is not clearly worse than the best. Also return the table."""
    losses = pd.DataFrame({name: card["daily loss"](observed, forecasts[name])
                           for name in card["models"]})  # simplest first
    best = losses.mean().idxmin()
    blocks = card["blocks"](observed.index, horizon)
    rows = {}
    for name in losses:
        gap = losses[name] - losses[best]
        low, high = mean_interval(gap, blocks)
        rows[name] = {"Mean loss": losses[name].mean(), "Gap": gap.mean(), "Low": low,
                      "High": high, "Contains 0": low <= 0 <= high}
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.index[table["Contains 0"]][0], best, table


# --- Likely range and alert, in the unit of the model ---

def likely_range(value, past, history, horizon, repaired=False):
    """Where 8 out of 10 results fell, after a forecast of this size. None: unknown.

    past: the columns forecast and observed, one row per day of forecast.
    """
    last_known = history.index[-1 - horizon]  # later forecasts still have no result
    finished = past.loc[:last_known]
    if repaired or len(finished) < MIN_PAST_FORECASTS:
        return None
    latest_first = finished.iloc[::-1]  # equal sizes: the most recent ones are taken
    distance = np.log(latest_first["forecast"] / value).abs()
    nearest = latest_first.loc[distance.nsmallest(SIMILAR_FORECASTS).index]
    low, high = value * (nearest["observed"] / nearest["forecast"]).quantile(RANGE_PARTS)
    return {"low": low, "high": high}


def alert_level(value, limits, horizon, card, known):
    """high, watch or none. None: the card has no alert at this horizon."""
    if horizon != card["alert"]["horizon"]:
        return None
    if value >= known["alert limit"]:
        return "high"
    if limits and limits["high"] >= known["alert limit"]:
        return "watch"
    return "none"


# --- How often the range and the alerts were right ---

def past_forecasts(table, name):
    return pd.DataFrame({"forecast": table[name], "observed": table["Observed"]})


def ranges_and_alerts(table, name, card, data, known, horizon, earlier=None, problems=()):
    """What the tools say on every day of the table, with only the data up to that day.

    earlier: the same table for the period before, if its forecasts can be used too.
    problems: the list given by check_data. There is no range just after a repair.
    """
    past, rows = past_forecasts(table, name), []
    if earlier is not None:
        past = pd.concat([past_forecasts(earlier, name), past])
    for day, value in table[name].items():
        history = data.loc[:day]
        repaired = repaired_recently([p for p in problems if p["day"] <= day], history, card)
        limits = likely_range(value, past, history, horizon, repaired)
        rows.append({**(limits or {"low": np.nan, "high": np.nan}),
                     "alert": alert_level(value, limits, horizon, card, known)})
    return pd.DataFrame(rows, index=table.index)


def score_ranges(observed, answers, card, data):
    """How often the result was inside the range: every day, jumps, other days."""
    has_range = answers["low"].notna()
    jump = card["jump"]["days"](data, observed)
    inside, above = observed.between(answers["low"], answers["high"]), observed > answers["high"]
    rows = {}
    for words, days in [("all days", has_range), (card["jump"]["words"], has_range & jump),
                        ("the other days", has_range & ~jump)]:
        rows[words] = {"Days": int(days.sum()), "Inside %": 100 * inside[days].mean(),
                       "Above %": 100 * above[days].mean()}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("Period")


def score_alerts(observed, answers, limit):
    """High days caught, first days of an episode caught, and false alarms."""
    high = observed >= limit
    first = high & ~high.shift(1, fill_value=False)
    has_range, rows = answers["low"].notna(), []
    every_day = pd.Series(True, index=observed.index)
    for period, days in [("all days", every_day), ("days with a range", has_range)]:
        for words, levels in [("high", ["high"]), ("high or watch", ["high", "watch"])]:
            alarm = answers["alert"].isin(levels) & days
            rows.append({"Period": period, "Alert": words, "High days": int((high & days).sum()),
                         "Caught": int((alarm & high).sum()), "First days": int((first & days).sum()),
                         "First caught": int((alarm & first).sum()),
                         "False alarms": int((alarm & ~high).sum())})
    return pd.DataFrame(rows)


# --- Reasons and what if, on the number shown to people ---

def shown_forecast(fitted, history, card, known):
    """The forecast after the floor, in the unit shown to people."""
    return float(card["shown"](max(forecast(fitted, history), known["floor"])))


def mix(history, neutral, groups, chosen):
    """Real values for the chosen groups, neutral values everywhere else."""
    real = np.zeros(history.shape, dtype=bool)
    for (days, columns), is_real in zip(groups.values(), chosen):
        if is_real:
            real[days, history.columns.get_indexer(columns)] = True
    return history.where(real, neutral)


def share_effects(answers, count):
    """Shapley values: what each group adds, averaged over all the orders."""
    orders = list(itertools.permutations(range(count)))
    effects = np.zeros(count)
    for order in orders:
        case = [False] * count
        for group in order:
            before = answers[tuple(case)]
            case[group] = True
            effects[group] += answers[tuple(case)] - before
    return effects / len(orders)


def find_reasons(fitted, history, card, known):
    """What each group adds, starting from the forecast for neutral days."""
    groups = card["groups"]
    neutral = card["neutral"](history, known["train"])
    answers = {chosen: shown_forecast(fitted, mix(history, neutral, groups, chosen), card, known)
               for chosen in itertools.product([False, True], repeat=len(groups))}
    effects = share_effects(answers, len(groups))
    return {"neutral forecast": answers[(False,) * len(groups)],
            "effects": dict(zip(groups, effects.tolist()))}


def what_if(fitted, history, card, known):
    """The shown forecast if today had been different, as written in the card."""
    return shown_forecast(fitted, card["what if"]["change"](history), card, known)


# --- Checks. The cards are imported inside the functions, because they import this file ---

def load_case(series, horizon):
    """Card, data, limits, saved validation forecasts and the name of the kept model."""
    from auto_cards import CARDS
    from auto_train import folders

    card = CARDS[series]
    data = card["load"]()
    file = folders(series)[0] / f"forecasts_val_h{horizon}.csv"
    table = pd.read_csv(file, index_col=0, parse_dates=True)
    kept, best, rule = choose_model(table["Observed"], table, card, horizon)
    return card, data, learn_limits(data, card), table, kept, best, rule


def check_loader(series, horizon):
    """The last day can be changed. Tried with an earlier day only: no test data."""
    from auto_cards import CARDS

    card = CARDS[series]
    data, earlier = card["load"](), card["splits"]["train"][1]
    same = card["load"](earlier).equals(data.loc[:earlier])
    return (f"{series}: last day loaded {data.index[-1].date()} by default, "
            f"end of validation {card['splits']['val'][1]}. With another last day "
            f"({earlier}), same data as a cut: {same}")


def check_choice(series, horizon):
    card, _, _, table, kept, best, rule = load_case(series, horizon)
    blocks = card["blocks"](table.index, horizon).nunique()
    return (f"{series}, h={horizon}: KEPT {kept}, lowest loss {best}, {blocks} blocks\n"
            + rule.to_string(float_format="%.4f"))


def load_model(series, card, data, horizon, name):
    """A network from its file, or a simple model fitted now."""
    from auto_checks import load_kept_networks
    from auto_train import network_names

    if name in network_names(card):
        return load_kept_networks(series, card, horizon)[name]
    return fit(name, data, card, horizon)


def check_reasons(series, horizon, name):
    """Do the reasons of one model add up to its saved forecast? Average sizes."""
    card, data, known, table, *_ = load_case(series, horizon)
    fitted = load_model(series, card, data, horizon, name)
    effects, neutral, changes, gaps = [], [], [], []
    for day in table.index[np.linspace(0, len(table) - 1, REASON_DAYS).astype(int)]:
        history, shown = data.loc[:day], card["shown"](table.loc[day, name])
        reasons = find_reasons(fitted, history, card, known)
        effects.append(reasons["effects"])
        neutral.append(reasons["neutral forecast"])
        changes.append(what_if(fitted, history, card, known) - shown)
        gaps.append(abs(shown - neutral[-1] - sum(reasons["effects"].values())))
    sizes = ", ".join(f"{group} {size:.3f}" for group, size in pd.DataFrame(effects).abs().mean().items())
    return (f"{series}, h={horizon}, {name}: largest gap {max(gaps):.0e}, adds up: {max(gaps) < SUM_LIMIT}. "
            f"Neutral {np.mean(neutral):.3f}. Average size: {sizes}. What if: {np.mean(changes):+.3f}")


def check_range_past(series, horizon):
    """Replace all values after day t: the results that change were not known on day t."""
    from auto_checks import random_like, replace_after

    card, data, _, table, kept, _, _ = load_case(series, horizon)
    past, noise = past_forecasts(table, kept), random_like(data)
    given = changed = unknown = 0
    for day, value in table[kept].items():
        before = likely_range(value, past, data.loc[:day], horizon)
        other = replace_after(data, noise, day)
        results = card["observed"](other, "val", horizon)
        unknown += (results != past["observed"]).loc[:day].sum()
        after = likely_range(value, past.assign(observed=results), other.loc[:day], horizon)
        given += before is not None
        changed += before != after
    return (f"{series}, h={horizon}, {kept}: {changed} of {given} ranges changed when all values "
            f"after day t are replaced ({unknown / len(table):.0f} past results per day changed)")


def check_range_holds(series, horizon):
    card, data, known, table, kept, _, _ = load_case(series, horizon)
    answers = ranges_and_alerts(table, kept, card, data, known, horizon)
    has_range = answers["low"].notna()
    width = card["shown"](answers["high"] / table[kept]), card["shown"](answers["low"] / table[kept])
    lines = [f"{series}, h={horizon}, {kept}: {has_range.sum()} days with a range, "
             f"{(~has_range).sum()} without. Middle range: {width[1].median():.2f} to "
             f"{width[0].median():.2f} times the shown forecast"]
    for words, row in score_ranges(table["Observed"], answers, card, data).iterrows():
        lines.append(f"  {words}: {row['Days']:.0f} days, inside {row['Inside %']:.1f} %, "
                     f"above {row['Above %']:.1f} %")
    return "\n".join(lines)


def check_alerts(series, horizon):
    card, data, known, table, kept, _, _ = load_case(series, horizon)
    if horizon != card["alert"]["horizon"]:
        return f"{series}, h={horizon}: no alert at this horizon"
    answers = ranges_and_alerts(table, kept, card, data, known, horizon)
    scores = score_alerts(table["Observed"], answers, known["alert limit"])
    return (f"{series}, h={horizon}, {kept}: limit {card['shown'](known['alert limit']):.2f} "
            f"{card['shown unit']}\n" + scores.to_string(index=False))


def broken_examples(known):
    """Every checked input: missing, too low, too high, today, 3 days ago or for 7 days."""
    for name, limits in known["possible"].iterrows():
        for value in [np.nan, limits["low"] - 1, limits["high"] + 1]:
            for days in [slice(-1, None), slice(-4, -3), slice(-7, None)]:
                yield name, value, days


def is_repaired(clean, history, name, broken_days):
    """Nothing else moved. A broken day is gone, or has the last value before the fault."""
    others = history.drop(index=broken_days)
    good_value = history[name][history.index < broken_days[0]].iloc[-1]
    left = clean.index.intersection(broken_days)
    return (clean.drop(index=left).equals(others) and len(left) in (0, len(broken_days))
            and (clean.loc[left, name] == good_value).all()
            and clean.loc[left].drop(columns=name).equals(history.loc[left].drop(columns=name)))


def check_faults(series, horizon):
    """Break one input on purpose, then look at the report, the repair and the forecast."""
    card, data, known, table, kept, _, _ = load_case(series, horizon)
    fitted = load_model(series, card, data, horizon, kept)
    count = dict.fromkeys(["tried", "found", "repaired", "forecast without a range"], 0)
    for day in table.index[np.linspace(0, len(table) - 1, FAULT_DAYS).astype(int)]:
        history = data.loc[:day]
        for name, value, days in broken_examples(known):
            broken = history.copy()
            broken.loc[broken.index[days], name] = value
            clean, problems = check_data(broken, card, known)
            reported = [(p["day"], p["input"]) for p in problems if p["action"] == card["repair"][1]]
            answer = shown_forecast(fitted, clean, card, known)
            no_range = likely_range(answer, past_forecasts(table, kept), clean, horizon,
                                    repaired_recently(problems, clean, card)) is None
            count["tried"] += 1
            count["found"] += reported == [(d, name) for d in history.index[days]]
            count["repaired"] += is_repaired(clean, history, name, history.index[days])
            count["forecast without a range"] += bool(np.isfinite(answer)) and no_range
    return (f"{series}, h={horizon}, {kept}: {count}\n  " + check_other_problems(data, card, known))


def check_other_problems(data, card, known):
    """A day written twice, an absent day, a value never seen, and the real data."""
    twice = pd.concat([data, data.iloc[[-3]]]).sort_index()
    clean, problems = check_data(twice, card, known)
    twice_ok = clean.equals(check_data(data, card, known)[0]) and "written twice" in problems[0]["problem"]
    name = known["possible"].index[0]
    unseen = data.copy()
    unseen.loc[unseen.index[-1], name] = 1.1 * known["largest"][name]
    clean, problems = check_data(unseen, card, known)
    today = [p["action"] for p in problems if p["day"] == data.index[-1]]
    unseen_ok = clean.equals(unseen) and today == [KEPT]
    if card["every calendar day"]:
        absent = data.drop(index=data.index[-3])
        clean, problems = check_data(absent, card, known)
        absent_ok = clean.index.equals(data.index) and {p["day"] for p in problems} == {data.index[-3]}
    else:
        absent_ok = "not a problem for this card"
    real = int(find_broken(data, known).to_numpy().sum())
    return (f"day written twice found: {twice_ok}, absent day found: {absent_ok}, "
            f"value never seen kept and reported: {unseen_ok}, broken values in the real data: {real}")


CHECKS = {"Last day loaded": check_loader, "Choice rule": check_choice, "Reasons": check_reasons,
          "Range, only known results": check_range_past, "Range, how often it holds": check_range_holds,
          "Alerts": check_alerts, "Broken data": check_faults}


def main():
    from auto_cards import CARDS
    from auto_checks import FORBIDDEN_WORDS

    text = Path(__file__).read_text(encoding="utf-8").lower()
    print("Forbidden words in this file:", {word: text.count(word) for word in FORBIDDEN_WORDS})
    cases = [(series, horizon) for series, card in CARDS.items() for horizon in card["horizons"]]
    each_model = [(*case, name) for case in cases for name in CARDS[case[0]]["models"]]
    with Pool(WORKERS, initializer=torch.set_num_threads, initargs=(1,)) as pool:  # to save time
        results = {title: [pool.apply_async(check, case)
                           for case in (each_model if check is check_reasons else cases)]
                   for title, check in CHECKS.items()}
        for title, answers in results.items():
            print(f"\n=== {title} ===")
            print("\n".join(dict.fromkeys(answer.get() for answer in answers)), flush=True)


if __name__ == "__main__":
    main()
