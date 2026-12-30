"""The agent: one command, from the card of a series to a one-page report.

    python src/auto_agent.py <series>                 last validation day with a known result
    python src/auto_agent.py <series> 2018-11-20      another validation day

It checks the data, fits the models, chooses one, forecasts and explains, alone.
Every decision goes to log.json: what, why, the numbers used, the time.
Nothing here names a series. A day whose result is in the test period is refused.
"""
import json
import math
import sys
from datetime import datetime
from functools import partial

import numpy as np
import pandas as pd

from auto_cards import CARDS, MODEL_WORDS
from auto_models import fit, forecast
from auto_tools import (KEPT, MIN_PAST_FORECASTS, SIMILAR_FORECASTS, alert_level, check_data,
                        choose_model, find_reasons, learn_limits, likely_range, past_forecasts,
                        ranges_and_alerts, repaired_recently, score_alerts, score_ranges,
                        shown_forecast, what_if)
from auto_train import (compare, fix_networks, folders, forecast_many, learn_scaling,
                        load_networks, network_file, network_names, options, train_series)

# Settings
PROBLEMS_SHOWN = 5  # in the report. The log has them all
NOT_HIGH = "not high, but watch is unknown"  # alert of a day without a range


# --- The log ---

def decide(log, what, why, **numbers):
    """Write one decision: what, why, the numbers used and the time."""
    now = datetime.now()
    before = datetime.fromisoformat(log[-1]["time"]) if log else now
    log.append({"what": what, "why": why, "numbers": numbers,
                "time": now.isoformat(timespec="milliseconds"),
                "seconds since the last decision": round((now - before).total_seconds(), 3)})


# --- The day of the forecast ---

def read_day(text, card):
    """Refuse a day of the test period before any data are loaded."""
    try:
        day = pd.to_datetime(text, format="%Y-%m-%d")
    except ValueError:
        raise SystemExit(f"'{text}' is not a date like 2018-11-20")
    if day > pd.Timestamp(card["splits"]["val"][1]):
        raise SystemExit(f"Refused: {text} is in the test period, or after it. "
                         "It is only used by the single final run.")
    return day


def pick_day(day, data, card):
    """The day we ask for, if its result is known at every horizon and is not a test result."""
    days = [card["observed"](data, "val", horizon).index for horizon in card["horizons"]]
    first, last = max(index[0] for index in days), min(index[-1] for index in days)
    day = last if day is None else day
    if not first <= day <= last:
        raise SystemExit(f"Refused: choose a day from {first.date()} to {last.date()}. Before, the "
                         "models have already seen the answers. After, the answer is in the test period.")
    return day


# --- Data ---

def describe(problems):
    """The problems in words, one text per value."""
    return [f"{p['day'].date()}, {p['input']}: {p['problem']} (value {p['value']:.4g}), {p['action']}"
            for p in problems]


def check_all(log, raw, card):
    """Check every value from training to validation. Return clean data and what training teaches."""
    data, problems = check_data(raw, card, learn_limits(raw, card))
    broken = [p for p in problems if p["action"] != KEPT]
    known = learn_limits(data, card)
    decide(log, f"use the data, with {len(broken)} repairs",
           "every value was compared with the possible values learned from training",
           days=len(data), first_day=data.index[0], last_day=data.index[-1],
           lowest_possible=known["possible"]["low"], highest_possible=known["possible"]["high"],
           repairs=describe(broken))
    return data, known


# --- Networks: use the saved ones, or train ---

def read_settings(series):
    """Window and loss kept on validation, for each horizon."""
    text = (folders(series)[0] / "settings.json").read_text()
    return {int(horizon): kept for horizon, kept in json.loads(text).items()}


def same_scaling(one, other):
    """Same means and sizes, so the networks were trained on the same data."""
    if isinstance(one, dict):
        return one.keys() == other.keys() and all(same_scaling(one[key], other[key]) for key in one)
    return math.isclose(one, other, rel_tol=1e-9)


def why_train(series, card, data):
    """Why the saved networks cannot be used. None: they can."""
    results, _ = folders(series)
    if not (results / "settings.json").exists() or not (results / "runs.csv").exists():
        return "there are no saved networks"
    settings, runs = read_settings(series), pd.read_csv(results / "runs.csv")
    windows, losses = options(card, "days"), options(card, "loss")
    for horizon in card["horizons"]:
        kept, tried = settings.get(horizon), runs[runs["Horizon"] == horizon]
        if (kept is None or set(tried["Window"]) != set(windows)
                or set(tried.loc[tried["Window"] == kept["days"], "Loss"]) != set(losses)):
            return "the card gives other horizons, windows or losses"
        for name in network_names(card):
            if not network_file(series, name, horizon, **kept).exists():
                return f"the file of {name} is missing"
            saved = load_networks(series, name, horizon, **kept)
            asked = fix_networks(card, **kept)["models"][name]
            if any(saved.get(key) != value for key, value in asked.items() if key != "method"):
                return f"the card gives other settings for {name}"
            if not same_scaling(saved["scaling"], learn_scaling(data, card, horizon, asked)):
                return f"{name} was trained on other data"
    return None


def prepare_networks(log, series, card, data):
    """Train only if needed. Return the window and the loss of each horizon."""
    reason = why_train(series, card, data)
    if reason:
        train_series(series, card)
        decide(log, "train the networks", reason, networks=network_names(card))
    else:
        decide(log, "use the saved networks", "same settings as in the card, same training data",
               networks=network_names(card))
    settings, runs = read_settings(series), pd.read_csv(folders(series)[0] / "runs.csv")
    for horizon, kept in settings.items():
        explain_settings(log, card, horizon, kept, runs[runs["Horizon"] == horizon])
    return settings


def explain_settings(log, card, horizon, kept, runs):
    """Why this window and this loss."""
    what = f"horizon {horizon}: networks with {kept['days']} days and the {kept['loss']} loss"
    if len(options(card, "days")) == len(options(card, "loss")) == 1:
        decide(log, what, "fixed in the card, nothing to choose", **kept)
        return
    first_loss = runs[runs["Loss"] == options(card, "loss")[0]]
    decide(log, what, "lowest validation loss, averaged over the networks. A simpler setting "
           "wins if its gap is within the seed noise of the best",
           windows=compare(first_loss, "Window"),
           losses=compare(runs[runs["Window"] == kept["days"]], "Loss"))


# --- Models and choice ---

def prepare_models(series, card, data, horizon, settings):
    """Simple models are fitted now, on training only. Networks are read from their files."""
    return {name: load_networks(series, name, horizon, **settings[horizon])
            if name in network_names(card) else fit(name, data, card, horizon)
            for name in card["models"]}


def forecast_period(models, data, card, split, horizon, floor):
    """What happened and the forecast of every model, for each day of one period."""
    table = pd.DataFrame({"Observed": card["observed"](data, split, horizon)})
    for name, fitted in models.items():
        table[name] = forecast_many(fitted, data, table.index).clip(lower=floor)
    return table


def choose(log, table, card, horizon):
    """The simplest model that is not clearly worse than the best."""
    kept, best, rule = choose_model(table["Observed"], table, card, horizon)
    why = ("it has the lowest loss, and every simpler model is clearly worse" if kept == best else
           f"{best} has the lowest loss, but {kept} is simpler and not clearly worse: "
           "the 95 % interval of the gap contains 0")
    decide(log, f"horizon {horizon}: keep {kept}", why, days=len(table), best=best, models=rule)
    return {"kept": kept, "best": best, "rule": rule}


# --- One forecast, with its range, its alert and its reasons ---

def explain_range(limits, repaired):
    if limits:
        return (f"where 8 results out of 10 fell, after the {SIMILAR_FORECASTS} past forecasts "
                "closest in size")
    if repaired:
        return "recent data were repaired, and past errors were measured on good data"
    return f"fewer than {MIN_PAST_FORECASTS} past forecasts have a known result"


def forecast_day(log, models, table, choice, history, problems, card, known, horizon):
    """Everything about one horizon, in the unit shown to people."""
    kept, show = choice["kept"], card["shown"]
    fitted = models[kept]
    raw = forecast(fitted, history)
    value = max(raw, known["floor"])
    decide(log, f"horizon {horizon}: forecast {show(value):.3f} {card['shown unit']}",
           f"answer of {kept}, the model kept", before_the_lowest_allowed=raw,
           lowest_allowed=known["floor"], unit=card["unit"], last_day_used=history.index[-1])

    repaired = repaired_recently(problems, history, card)
    limits = likely_range(value, past_forecasts(table, kept), history, horizon, repaired)
    why_range = explain_range(limits, repaired)
    shown = {side: float(show(limit)) for side, limit in limits.items()} if limits else None
    decide(log, f"horizon {horizon}: " + ("give a range" if limits else "give no range"),
           why_range, range=shown, unit=card["shown unit"])

    alert = alert_level(value, limits, horizon, card, known)
    if alert == "none" and not limits:
        alert = NOT_HIGH
    if alert:
        decide(log, f"horizon {horizon}: alert {alert}",
               "high: the forecast reaches the limit. watch: only the top of the range does. "
               "Without a range, watch cannot be seen",
               forecast=float(show(value)), range=shown, limit=float(show(known["alert limit"])))

    reasons = find_reasons(fitted, history, card, known)
    changed = what_if(fitted, history, card, known)
    decide(log, f"horizon {horizon}: explain with {len(card['groups'])} groups of inputs",
           "each group is replaced by neutral days, and the model forecasts again",
           **reasons, what_if=card["what if"]["words"], what_if_forecast=changed)
    others = {name: shown_forecast(model, history, card, known) for name, model in models.items()}
    return {**choice, "forecast": float(show(value)), "others": others, "range": shown,
            "why range": why_range, "alert": alert, "reasons": reasons, "what if": changed,
            "observed": float(show(table.loc[history.index[-1], "Observed"]))}


def measure_trust(log, table, data, card, known, horizon, kept):
    """How the kept model, its range and its alert did on the whole validation period."""
    answers = ranges_and_alerts(table, kept, card, data, known, horizon)
    observed = table["Observed"]
    simplest = next(iter(card["models"]))
    trust = {"scores": {name: card["scores"](observed, table[name]) for name in (kept, simplest)},
             "ranges": score_ranges(observed, answers, card, data)}
    if horizon == card["alert"]["horizon"]:
        trust["alerts"] = score_alerts(observed, answers, known["alert limit"])
    decide(log, f"horizon {horizon}: say how often {kept} was right",
           "a reader must know the past errors before using a forecast", **trust)
    return trust


# --- The whole work ---

def already_loaded(data):
    return data


def run(series, day=None, raw=None):
    """All the steps, in order. raw: other data than those of the card, for the checks."""
    card, log = CARDS[series], []
    decide(log, "start", "command received", series=series, day_asked=day)
    raw = card["load"]() if raw is None else raw
    data, known = check_all(log, raw, card)
    card = {**card, "load": partial(already_loaded, data)}  # training reads the checked data too
    day = pick_day(day, data, card)

    settings = prepare_networks(log, series, card, data)
    history, problems = check_data(raw.loc[:day], card, known)  # nothing after this day
    today = history.index[-1]
    decide(log, f"forecast from {today.date()}", "last good day, up to the day asked",
           day_asked=day, problems=describe(problems))

    horizons = {}
    for horizon in card["horizons"]:
        models = prepare_models(series, card, data, horizon, settings)
        table = forecast_period(models, data, card, "val", horizon, known["floor"])
        decide(log, f"horizon {horizon}: {len(models)} models ready",
               "simple models fitted on training only, networks loaded",
               training_days=len(known["train"]), validation_days=len(table),
               lowest_allowed=known["floor"], alert_limit=known["alert limit"])
        choice = choose(log, table, card, horizon)
        answer = forecast_day(log, models, table, choice, history, problems, card, known, horizon)
        trust = measure_trust(log, table, data, card, known, horizon, choice["kept"])
        horizons[horizon] = {**answer, **trust}
    recent = history[card["daily value"]].iloc[-card["floor days"]:].mean()
    return {"series": series, "asked": day, "today": today, "problems": problems,
            "days checked": len(history), "recent": float(card["shown"](recent)),
            "alert limit": float(card["shown"](known["alert limit"])),
            "horizons": horizons, "log": log}


# --- The report. Fixed sentences, filled with the numbers above ---

def number(value):
    """Two decimals, without the strange '-0.00'."""
    return f"{round(value, 2) + 0.0:.2f}"


def signed(value):
    return f"{round(value, 2) + 0.0:+.2f}"


def date_words(day):
    return f"{day.day} {day:%B %Y}"


def row(*cells):
    return "| " + " | ".join(cells) + " |"


def table_top(first, card):
    ahead = card["words"]["ahead"].values()
    return [row(first, *ahead), row(*["---"] * (1 + len(ahead)))]


def years(split):
    return " to ".join(day[:4] for day in split)


def write_title(result, card):
    today, asked = result["today"], result["asked"]
    lines = [f"# {card['name']}: forecast made on {date_words(today)}", "",
             f"{card['words']['target']} All values are in {card['shown unit']}."]
    if today != asked:
        lines.append(f"**We asked for {date_words(asked)}, but this day has no usable value. "
                     f"So \"today\" means {date_words(today)}.**")
    lines += ["", f"*This is a replay of a past day. The forecast reads nothing after today, but the "
              f"models were chosen with all the years {years(card['splits']['val'])}. "
              "So the replay is a little too optimistic.*"]
    return lines


def write_forecast(result, card):
    parts = result["horizons"].values()
    ranges = [f"{number(p['range']['low'])} to {number(p['range']['high'])}" if p["range"]
              else "not given" for p in parts]
    limit, share = number(result["alert limit"]), 100 * (1 - card["alert"]["quantile"])
    happened = [number(p["observed"]) for p in parts]
    for position, p in enumerate(parts):
        if p["range"]:
            inside = p["range"]["low"] <= p["observed"] <= p["range"]["high"]
            happened[position] += f" ({'inside' if inside else 'outside'} the range)"
    lines = ["## 1. The forecast", "", *table_top("", card),
             row("**Forecast**", *[f"**{number(p['forecast'])}**" for p in parts]),
             row("Likely range (goal: right 8 times out of 10)", *ranges),
             row(f"Alert for a {card['words']['alert']}",
                 *[p["alert"] or "not given here" for p in parts]),
             row("Model used", *[p["kept"] for p in parts]),
             row(f"To compare: last {card['floor days']} days", *[number(result["recent"])] * len(parts)),
             row("What really happened (not used by the agent)", *happened), "",
             f"- **Alert:** *high* if the forecast reaches {limit}, a level passed on about {share:.0f} % of "
             "the training days. *Watch* if only the top of the range reaches it. We chose this limit."]
    for reason in dict.fromkeys(p["why range"] for p in parts if not p["range"]):
        lines.append(f"- **No range:** {reason}. So the agent cannot see a *watch*.")
    return lines


def write_data(result, card):
    problems, lines = result["problems"], ["## 2. Are the data good?", ""]
    if not problems:
        return lines + [f"Yes. {result['days checked']:,} days checked: no missing, double or "
                        "impossible value, and no recent value outside those seen in training."]
    lines.append(f"{len(problems)} problem(s) in {result['days checked']:,} days:")
    lines += [f"- {text}" for text in describe(problems)[:PROBLEMS_SHOWN]]
    if len(problems) > PROBLEMS_SHOWN:
        lines.append(f"- and {len(problems) - PROBLEMS_SHOWN} more, in the log")
    return lines


def write_choice_reason(part, ahead):
    """One sentence per horizon, with the numbers of the rule."""
    kept, best, rule = part["kept"], part["best"], part["rule"]
    text = f"- **{ahead.capitalize()}: {kept}**, {MODEL_WORDS[kept]}. "
    if kept == best:
        text += "It has the lowest loss."
    else:
        text += (f"{best} has the lowest loss. {kept} loses {rule['Gap'][kept]:.3f} more, but the interval "
                 f"goes from {rule['Low'][kept]:.3f} to {rule['High'][kept]:.3f}. It contains 0, "
                 "so it is not clearly worse.")
    if kept != rule.index[0]:
        before = rule.index[rule.index.get_loc(kept) - 1]
        text += (f" {before}, just before it in the list, is clearly worse than {best}: "
                 f"{rule['Low'][before]:.3f} to {rule['High'][before]:.3f}.")
    return text


def write_choice(result, card):
    parts, ahead = result["horizons"], card["words"]["ahead"]
    lines = ["## 3. Why these models?", "",
             "The rule: start from the simplest model, and keep the first one that is **not clearly worse "
             "than the best**. This means that the 95 % interval of the gap contains 0. It does not mean "
             f"equally good. The loss is {card['words']['loss']}. Lower is better. It is measured on "
             f"{years(card['splits']['val'])}. The networks also used these years to stop their training, "
             "so their loss is a little optimistic.", "",
             *[write_choice_reason(part, ahead[horizon]) for horizon, part in parts.items()], "",
             row("Model, simplest first", *[f"{title}: {words}" for words in ahead.values()
                                            for title in ("Loss", "Forecast today")]),
             row(*["---"] * (1 + 2 * len(parts)))]
    for name in card["models"]:
        cells = []
        for part in parts.values():
            pair = [f"{part['rule']['Mean loss'][name]:.3f}", number(part["others"][name])]
            cells += [f"**{cell}**" for cell in pair] if name == part["kept"] else pair
        lines.append(row(name, *cells))
    return lines


def write_reasons(result, card):
    parts = result["horizons"].values()
    lines = ["## 4. Why these numbers?", "",
             f"We start from a forecast for neutral days ({card['words']['neutral']}). "
             "Then each group of real values moves it up or down.", "", *table_top("", card),
             row("Neutral days", *[number(p["reasons"]["neutral forecast"]) for p in parts])]
    for group in card["groups"]:
        lines.append(row(group.capitalize(), *[signed(p["reasons"]["effects"][group]) for p in parts]))
    lines += [row("**= Forecast**", *[f"**{number(p['forecast'])}**" for p in parts]),
              row(f"What if {card['what if']['words']}?", *[number(p["what if"]) for p in parts]), "",
              "These reasons say what the model uses, not the real causes. A group at exactly 0 is not "
              "used by the model. Sums can differ by 0.01 or 0.02 because of rounding."]
    for part, ahead in zip(parts, card["words"]["ahead"].values()):
        if not any(part["reasons"]["effects"].values()):
            lines.append(f"For \"{ahead}\", {part['kept']} ignores the recent days: all its reasons are 0.")
    return lines


def write_trust(result, card):
    parts, simplest = result["horizons"].values(), next(iter(card["models"]))
    every_day, jumps = [[p["ranges"].iloc[line] for p in parts] for line in (0, 1)]
    lines = ["## 5. How much can we trust it?", "",
             f"Measured on all the days of {years(card['splits']['val'])}. In brackets: the simplest "
             f"model, {simplest}. {card['words']['scores']}", "", *table_top("", card)]
    for score in next(iter(parts))["scores"][simplest]:
        lines.append(row(score, *[f"{p['scores'][p['kept']][score]:.3f} ({p['scores'][simplest][score]:.3f})"
                                  for p in parts]))
    lines += [row("Range right, all days", *[f"{r['Inside %']:.0f} %" for r in every_day]),
              row("Range right, days with a jump",
                  *[f"{r['Inside %']:.0f} % of {r['Days']:.0f} days" for r in jumps]), "",
              f"- **Jump:** {card['jump']['words']}."]
    for part in parts:
        if "alerts" in part:
            lines.append(f"- **Alert:** {write_alerts(part['alerts'])}")
    return lines + [f"- {card['words']['warning']}"]


def write_alerts(alerts):
    high, watch = alerts.iloc[:2].to_dict("records")  # all days
    return (f"*high* caught {high['Caught']} of {high['High days']} high days and {high['First caught']} of "
            f"{high['First days']} first days, with {high['False alarms']} false alarms. With *watch*: "
            f"{watch['Caught']} high days, {watch['First caught']} first days, {watch['False alarms']} "
            "false alarms. A first day starts a high period: it is the hardest to see coming.")


def write_report(result):
    card = CARDS[result["series"]]
    parts = [write_title, write_forecast, write_data, write_choice, write_reasons, write_trust]
    return "\n\n".join("\n".join(part(result, card)) for part in parts) + "\n"


# --- Save ---

def to_plain(value):
    """Tables, dates and numpy numbers, in a form that JSON can store."""
    if isinstance(value, pd.DataFrame):
        return to_plain(value.to_dict("index"))
    if isinstance(value, (pd.Series, dict)):
        return {str(key): to_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.6g}") if np.isfinite(value) else None
    return value.item() if isinstance(value, np.generic) else value


def make_log(result):
    """The decisions, after a short summary. auto_final.py reads the models kept here."""
    kept = {horizon: part["kept"] for horizon, part in result["horizons"].items()}
    return to_plain({"series": result["series"], "forecast day": result["today"],
                     "models kept": kept, "decisions": result["log"]})


def save(result, folder):
    folder.mkdir(parents=True, exist_ok=True)
    decide(result["log"], "write the report and the log", "end of the work", folder=folder.name)
    (folder / "report.md").write_text(write_report(result), encoding="utf-8")
    (folder / "log.json").write_text(json.dumps(make_log(result), indent=1, ensure_ascii=False) + "\n",
                                     encoding="utf-8")


def main(arguments):
    if len(arguments) not in (1, 2) or arguments[0] not in CARDS:
        raise SystemExit(f"Give a series ({', '.join(CARDS)}), then a date if you want")
    series = arguments[0]
    day = read_day(arguments[1], CARDS[series]) if len(arguments) == 2 else None
    result = run(series, day)
    folder = folders(series)[0]
    if day is not None:
        folder = folder / arguments[1]  # the report of the default day is never replaced
    save(result, folder)
    print(write_report(result))
    print(f"Saved in {folder}: report.md and log.json, {len(result['log'])} decisions")


if __name__ == "__main__":
    main(sys.argv[1:])
