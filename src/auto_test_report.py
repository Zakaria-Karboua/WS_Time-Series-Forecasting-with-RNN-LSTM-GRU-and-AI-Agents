"""Read the saved test results and compare them with what we announced before the runs.

    python src/auto_test_report.py            all the series whose test period was used
    python src/auto_test_report.py oil        one series

Only saved files are read: no data are loaded, no model is used, nothing is chosen.
The tables are saved in results/auto/<series>/final/report_*.csv.
"""
import json
import sys

import pandas as pd

from auto_cards import CARDS
from auto_final import final_folder
from auto_tools import mean_interval, score_alerts

# Settings
SIMPLE_ALERT = {"oil": "5-day average", "DE215050": "Persistence"}  # Persistence: already high today
LEFT_OUT = {"oil": 2020}  # only to understand the result, never as the main result
RECURRENT = ["RNN", "GRU", "LSTM"]
LARGEST_DAYS = 5
SAME = 1e-6  # largest difference allowed with the gains saved by the test run


# --- Saved files ---

def read_table(series, split, name):
    return pd.read_csv(final_folder(series) / f"{split}_{name}.csv")


def read_forecasts(series, split, horizon):
    file = final_folder(series) / f"{split}_forecasts_h{horizon}.csv"
    return pd.read_csv(file, index_col="Forecast day", parse_dates=True)


def read_about(series):
    return json.loads((final_folder(series) / "test_about.json").read_text(encoding="utf-8"))


def kept_model(series, horizon):
    return read_about(series)["models kept on validation"][str(horizon)]


def best_of_validation(series, horizon):
    """The candidate with the lowest mean loss on validation. References cannot be chosen."""
    scores = read_table(series, "val", "scores")
    scores = scores[(scores["Horizon"] == horizon) & (scores["Role"] != "reference")]
    return scores.set_index("Model")["Mean loss"].idxmin()


# --- Comparisons ---

def verdict(low, high):
    """The words fixed before the test runs."""
    if low > 0:
        return "confirmed"
    return "contradicted" if high < 0 else "not decided"


def gain_over(table, card, horizon, kept, other, year_left_out=None):
    """Mean loss of the other model minus that of the kept one. Positive: the kept one is better."""
    loss = {name: card["daily loss"](table["Observed"], table[name]) for name in (kept, other)}
    gain, blocks = loss[other] - loss[kept], card["blocks"](table.index, horizon)
    if year_left_out:
        days = blocks.year != year_left_out
        gain, blocks = gain[days], blocks[days]
    low, high = mean_interval(gain, blocks)
    return {"Gain": gain.mean(), "Low": low, "High": high}


def announced(series, card, horizon):
    """The other models, and why we compare with them. The kept model is never compared with itself."""
    kept, simplest = kept_model(series, horizon), next(iter(card["models"]))
    others = [(simplest, "simplest model"), *[(name, "announced") for name in card["gains over"]],
              (best_of_validation(series, horizon), "best model of validation")]
    return [(name, why) for name, why in others if name != kept]


def compare_all(series, card):
    """One line per comparison: validation, test, and the word for the test."""
    rows = []
    for horizon in card["horizons"]:
        kept = kept_model(series, horizon)
        tables = {split: read_forecasts(series, split, horizon) for split in ("val", "test")}
        for other, why in announced(series, card, horizon):
            row = {"Horizon": horizon, "Kept": kept, "Against": other, "Why": why}
            for split, table in tables.items():
                gain = gain_over(table, card, horizon, kept, other)
                row |= {f"{split} {key}": value for key, value in gain.items()}
            rows.append({**row, "Word": verdict(row["test Low"], row["test High"])})
    return pd.DataFrame(rows)


def check_gains(series, comparisons):
    """The gains saved by the test run must be found again."""
    saved = read_table(series, "test", "gains").set_index(["Horizon", "Model", "Over"])
    gaps = []
    for _, row in comparisons.iterrows():
        key = (row["Horizon"], row["Kept"], row["Against"])
        if key in saved.index:
            gaps += [abs(row[f"test {name}"] - saved.loc[key, name]) for name in ("Gain", "Low", "High")]
    assert max(gaps) < SAME, "the gains differ from the test run"
    return f"{len(gaps) // 3} gains are also in the test files, largest difference {max(gaps):.0e}"


# --- Range by year ---

def range_by_year(series, card):
    rows = []
    for horizon in card["horizons"]:
        for split in ("val", "test"):
            table = read_forecasts(series, split, horizon).dropna(subset=["Range low", "Range high"])
            inside = table["Observed"].between(table["Range low"], table["Range high"])
            above = table["Observed"] > table["Range high"]
            year = card["blocks"](table.index, horizon).year
            for one in year.unique():
                days = year == one
                rows.append({"Horizon": horizon, "Period": split, "Year": one, "Days": int(days.sum()),
                             "Inside %": 100 * inside[days].mean(), "Above %": 100 * above[days].mean()})
    return pd.DataFrame(rows)


# --- Alerts ---

def compare_alerts(series, card):
    """The alerts of the agent, and those of a simple model with the same limit."""
    horizon, simple = card["alert"]["horizon"], SIMPLE_ALERT[series]
    limit, parts = read_about(series)["alert limit"], []
    for split in ("val", "test"):
        table = read_forecasts(series, split, horizon)
        alarm = (table[simple] >= limit).map({True: "high", False: "none"})
        answers = pd.DataFrame({"low": 0.0, "alert": alarm})  # low: score_alerts asks for a range
        lines = {f"Agent, {kept_model(series, horizon)}": read_table(series, split, "alerts").iloc[:2],
                 f"Simple, {simple}": score_alerts(table["Observed"], answers, limit).iloc[:1]}
        for who, scores in lines.items():
            scores = scores.drop(columns=["Period", "Horizon", "Model"], errors="ignore")
            scores.insert(0, "Who", who)
            scores.insert(0, "Period", split)
            parts.append(scores)
    return pd.concat(parts, ignore_index=True)


# --- Networks, extreme days and largest move ---

def compare_networks(series, card):
    """The MLP against each network with a memory. Positive gain: the MLP is better."""
    rows = []
    for horizon in card["horizons"]:
        table = read_forecasts(series, "test", horizon)
        year = card["blocks"](table.index, horizon).year
        for other in RECURRENT:
            gain = gain_over(table, card, horizon, "MLP", other)
            loss = [card["daily loss"](table["Observed"], table[name]).groupby(year).mean()
                    for name in ("MLP", other)]
            rows.append({"Horizon": horizon, "Model": "MLP", "Against": other, **gain,
                         "Word": verdict(gain["Low"], gain["High"]),
                         "Years where the other is better": int((loss[1] < loss[0]).sum()),
                         "Years": year.nunique()})
    return pd.DataFrame(rows)


def largest_share(values, count):
    """Share of the largest days in the total, in %."""
    return 100 * values.nlargest(count).sum() / values.sum()


def share_of_largest_days(series, card):
    """How much a few days weigh in the squared error, and in the loss of the card."""
    rows = []
    for horizon in card["horizons"]:
        table = read_forecasts(series, "test", horizon)
        for name in [*card["models"], *card["references"]]:
            error = (table["Observed"] - table[name]) ** 2
            loss = card["daily loss"](table["Observed"], table[name])
            rows.append({"Horizon": horizon, "Model": name,
                         "Largest day, % of squared error": largest_share(error, 1),
                         f"{LARGEST_DAYS} largest days, % of squared error": largest_share(error, LARGEST_DAYS),
                         f"{LARGEST_DAYS} largest days, % of the loss": largest_share(loss, LARGEST_DAYS)})
    return pd.DataFrame(rows)


def largest_move(series, card, year):
    """Highest forecast of each model, and its forecast before the largest result, in the unit shown.

    The last columns split its gap with the first reference of the card: this year, and this day alone.
    """
    show, reference, rows = card["shown"], card["gains over"][0], []
    day = read_forecasts(series, "test", card["horizons"][0])["Observed"].idxmax()
    for horizon in card["horizons"]:
        table = read_forecasts(series, "test", horizon)
        in_year = card["blocks"](table.index, horizon).year == year
        for name in [*card["models"], *card["references"]]:
            gap = (card["daily loss"](table["Observed"], table[name])
                   - card["daily loss"](table["Observed"], table[reference])) / len(table)
            rows.append({"Horizon": horizon, "Model": name, "Highest forecast": show(table[name].max()),
                         "Forecast day": day.date(), "Forecast": show(table.loc[day, name]),
                         "What happened": show(table.loc[day, "Observed"]),
                         f"Gap with {reference}": gap.sum(), f"Gap from {year}": gap[in_year].sum(),
                         "Gap from this day": gap[day]})
    return pd.DataFrame(rows)


# --- To understand only ---

def without_year(series, card, year):
    """Scores of every model, and gain of the kept model, when one year is left out."""
    rows = []
    for horizon in card["horizons"]:
        table, kept = read_forecasts(series, "test", horizon), kept_model(series, horizon)
        some = table[card["blocks"](table.index, horizon).year != year]
        for name in [*card["models"], *card["references"]]:
            row = {"Horizon": horizon, "Model": name}
            for words, part in [("all", table), (f"without {year}", some)]:
                row |= {f"{score}, {words}": value
                        for score, value in card["scores"](part["Observed"], part[name]).items()}
            if name != kept:
                gain = gain_over(table, card, horizon, kept, name, year_left_out=year)
                row |= {f"{key} of the kept model, without {year}": value for key, value in gain.items()}
            rows.append(row)
    return pd.DataFrame(rows)


# --- The whole report ---

def report(series):
    card = CARDS[series]
    comparisons = compare_all(series, card)
    tables = {"comparisons": comparisons, "range_by_year": range_by_year(series, card),
              "alerts": compare_alerts(series, card), "networks": compare_networks(series, card),
              "largest_days": share_of_largest_days(series, card)}
    if series in LEFT_OUT:
        tables["largest_move"] = largest_move(series, card, LEFT_OUT[series])
        tables[f"without_{LEFT_OUT[series]}"] = without_year(series, card, LEFT_OUT[series])
    print(f"\n=== {card['name']}, {' to '.join(read_about(series)['period'])} ===")
    print(check_gains(series, comparisons))
    for name, table in tables.items():
        table.to_csv(final_folder(series) / f"report_{name}.csv", index=False)
        print(f"\n{name}\n{table.to_string(index=False, float_format='%.3f')}")


def main(arguments):
    used = [series for series in CARDS if (final_folder(series) / "test_about.json").exists()]
    if any(series not in used for series in arguments):
        raise SystemExit(f"Give one of the series with a saved test run: {', '.join(used)}")
    for series in arguments or used:
        report(series)


if __name__ == "__main__":
    main(sys.argv[1:])
