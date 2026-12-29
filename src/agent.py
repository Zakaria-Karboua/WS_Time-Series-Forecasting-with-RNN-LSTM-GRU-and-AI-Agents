"""A river agent: it observes, decides, acts, checks its work and explains it.

    python src/agent.py 1995-01-29       both horizons
    python src/agent.py 1995-01-29 1     one horizon
"""
import json
import sys
import time

import pandas as pd

import tools
from baselines import HORIZONS
from data import TARGET, load_station
from train import RESULTS_DIR

# Settings
LOG_DIR = RESULTS_DIR / "agent" / "logs"
FIRST_TEST_DAY = "2000-01-01"  # kept for the benchmark (step 3.4)
RELIABLE_HORIZON = 1  # at 7 days: no flood alert and never 'high' confidence
SURE, UNSURE = 0.75, 2.0  # width of the likely range, divided by the forecast
NAMES = {
    "precipitation_mean": "rain", "temperature_mean": "temperature",
    "humidity_mean": "air humidity", "radiation_global_mean": "sunlight",
    "discharge_vol_obs": "the river's own flow",
}


class RiverAgent:
    def __init__(self, table):
        self.table = table
        self.known = tools.learn_from_training(table)
        self.networks = {h: tools.load_networks(h) for h in HORIZONS}
        self.past = {h: tools.load_past_forecasts(h) for h in HORIZONS}

    def use(self, tool, reason, *inputs):
        """Call one tool, and log why it was called, its answer and its time."""
        start = time.perf_counter()
        answer = tool(*inputs)
        self.steps.append({"tool": tool.__name__, "why": reason, "answer": answer,
                           "ms": 1000 * (time.perf_counter() - start)})
        return answer

    def run(self, today, horizon):
        """Forecast the flow `horizon` days after today."""
        today, known, networks = pd.Timestamp(today), self.known, self.networks[horizon]
        self.steps = []
        history = self.table.loc[:today]  # the agent never sees the future
        result = {"today": str(today.date()), "horizon": horizon,
                  "target day": str((today + pd.Timedelta(days=horizon)).date())}

        # Observe
        data = self.use(tools.check_data, "never trust data without a check", history, today, known)
        if data["broken"]:
            history = self.use(tools.repair_data, "some values are broken", history, today, known)
            if history[TARGET].isna().any():
                return self.finish({**result, **self.fall_back(history, today, horizon, data)})
        river = self.use(tools.describe_river, "know the situation", history, known)

        # Act
        answer = self.use(tools.forecast, "the data can be used", history, networks, known)
        simple = self.use(tools.simple_forecasts, "compare with simple forecasts",
                          history, today, horizon, known)
        limits = None
        if not data["broken"]:  # past errors were measured with good data
            limits = self.use(tools.likely_range, "learn from past errors",
                              answer, self.past[horizon], today)
        reasons = self.use(tools.find_reasons, "explain the forecast", history, networks, known)

        # Decide if this day needs more work
        worries = self.find_worries(river, data, limits)
        similar = more_rain = None
        if worries:
            why = ", ".join(worries)
            similar = self.use(tools.find_similar_weeks, why, history, horizon, known)
            more_rain = self.use(tools.what_if_more_rain, why, history, networks, known)

        result.update(answer, broken=data["broken"], river=river, simple=simple, range=limits, reasons=reasons,
                      worries=worries, similar=similar, more_rain=more_rain,
                      alert=self.alert(answer["forecast"], limits, data, horizon),
                      confidence=self.confidence(answer["forecast"], limits, data, river, horizon))
        return self.finish(result)

    def find_worries(self, river, data, limits):
        """Reasons to look more closely. An empty list means a calm day."""
        worries = [f"{NAMES[name]} has a value never seen in 1970-1989" for name in data["unusual"]]
        if data["broken"]:
            worries.append("some data were repaired")
        if river["level"] in ("high", "flood"):
            worries.append(f"{river['level']} water")
        if river["trend"] == "rising":
            worries.append("the river is rising")
        if river["weather"] == "very wet":
            worries.append("very wet days")
        if limits and limits["networks disagree"]:
            worries.append("the networks disagree more than usual")
        return worries

    def alert(self, forecast, limits, data, horizon):
        """Warning: a flood is expected. Watch: a flood is possible."""
        if horizon > RELIABLE_HORIZON:
            return "not possible this far ahead"
        if forecast >= self.known["flood"]:
            return "WARNING"
        if limits and limits["high"] >= self.known["flood"]:
            return "WATCH"
        return "unknown" if data["broken"] else "none"

    def confidence(self, forecast, limits, data, river, horizon):
        """From the width of the likely range, and signs of a difficult day."""
        if data["broken"]:
            return "low"
        if limits is None:
            return "unknown"
        width = (limits["high"] - limits["low"]) / max(forecast, 0.05)
        if data["unusual"] or width > UNSURE:
            return "low"
        difficult = (limits["networks disagree"] or river["weather"] == "very wet"
                     or horizon > RELIABLE_HORIZON)
        return "high" if width < SURE and not difficult else "medium"

    def fall_back(self, history, today, horizon, data):
        """No recent flow at all: use the usual flow of that calendar day."""
        simple = self.use(tools.simple_forecasts, "the networks need a recent flow",
                          history, today, horizon, self.known)
        return {"forecast": simple["usual for the date"], "fallback": True,
                "broken": data["broken"], "alert": "unknown", "confidence": "low"}

    def finish(self, result):
        result["steps"] = self.steps
        return result


def explain(result):
    """Turn the result into a few plain sentences."""
    days = "1 day" if result["horizon"] == 1 else f"{result['horizon']} days"
    lines = [f"Forecast for {result['target day']} ({days} ahead, made on {result['today']})",
             f"  {result['forecast']:.1f} m3/s | confidence: {result['confidence']} | flood alert: {result['alert']}"]
    if result["broken"]:
        problems = [f"{NAMES[name]} ({count} of the last {tools.WINDOW} days)"
                    for name, count in result["broken"].items()]
        lines.append(f"  Data problem: missing or impossible values of {', '.join(problems)}.")
    if "fallback" in result:
        lines.append("  Without a recent flow I cannot use the networks. This is the usual flow for the date.")
        return "\n".join(lines)
    if result["broken"]:
        lines.append("  I repaired them, so trust this forecast less. I cannot give a likely range.")

    river, limits, simple = result["river"], result["range"], result["simple"]
    if limits:
        lines.append(f"  Likely between {limits['low']:.1f} and {limits['high']:.1f} m3/s "
                     "(8 times out of 10 after similar forecasts).")
    today = "Today, using repaired values" if result["broken"] else "Today"
    lines.append(f"  {today}: {river['flow']:.1f} m3/s, {river['level']} and {river['trend']} "
                 f"({river['change %']:+.0f} % in a day). Last 3 days: {river['weather']}, "
                 f"{river['rain 3 days']:.0f} mm of rain.")
    lines.append(f"  Why: an average week would give {result['reasons']['average week']:.1f}. "
                 + describe_reasons(result) + ".")
    lines.append(f"  Simple forecasts: same as today {simple['persistence']:.1f}, "
                 f"usual for the date {simple['usual for the date']:.1f}.")
    if result["worries"]:
        after = [week["flow after"] for week in result["similar"]]
        lines.append(f"  I looked closer because: {', '.join(result['worries'])}.")
        lines.append(f"  After the {len(after)} most similar weeks of 1970-1989, the flow was "
                     f"{min(after):.1f} to {max(after):.1f} m3/s (closest: {result['similar'][0]['day']}).")
        lines.append(f"  With {tools.EXTRA_RAIN:.0f} mm more rain today, I would forecast {result['more_rain']:.1f} m3/s.")
    return "\n".join(lines)


def describe_reasons(result):
    """The inputs that change the forecast by at least 5 %, three at most."""
    smallest = max(0.05 * result["forecast"], 0.05)
    words = [f"{NAMES[name]} {'adds' if effect > 0 else 'removes'} {abs(effect):.1f}"
             for name, effect in result["reasons"]["effects"].items() if abs(effect) >= smallest]
    text = ", ".join(words[:3]) if words else "nothing stands out"
    return text[0].upper() + text[1:]


def to_plain(value):
    """Tables and numpy numbers, in a form that JSON can store."""
    return value.round(2).to_dict("list") if isinstance(value, pd.DataFrame) else value.item()


def save_log(result):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file = LOG_DIR / f"{result['today']}_h{result['horizon']}.json"
    file.write_text(json.dumps(result, indent=1, default=to_plain), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Give a date, for example: python src/agent.py 1995-01-29")
    today = pd.Timestamp(sys.argv[1])
    if today + pd.Timedelta(days=max(HORIZONS)) >= pd.Timestamp(FIRST_TEST_DAY):
        raise SystemExit("Dates from 2000 are kept for the benchmark. Choose a day in 1990-1999.")
    table = load_station()
    agent = RiverAgent(table)
    for horizon in [int(h) for h in sys.argv[2:]] or HORIZONS:
        result = agent.run(today, horizon)
        save_log(result)
        print(explain(result))
        print(f"  [What really happened: {table[TARGET][result['target day']]:.1f} m3/s]\n")
