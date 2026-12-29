# Week 4 plan: one automatic forecasting agent, tested on Brent oil volatility

**Goal:** one agent for any daily series. We describe the series in a short "card". The agent then checks the data, fits the models, chooses one, forecasts and explains, with one command. The main series is Brent oil volatility, 1 and 5 trading days ahead. We forecast the size of price moves, not their direction. This is a study, not investment advice.

**Deadline:** about 12 January 2027.

**Questions for the report:** "no" is also a good answer to both.
1. Do the networks beat HAR and GARCH, two simple models that are hard to beat?
2. Does the same agent, with no change, work on a river it has never seen?

**Changed on 2026-12-29:** the agent is now general and automatic (sections 7 to 12). Sections 1 to 6 are the oil study. Its data, split and scores do not change.

Counts marked [checked] come from the real file, downloaded on 2026-12-29 (`python src/oil_data.py` for the splits), and for the rivers from the CAMELS-DE files. No volatility or flow of a test period was looked at, only the number of missing days.

## 1. Data
- **Source:** Europe Brent spot price, U.S. Energy Information Administration (EIA), daily file `RBRTEd.xls`: https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?n=PET&s=RBRTE&f=D. Free, no account. Dollars per barrel, one price per trading day.
- **Usage terms, read on 2026-12-29:** EIA says its data are in the public domain and asks for a citation with the date (https://www.eia.gov/about/copyrights_reuse.php).
- **Why not FRED:** FRED has the same series (`DCOILBRENTEU`), tagged "Public Domain: Citation Requested". But its terms (https://fred.stlouisfed.org/legal/) forbid using FRED content for "the development or training of any software program or system or machine learning", even for education. The two files have the same 9,157 prices. [checked]
- **Dates:** 1987-05-20 to 2026-12-22 today. [checked]
- **Gaps:** 1,173 of 10,330 weekdays have no price. Most are in 1993-2006: 951 of 3,651 weekdays. [checked]
- **So we use 2008-01-01 to 2026-09-30 only:** 151 empty weekdays in almost 19 years, about 8 a year, as expected for holidays. The longest gap between two prices is 6 calendar days. [checked]
- **Rule for gaps:** remove empty days, never fill them. A filled price gives a false return of zero, which looks like a calm day. A return goes from one known price to the next.
- **Why Brent and not WTI:** WTI fell to -36.98 dollars on 2020-04-20, and a negative price has no logarithm. Brent has no price at or below zero. [checked]
- **Storage:** `data/brent.csv`, ignored by git like the river data. It stops at the last test day. We write the download date and a checksum in the notes, because EIA updates the file.

## 2. Target
- **Return, in %:** `r_t = 100 × ln(P_t / P_{t-1})`.
- **What we forecast:** the variance, meaning the average squared return of the coming days.
  - 1 day: `v = r²_{t+1}`
  - 5 days: `v = (r²_{t+1} + ... + r²_{t+5}) / 5`
- **What we show to people:** volatility, `√v`, in % per day.
- **Why it is only an estimate:** the river flow is measured, but volatility is never observed. We only see one return per day, drawn from a hidden distribution. On a very risky day, the price can end almost where it started.
- **How noisy it is:** if returns were normal, `r²` would be right on average, but 38 % of days would still show a move smaller than half of the true volatility. Five days give a better estimate than one, but still a rough one.
- **Consequence:** even a perfect model would have poor scores at 1 day. We compare models with each other, not with a perfect score.

## 3. Split by time
- **Train** 2008 to 2015 (2,014 returns), **validation** 2016 to 2019 (1,020), **test** 2020-01-01 to 2026-09-30 (1,707). [checked]
- **Test period fixed on 2026-12-29, before any score.** It does not move, even if newer prices arrive.
- **Rule for sharing:** each split builds its windows from its own returns only. Its first 22 returns are used as inputs, never as targets. All 5 target days must be inside the split. So no return, input or target, is in two splits.
- **Cost:** 26 days per split at 5 days ahead. Windows left: 1,988 / 994 / 1,681. At 1 day ahead: 1,992 / 998 / 1,685. [checked]
- **Same dates for every model** and every window length. The first test forecast is made on 2020-01-31, before the 2020 crisis.
- **Checks in code:** the returns used by the three splits do not overlap, and changing future prices does not change a forecast.
- **Overlap inside a split:** two neighbouring 5-day targets share 4 returns, so the errors are not independent. For the 95 % intervals we resample whole quarters, not days.
- **One exception to explain:** GARCH carries its state forward from day to day, so it remembers older returns. This is the past, so it is not a leak.

## 4. Baselines
All are fitted on 2008-2015 only, then kept fixed, like the networks.
- **Constant:** the mean training variance, the same forecast every day. A model that does not beat it has learned nothing about calm and nervous periods.
- **5-day average:** the average squared return of the last 5 days, at both horizons. Yesterday alone does not work: some returns are exactly zero, and QLIKE cannot score a forecast of zero.
- **22-day average:** the average squared return of the last 22 days, at both horizons. New. On day 2, HAR put almost all its weight on this average (0.98 and 0.97), so we check if fitting HAR adds anything to it. It has nothing to fit.
- **HAR:** linear regression on three averages of `r²`: last day, last 5 days, last 22 days. It is the "linear regression" of this project. We fit two versions, one that minimises the squared error and one that minimises QLIKE, with all coefficients at 0 or above. For each horizon, we keep the one with the lowest validation QLIKE. Done on day 2: the QLIKE version, at both horizons. Only this one is a candidate for the agent.
- **GARCH(1,1):** `σ²_{t+1} = ω + α r_t² + β σ²_t` with zero mean, because our target is the raw squared return. Tomorrow's variance depends on today's shock and today's variance. For 5 days, average its forecasts of days 1 to 5.
- **Tool for GARCH:** the `arch` package, checked against our own few lines of the recursion.
- **Floor for every model:** a forecast cannot be below the smallest 22-day variance of the training period. HAR could otherwise give a negative variance, and a forecast very close to zero makes QLIKE explode.

## 5. Networks
- **Models:** RNN, LSTM, GRU and the MLP, 64 hidden units, one model per horizon, 5 seeds.
- **Inputs:** the return (its sign matters: falls and rises may act differently) and its absolute value. Scaling is learned on training only.
- **Output:** a softplus, `ln(1 + eˣ)`, after the last layer, so the variance is always positive. It is added around the river classes, which do not change.
- **Target:** the variance divided by its training mean, one mean per horizon. Values are then around 1, and always positive like the softplus. Forecasts are multiplied back before any score.
- **Same training rules as the river**, in a new loop that also accepts QLIKE (`auto_train.py`): Adam 0.001, batch 256, gradient clipping 1.0, at most 200 epochs, patience 15, best validation epoch kept.
- **Window:** 5, 10 or 22 days, chosen on validation for each horizon, so no model sees more days than HAR. That is 120 trainings (3 windows, 4 models, 2 horizons, 5 seeds), against 240 for the river, on far fewer days.
- **Loss:** the river used MSE. Here a few crisis days can dominate it, so we also try QLIKE as the loss, on validation, with the window chosen for that horizon (40 more trainings, 160 in total).
- **Rule written before the runs:** for each horizon separately, keep the lowest validation QLIKE, averaged over the networks. The window and the loss can therefore differ between 1 and 5 days. If the gap is within the seed noise, keep the simpler setting: shorter window, MSE.
- **Main risk:** only about 2,000 training days, against 7,032 for the river. The networks may overfit and lose to HAR or GARCH.

## 6. Scores
**RMSE**, on the variance (in %²). We do not use RMSE on the absolute return: it rewards forecasts that are about 20 % too low, because the average absolute return is only 0.8 times the volatility (normal returns).

**QLIKE**, the main score.
- **Intuition:** RMSE only sees the distance, so a few crisis days decide everything. QLIKE looks at the ratio between what happened and the forecast. It also punishes a risk forecast that is too low more than one that is too high, which is what we want for an alert.
- **Math:** `QLIKE = average of [ ln(f) + v / f ]`, with `f` the forecast variance and `v` the observed estimate. Lower is better, and it can be negative. The best `f` is the true average variance.
- **Example with v = 4:** f = 4 gives 2.386. Half (f = 2) gives 2.693, so +0.307. Double (f = 8) gives 2.579, so only +0.193.
- **Why both scores are fair:** with a noisy but unbiased estimate, RMSE on the variance and QLIKE still rank the models correctly on average (Patton, 2011).
- **Code:**

```python
def qlike(observed, forecast):
    """Both are variances. Lower is better."""
    return np.mean(np.log(forecast) + observed / forecast)
```

We report mean ± standard deviation over the seeds, and the gain over HAR with its 95 % interval. We also give the scores year by year, because 2020 may dominate RMSE. 2026 stops on September 30.

## 7. Agent
**Idea:** the agent knows how to forecast a daily series, but not which one. Everything about the series is in its *card*, a plain dictionary. There is no "if oil" or "if river" in the agent.

### 7.1 One command
`python src/auto_agent.py oil` does, in this order:
1. **Check** the data: missing days, duplicates, impossible values, values never seen in training.
2. **Fit** the baselines on training.
3. **Train** the networks, after choosing their window and loss on validation if the card gives several.
4. **Choose** the model, separately for each horizon (rule in 7.4).
5. **Forecast** with a likely range and an alert level.
6. **Explain:** reasons, and what if.
7. **Write** `report.md` (about one page) and `log.json` in `results/auto/oil/`. The log has every step and decision: what, why, the numbers used, the time.

- **Day of the forecast:** the last validation day with a known result, or a date we give: `python src/auto_agent.py oil 2018-11-20`. A day of the test period is refused, and the data are cut at the end of validation when they are loaded.
- **Second run:** saved networks are loaded again if their settings are the same as in the card. Otherwise they are trained again.

### 7.2 The three cards

| Field | Oil | DE214030 (Neukenroth) | DE215050 (Partenstein) |
|---|---|---|---|
| Loader | `oil_data.py` | `data.py` | same as DE214030 |
| Target | variance of the next h days, %² | flow on day t+h, m³/s | same |
| Shown as | its square root, % per day | m³/s | same |
| Horizons | 1 and 5 trading days | 1 and 7 days | same |
| Split | section 3 | 1970-10-01 to 1989, 1990-1999, 2000-2020 | same |
| Forecast days | rule of section 3 | by target date, as in Week 2 | same |
| Inputs | return and its size | rain, temperature, humidity, radiation, flow. Linear regression also has water level | same |
| Models, simplest first | constant, 5-day average, 22-day average, HAR, GARCH, MLP, RNN, GRU, LSTM | persistence, climatology, linear regression, MLP, RNN, GRU, LSTM | same |
| Network settings | windows 5, 10, 22; MSE or QLIKE; softplus | 7 days, MSE, fixed in Week 2 | same, not tuned again |
| Loss per day | QLIKE | squared error | same |
| Blocks for the interval | 16 quarters | 10 years | same |
| Scores in the report | QLIKE, RMSE | NSE, KGE, RMSE | same |
| Lowest forecast allowed | smallest 22-day variance of training | smallest 7-day mean flow of training | same |
| Alert limit | 90th percentile of training, 5 days ahead: 3.28 % per day [checked] | 99th percentile, 1 day ahead: 18.5 m³/s [checked] | 99th percentile, 1 day ahead: 15.5 m³/s [checked] |
| Reasons, by group | today, rest of the week, older days | the inputs | same |
| What if | the price had fallen 5 % today | 20 mm more rain today | same |
| Test period | once, after your yes | never, already used in Weeks 2 and 3 | once, after your yes |

The card also has the words for the explanation: names of the series, inputs, levels and alert.

### 7.3 Every model has the same two functions
- `fit(data, card, horizon)` returns what was learned, in a dictionary. It learns from training only. The networks also read validation to stop early, as in Week 2.
- `forecast(fitted, history)` returns one number. `history` stops at day t, so a model cannot see the future.
- The model takes what it needs from the history: 22 days for HAR, 7 for a river network, everything since 2008 for GARCH, only the date for climatology.
- **A network model is the mean of its 5 seeds.** The scores of each seed are also saved.

### 7.4 Choice rule
For each horizon separately:
1. Find the model with the lowest average loss on validation: the *best*.
2. Start from the simplest model and go up the list of the card.
3. Keep the first model whose 95 % interval of (its loss minus the loss of the best) contains 0.

The interval comes from 10,000 draws of whole blocks (quarters or years), as on day 2.

- **It replaces decision 10.** HAR and GARCH can win, and so can the 22-day average.
- **What we already knew:** the rule is written before any oil network is trained, but after the baseline scores of day 2. We also previewed the rule on validation on 2026-12-29, with the baselines and the 22-day average. The report must say both.
- **Frozen:** since 2026-12-29, the rule and the order of the models do not change.
- **The order matters:** on day 2, HAR and GARCH are not clearly different. HAR is before GARCH because it is a linear regression on 22 days, while GARCH keeps a hidden state since 2008. With the validation scores we have, the rule keeps HAR at 1 day but the 22-day average at 5 days (95 % interval of its loss minus the loss of GARCH, the best: -0.005 to +0.047). The networks are not in this comparison yet, so the final choice can change.
- **Limit 1:** "contains 0" means *not clearly worse*, not *equally good*. With 16 quarters or 10 years, the intervals are wide, so the rule often prefers a simple model.
- **Limit 2:** the networks use validation for early stopping and settings, so their validation score is slightly optimistic. The rule reduces this problem but does not remove it.
- **Limit 3:** the rule compares each model only with the best one, not with the models in between. It can keep the 22-day average at 5 days although HAR is clearly better than it (QLIKE gain 0.018, 95 % interval 0.007 to 0.032 on validation). The rule does not change.

### 7.5 Range, reasons, what if, alert: the same code for every model
They only call `forecast(fitted, history)`, so they do not need to know the model.
- **Likely range (goal 80 %):** take the 100 past forecasts closest in size whose result is already known, and look at observed / forecast. If sizes are equal, take the most recent. With fewer than 250 past forecasts, there is no range. At 1 day, the oil range will be very wide.
- **Reasons:** Shapley values on the groups of the card. A group is replaced by neutral days, and the model forecasts again. For rivers, a neutral day is the training mean. For oil, a return of 0 would be a very calm day, so a neutral day is a move of average size, up one day and down the next.
  - "Older days" means the whole history before the last 5 days, because GARCH reads it all.
  - They are computed on the number we show. Then they add up exactly in % per day, which reasons in %² would not do after the square root.
- **What if:** the card changes the history, and the model forecasts again.
- **Simple models:** the constant and climatology ignore recent days, so all reasons are 0 and "what if" changes nothing. The report must say this, not hide it.
- **Alert:** *high* if the forecast is at or above the limit, *watch* if only the top of the range is. The oil limit gives 76 days in 23 episodes on validation. [checked] The limits are ours, not official.
- **Second opinion:** the forecasts of all the models are shown next to the chosen one.
- **Broken data:** the card has one repair. Oil removes the day, because a filled price looks like a calm day. Rivers take the last good value, which was about as good as the Week 3 agent. The report says it and gives no range. A value never seen in training is kept and reported, because it can be a real crisis or flood.
- **No "high, medium, low" confidence:** its limits were tuned on one river. The range and the list of problems replace it.

### 7.6 How we know that it works
- **Oil:** the baselines must give exactly the scores of day 2.
- **DE214030, validation only:** the scores must be close to Week 2. Limits fixed now: 0.001 NSE for the baselines, 0.01 for the networks and the MLP.

| Validation NSE, 7 days of inputs | h = 1 | h = 7 |
|---|---|---|
| Persistence | 0.765 | -0.209 |
| Climatology | 0.073 | 0.073 |
| Linear regression, with water level | 0.867 | 0.252 |
| MLP | 0.920 | 0.270 |
| RNN | 0.930 | 0.280 |
| GRU | 0.934 | 0.279 |
| LSTM | 0.930 | 0.281 |

  Two traps: Week 2 gives the average score of 5 single networks, not the score of their mean, and it does not raise negative flows. So we compare seed by seed, before the lowest forecast is applied.
- **DE215050, a new river:** it has 0 missing days in all three periods. [checked]
  1. Commit the agent when oil and DE214030 work. DE215050 is not run before.
  2. Add its card only, and run the command.
  3. Count the lines changed since that commit in all the `auto_` files except `auto_cards.py`. **Goal: 0.** If it is not 0, report the real number and why.
- **No special case:** a search for "oil", "river" and "DE2" in `auto_agent.py`, `auto_tools.py`, `auto_train.py` and `auto_final.py` must find nothing.
- **No future data:** changing all values after day t must not change any forecast, for each card.

### 7.7 Test period
- `python src/auto_final.py oil val` is the rehearsal, `python src/auto_final.py oil test` is the single run. It scores all the models and the agent together. The choice made on validation does not change.
- **It needs your explicit yes, once per series.** The script also asks to type the name of the series, and refuses if the results exist or if the card says "never".
- A yes for oil is not a yes for DE215050.

## 8. Files
Plain dictionaries and short functions, no framework. New files only, in `src/`. A subfolder would break the imports we use now.

**Kept:** `oil_config.py`, `oil_data.py`, `oil_evaluate.py`, and `oil_baselines.py` with one more baseline, the 22-day average.

**New, general.** They replace `oil_train.py`, `oil_agent.py` and `oil_final.py`, which were never written:
- `auto_cards.py`: the three cards, the only file that names a series
- `auto_models.py`: `fit` and `forecast` for every model. HAR and GARCH come from `oil_baselines.py`
- `auto_train.py`: one training loop, with the loss as an input, and the window and loss choice
- `auto_tools.py`: data check, choice rule, range, reasons, what if, alert
- `auto_agent.py`: the command, the report and the log
- `auto_final.py`: rehearsal and single test run
- `notebooks/04_auto_demo.ipynb`

**Folders:** `results/auto/<series>/` and `checkpoints/auto/<series>/`. The baseline files of day 2 stay in `results/oil/`.

**River protection:** the code and results of Weeks 2 and 3 stay unchanged. We import `data.py`, `models.py` and `evaluate.py`, and never edit them. The separate checkpoint folder matters: the river agent loads every `*_h1_*` network it finds in `checkpoints/`. At the end, `git diff 8c6a23b` must show no change in `src/` outside `oil_` and `auto_` files, and none in `results/` outside `oil/` and `auto/`.

## 9. Lessons from the river
- **Simple baselines first.** The MLP came late and showed that memory adds little. Here every simple model is a candidate, and wins if the networks are not clearly better.
- **Fair comparison for the agent.** Its small gain came from averaging. Here the agent uses one of the models of the table, so it cannot be more accurate than that model. What it adds is the automatic work, the choice, the range and the explanation.
- **Fair alerts.** The watch level caught more floods, but with more false alarms. We always report both: high-risk days caught, first days of an episode caught, false alarms.
- **Look at the hard days.** The river range held 81 % of the time, but 49 % when the flow rose fast. We report range and errors separately when the target jumps.
- **Test period used once.** For the river there were two runs, models then agent. Here there is one run for both.
- **Reports from scripts.** Every number in the report must come from a saved file.

## 10. Schedule, to about 12 January 2027
Days 1 and 2 are done (data, scores, oil baselines). The dates below are the latest ones: a step can start as soon as the one before is checked.

| Latest date | Step | Done when |
|---|---|---|
| 30 Dec | Update `CLAUDE.md` with the new rules. 22-day average. Cards for oil and DE214030. `fit` and `forecast` for the baselines | Oil scores equal day 2, river baselines equal Week 2 |
| 31 Dec | Training loop. DE214030 networks first, then the oil networks with window and loss | DE214030 is within 0.01 NSE of Week 2. Oil settings written down |
| 3 Jan | Choice rule, range, reasons, what if, alert, report and log | The command works for oil and DE214030. Then commit the agent |
| 4 Jan | Card of DE215050 | Lines changed in the agent counted |
| 5 Jan | Rehearsal of the final run on validation | Report and log read by both of us |
| 6 Jan | Oil test run, after your yes. DE215050 test run, after a second yes | Results saved, once |
| 7 Jan | Demo notebook, notes, limitations | It runs from top to bottom |
| 10 Jan | Report and slides | Every number comes from a saved file |
| 11 Jan | Practice, and time for problems | |

**Number of trainings:** 160 for oil, 40 for each river (4 networks, 2 horizons, 5 seeds). That is 240, as in step 2.5. In the Week 2 rehearsal, one training took 4 to 11 seconds on average, so computing time is not the risk.

**If we are late, cut in this order:**
1. What if
2. Test run of DE215050 (keep its validation run)
3. Demo notebook (the command is already a demo)
4. Repair of broken data (keep the check, and stop if data are broken)
5. QLIKE loss, for the networks and HAR together, to stay fair

**Never cut:** the simple models, the leakage checks, the comparison with Week 2, DE215050 on validation, the rehearsal, the log.

**Not in this version:** LLM, similar periods of the past, other markets, news, intraday prices, trading strategies.

## 11. What the agent cannot do
- **Write its own card.** A person chooses the target, the loss, the order of the models, the alert limit and the "what if". The automatic part starts after the card.
- **Accept any data.** It needs one value per day, a long history and few gaps. Hourly data or several series together would need new code. A file with another format needs a new loader in its card.
- **Prove that it is general.** We test three series of two kinds. DE215050 has the same file format as DE214030, so 0 changed lines there is the easy test. The harder one is oil and rivers with the same code.
- **Invent a model or an input.** It only chooses from the list of the card. If all the models are bad, it still gives the least bad one, so the report always shows the gain over the simplest model.
- **Know the future causes.** It has no weather forecast and no news. On the river, no model forecasts floods 7 days ahead.
- **Promise the range every day.** The goal of 80 % is an average. It will be wrong more often when things change suddenly.
- **Give causes.** The reasons say what the model uses, not why the river or the price moves.
- **Learn from new data.** Everything is fixed after training. It does not notice by itself that the market or the river has changed.
- **Talk.** The explanation uses fixed sentences filled with numbers. There is no LLM, and the decisions follow rules that we wrote.
- **Replace an expert.** It gives no investment advice and no official flood warning.

## 12. Decisions, taken on 2026-12-29
1. **Topic.** Brent volatility, with one general agent. Ask Dr. Bouchemha to confirm both, and the exact deadline.
2. **Dates.** Train 2008-2015, validation 2016-2019, test 2020-01-01 to 2026-09-30.
3. **First baseline.** The average of the last 5 days, called "5-day average". The 22-day average is added to it.
4. **RMSE.** On the variance, with QLIKE as the main score. Volatility only in the text and plots.
5. **Loss.** MSE and QLIKE, for the networks and for HAR, chosen on validation. GARCH is fitted with a loss very close to QLIKE, so this is fairer to the others.
6. **Window and loss.** Chosen separately for each horizon.
7. **Networks and MLP.** Softplus output, target divided by its training mean. For oil only: the rivers keep the Week 2 settings.
8. **GARCH.** The `arch` package (it adds 6 packages).
9. **High risk limit.** 90th percentile of training. The 95th leaves 5 episodes on validation, too few to judge.
10. **Model of the agent.** Replaced on 2026-12-29 by the choice rule of section 7.4: best validation score, but a simpler model is kept if the 95 % interval of the difference contains 0.
11. **General agent.** One card per series, no special case in the agent, files with the prefix `auto_`.
12. **Test periods.** Oil and DE215050: once each, after your explicit yes. DE214030: never again.

**References:** Bollerslev (1986) for GARCH; Corsi (2009) for HAR; Patton (2011), *Volatility forecast comparison using imperfect volatility proxies*, for the scores.
