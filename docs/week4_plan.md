# Week 4 plan: Brent oil volatility, 1 and 5 trading days ahead

**Goal:** use the river pipeline on a financial series: data, baselines, networks, then the agent. We forecast the size of price moves, not their direction. This is a study, not investment advice.

**Question for the report:** do the networks beat HAR and GARCH, two simple models that are hard to beat? "No" is also a good answer.

Counts marked [checked] come from the real file, downloaded on 2026-12-29 (`python src/oil_data.py` for the splits). No volatility of the test period was looked at.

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
- **HAR:** linear regression on three averages of `r²`: last day, last 5 days, last 22 days. It is the "linear regression" of this project. We fit two versions, one that minimises the squared error and one that minimises QLIKE, with all coefficients at 0 or above. For each horizon, we keep the one with the lowest validation QLIKE.
- **GARCH(1,1):** `σ²_{t+1} = ω + α r_t² + β σ²_t` with zero mean, because our target is the raw squared return. Tomorrow's variance depends on today's shock and today's variance. For 5 days, average its forecasts of days 1 to 5.
- **Tool for GARCH:** the `arch` package, checked against our own few lines of the recursion.
- **Floor for every model:** a forecast cannot be below the smallest 22-day variance of the training period. HAR could otherwise give a negative variance, and a forecast very close to zero makes QLIKE explode.

## 5. Networks
- **Models:** RNN, LSTM, GRU and the MLP, 64 hidden units, one model per horizon, 5 seeds.
- **Inputs:** the return (its sign matters: falls and rises may act differently) and its absolute value. Scaling is learned on training only.
- **Output:** a softplus, `ln(1 + eˣ)`, after the last layer, so the variance is always positive. It is added around the river classes, which do not change.
- **Target:** the variance divided by its training mean, one mean per horizon. Values are then around 1, and always positive like the softplus. Forecasts are multiplied back before any score.
- **Same training rules as the river:** Adam 0.001, batch 256, gradient clipping 1.0, at most 200 epochs, patience 15, best validation epoch kept.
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
**Imported without change:** the network classes, the MSE training loop, `predict` and `rmse`.

**Same idea, new code** (the river tools are tied to the river inputs and units):
- The loop observe, act, decide, conclude, explain, and the log of every step.
- Mean of the 15 recurrent networks, with their disagreement.
- Likely range from the 100 past forecasts closest in size. At 1 day it will be very wide.
- The 5 most similar periods of 2008-2015, and what followed.

**What changes:**
- **Market description:** calm, normal or nervous, and volatility rising or falling. It replaces river level and rain.
- **Reasons:** Shapley values on three groups of days: today, the rest of the week, older days. They match the three parts of HAR.
- **What if:** the forecast if the price had fallen 5 % today. It replaces "20 mm more rain".
- **Second opinion:** HAR and GARCH are always shown next to the forecast.
- **Broken data:** a missing or impossible price is removed, not replaced by the last one, because that would look like a calm day. Confidence is lowered.

**High risk alert:**
- **Limit:** 5-day volatility of 3.28 % per day or more, the 90th percentile of the training targets. It is our own limit. It gives 76 days in 23 episodes on validation, counting only the days we can forecast. The river's 99th percentile would give none. [checked]
- **Levels:** *high risk* if the forecast is above the limit, *watch* if only the top of the range is above it.
- **Horizon:** 5 days only. The river did the opposite, but one daily return is too noisy to say if an alert was right.
- **Scores:** high-risk days caught, first days of an episode caught, and false alarms.

## 8. Files
New files only, in `src/`, with the prefix `oil_`. A subfolder would break the imports we use now.
- `oil_config.py`: dates, horizons, window, seeds, folders
- `oil_data.py`: download, gaps, returns, targets, windows, leakage checks
- `oil_evaluate.py`: QLIKE, RMSE, intervals
- `oil_baselines.py`: constant, 5-day average, HAR (two versions), GARCH
- `oil_train.py`: networks, window and loss choice
- `oil_agent.py`: tools and agent
- `oil_final.py`: `val` for the rehearsal, `test` for the single run
- `notebooks/04_oil_demo.ipynb`, results in `results/oil/`, networks in `checkpoints/oil/`

**River protection:** no river file in `src/`, `results/` or `checkpoints/` is edited. The separate checkpoint folder matters: the river agent loads every `*_h1_*` network it finds in `checkpoints/`. At the end, `git diff` must show no change in river code and results.

## 9. Lessons from the river
- **Simple baselines first.** The MLP came late and showed that memory adds little. Here HAR, GARCH and the MLP come before any conclusion.
- **Fair comparison for the agent.** Its small gain came from averaging, so we also compare it with the plain mean of the networks and with the best baseline. With broken data, the plain models get the same simple repair from the start.
- **Fair alerts.** The watch level caught more floods, but with more false alarms. We tune every method on validation to the same number of false alarms, then compare what it catches.
- **Look at the hard days.** The river range held 81 % of the time, but 49 % when the flow rose fast. We report range and errors separately when volatility jumps.
- **Test period used once.** For the river there were two runs, models then agent. Here there is one run for both, refused if results exist.
- **Reports from scripts.** Every number in the report must come from a saved file.

## 10. One week
- **Day 1:** data, target, split, leakage checks. Update `CLAUDE.md` with the oil rules.
- **Day 2:** scores and the baselines on validation.
- **Day 3:** networks and MLP, window and loss chosen on validation, then written down.
- **Day 4:** agent and its alert, on validation.
- **Day 5:** full rehearsal on validation. Then, only after your yes, the single test run.
- **Day 6:** demo notebook, notes and limitations.
- **Day 7:** report, slides, practice, and time for problems.

**If we are late, cut in this order:** broken data test, similar periods, what if, QLIKE loss (for the networks and HAR together, to stay fair). Never cut the baselines, the leakage checks or the rehearsal.

**Not this week:** other markets, news, intraday prices, trading strategies, LLM.

## 11. Decisions, taken on 2026-12-29
1. **Topic.** Brent volatility. Ask Dr. Bouchemha to confirm it as the finance extension.
2. **Dates.** Train 2008-2015, validation 2016-2019, test 2020-01-01 to 2026-09-30.
3. **First baseline.** The average of the last 5 days, called "5-day average".
4. **RMSE.** On the variance, with QLIKE as the main score. Volatility only in the text and plots.
5. **Loss.** MSE and QLIKE, for the networks and for HAR, chosen on validation. GARCH is fitted with a loss very close to QLIKE, so this is fairer to the others.
6. **Window and loss.** Chosen separately for each horizon.
7. **Networks and MLP.** Softplus output, target divided by its training mean.
8. **GARCH.** The `arch` package (it adds 6 packages).
9. **High risk limit.** 90th percentile of training. The 95th leaves 5 episodes on validation, too few to judge.
10. **Model of the agent.** The mean of the networks if it is at least as good as HAR on validation QLIKE, otherwise HAR. Both read at most the same 22 days, so the same tools work. If GARCH is best, show it and say so.

**References:** Bollerslev (1986) for GARCH; Corsi (2009) for HAR; Patton (2011), *Volatility forecast comparison using imperfect volatility proxies*, for the scores.
