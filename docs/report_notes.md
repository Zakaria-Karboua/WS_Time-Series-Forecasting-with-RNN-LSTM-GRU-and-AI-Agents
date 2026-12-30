# Final report notes

Project: Time Series Forecasting with RNN, LSTM, GRU and AI Agents (CAMELS-DE)

Tags: **[verified]** checked in the source; **[ours]** from our notebook; **[from W1]** stated in our Week 1 report, not rechecked; **[to check]**; **[to run]**.

## 1. Week 1 summary
- Report and 14-slide presentation on Waqas & Humphries (2024). Done.
- Verdict: useful map of the field, no numerical comparison, errors in equations and references. [from W1]

## 2. Data and station
- Neukenroth, DE214030, river Haßlach, Bavaria, 143.31 km². [ours]
- No dams: `dams_num` is a recorded `0`, not a blank. No station in the file has a blank, so `fillna(0)` in the notebook changed nothing. [verified, `CAMELS_DE_humaninfluence_attributes.csv`]
- Benchmark test NSE: LSTM 0.956, HBV 0.877. [ours]
- Missing days, 1970-10-01 to 2020-12-31: exactly 0 of 18,355 for discharge, water level, precipitation, temperature, humidity and radiation, in all three splits. [ours, `python src/data.py`, 2026-12-26]
- The raw file has all 18,355 dates in this period, with no duplicates. Water level starts 1963-10-28. [ours]
- Discharge in this period: mean 2.57, median 1.17, min 0.01, max 68.10 m³/s. [ours, 2026-12-26]
- Backup: DE215050 Partenstein, 218.12 km², NSE 0.949. [ours]

## 3. Benchmark facts
- Training 1970-10-01 to 1999-12-31, validation 1965-10-01 to 1970-09-30, test 2000-01-01 to 2020-12-31. [verified, Loritz et al. 2024, section 6]
- LSTM inputs: precipitation mean and std, radiation, min and max temperature, static attributes; target specific discharge; no past discharge. [verified, section 6.1]
- Our test period matches theirs; our training period is shorter. Note our target is volume discharge (m³/s) so far.

## 4. Corrections to carry into the final report
- Do not list the benchmark LSTM/HBV as forecasting baselines (Week 1 table, section 6; slides 12–13).
- Gradient bound: γ‖W‖ < 1 guarantees vanishing. γ‖W‖ > 1 only *allows* explosion, because it is an upper bound (report section 2, slide 4).
- Station was picked using its test-period benchmark score: state this as a selection bias.
- "No gaps" is confirmed by an exact count: 0 missing days (section 2). [ours]
- Kratzert et al. 2018 used 241 catchments of the US CAMELS set. [verified] Confirm that ref [107] in Waqas is that paper. [to check]
- Other errors found in Waqas (Eqs. 4, 6–9, 16, 20, 26; Table 1 refs). [from W1]

## 5. Methods (Week 2)
- Windows for length 30, horizon 1, 6 inputs, assigned by target date: train 7,002, validation 3,652, test 7,671. No window was skipped for missing values. [ours, `python src/data.py`, 2026-12-26]
- Train has 7,032 days but 7,002 windows: the first 30 days have no full 30-day history before them. [ours]
- Metrics in `src/evaluate.py`: NSE, KGE (2009 version) and RMSE, all in m³/s. Hand-checked example (every forecast 1 too high for y = 1, 2, 3, 4): NSE 0.2, KGE 0.6, RMSE 1. [ours]
- Baselines in `src/baselines.py`, 30-day window, horizons 1 and 7, all scored on the same 3,652 validation dates. [ours]
  - Persistence: discharge on day t. Equal to the raw file h days earlier on every validation date.
  - Climatology: mean of the same calendar day, 1970-10-01 to 1989-12-31 only. 29 February has only 5 training values, so it uses the average of the 28 February and 1 March means.
  - Linear regression: 30 days × 6 inputs = 180 inputs, one model per horizon, fitted on 7,002 (h = 1) and 6,996 (h = 7) training windows.
- **Setting fixed for the networks (step 2.5): 7-day window, without water level.** Chosen on validation with a rule written before the runs: highest NSE averaged over the 3 networks, 2 horizons and 5 seeds; a simpler setting wins if it is within the seed noise. [ours, 2026-12-28]
- Linear regression was given the same 8 settings. Its best is 7 days with water level.
- RNN, LSTM and GRU in `src/models.py` and `src/train.py`: one class, same settings for all. 1 layer, hidden size 64, Adam 0.001, batch 256, MSE loss on scaled discharge, gradient clipping at 1.0, one model per horizon. [ours]
  - Early stopping: at most 200 epochs, stop after 15 epochs without a better validation loss, keep the best epoch.
  - Checks: each network memorised 32 training windows; a window does not change when all data after day t are altered; same validation dates as the baselines; a second run gave the same learning curves. [ours, 2026-12-28]

## 6. Results

### Validation scores, 1990-01-01 to 1999-12-31 (not test scores)
[ours, `python src/baselines.py`, 2026-12-27]

| Model | h | NSE | KGE | RMSE (m³/s) |
|---|---|---|---|---|
| Persistence | 1 | 0.765 | 0.882 | 2.011 |
| Persistence | 7 | -0.209 | 0.395 | 4.558 |
| Climatology | 1 | 0.073 | 0.107 | 3.990 |
| Climatology | 7 | 0.073 | 0.107 | 3.990 |
| Linear regression | 1 | 0.867 | 0.924 | 1.514 |
| Linear regression | 7 | 0.235 | 0.296 | 3.625 |

- Linear regression has the best NSE and RMSE at both horizons. At h = 7, persistence has the best KGE (0.395) but a negative NSE.
- Linear regression gives some negative discharges: 407 of 3,652 days at h = 1 (lowest -1.33 m³/s) and 277 at h = 7 (lowest -2.23). They are not clipped.

#### Neural networks, validation, 5 seeds (mean ± standard deviation)
[ours, `python src/train.py` for seeds 0 to 4, then `python src/summarise.py`, 2026-12-28]

| Model | h | NSE | KGE | RMSE (m³/s) |
|---|---|---|---|---|
| RNN | 1 | 0.937 ± 0.002 | 0.945 ± 0.005 | 1.042 ± 0.018 |
| LSTM | 1 | 0.935 ± 0.004 | 0.943 ± 0.008 | 1.059 ± 0.036 |
| GRU | 1 | 0.939 ± 0.002 | 0.959 ± 0.008 | 1.025 ± 0.016 |
| RNN | 7 | 0.273 ± 0.006 | 0.323 ± 0.027 | 3.533 ± 0.014 |
| LSTM | 7 | 0.269 ± 0.003 | 0.294 ± 0.010 | 3.544 ± 0.007 |
| GRU | 7 | 0.267 ± 0.003 | 0.307 ± 0.018 | 3.549 ± 0.007 |

- All 30 runs beat linear regression in NSE and RMSE (0.867 at h = 1, 0.235 at h = 7).
- GRU is slightly ahead at h = 1 and RNN at h = 7, but the mean NSE gaps are at most 0.004 and 0.006. With 5 seeds this is not a clear ranking.
- At h = 7 the best epoch comes early (4 to 10 for LSTM and GRU, 10 to 36 for RNN); after that the training loss keeps falling, while the validation loss rises for LSTM and GRU (overfitting) and stays roughly flat for RNN. See `results/learning_curves.png`.
- Seeds measure training randomness only, not the uncertainty from having one station and one validation period.

#### Neural networks, validation, ONE seed (seed 0, step 2.3)
[ours, `python src/train.py`, 2026-12-28, RTX 4050 laptop GPU]

| Model | h | NSE | KGE | RMSE (m³/s) | Best epoch | Time (s) | Params |
|---|---|---|---|---|---|---|---|
| RNN | 1 | 0.939 | 0.951 | 1.022 | 98 | 9.0 | 4,673 |
| LSTM | 1 | 0.939 | 0.951 | 1.027 | 59 | 5.0 | 18,497 |
| GRU | 1 | 0.942 | 0.956 | 0.998 | 69 | 5.9 | 13,889 |
| RNN | 7 | 0.282 | 0.370 | 3.511 | 36 | 3.4 | 4,673 |
| LSTM | 7 | 0.269 | 0.294 | 3.544 | 8 | 1.7 | 18,497 |
| GRU | 7 | 0.266 | 0.318 | 3.552 | 5 | 1.4 | 13,889 |

- All three beat linear regression in NSE and RMSE at both horizons. Do not rank the three networks from this one seed: see the 5-seed table above.
- Early stopping used these same validation dates, so the network scores are slightly optimistic compared with the baselines.
- Largest validation flood (52.8 m³/s, 1995-01-30): forecasts of 39.5 to 44.1 at h = 1 and only 7.8 to 9.8 at h = 7.
- Small negative forecasts remain (lowest -0.47 m³/s at h = 1, -0.85 at h = 7). They are not clipped.

#### Window length and water level, validation (step 2.5)
[ours, `python src/tune.py` for seeds 0 to 4, then `python src/summarise_tuning.py`, 2026-12-28; 240 trainings, 0 failed]

NSE averaged over RNN, LSTM, GRU and 5 seeds; linear regression alone for comparison.

| Window | Water level | Networks h=1 | Networks h=7 | Networks mean | Seed std | Linear h=1 | Linear h=7 |
|---|---|---|---|---|---|---|---|
| **7** | **without** | **0.9314** | **0.2801** | **0.6058** | **0.0009** | 0.863 | 0.233 |
| 30 | without | 0.9369 | 0.2731 | 0.6050 | 0.0017 | 0.863 | 0.223 |
| 90 | without | 0.9383 | 0.2710 | 0.6046 | 0.0009 | 0.859 | 0.180 |
| 365 | without | 0.9375 | 0.2710 | 0.6042 | 0.0019 | 0.825 | -0.078 |
| 30 | with | 0.9368 | 0.2698 | 0.6033 | 0.0019 | 0.867 | 0.235 |
| 365 | with | 0.9376 | 0.2685 | 0.6030 | 0.0014 | 0.816 | -0.192 |
| 90 | with | 0.9366 | 0.2688 | 0.6027 | 0.0011 | 0.860 | 0.165 |
| 7 | with | 0.9285 | 0.2747 | 0.6016 | 0.0008 | 0.867 | 0.252 |

Chosen setting, per network (mean ± standard deviation over 5 seeds):

| Model | h | NSE | KGE | RMSE (m³/s) |
|---|---|---|---|---|
| RNN | 1 | 0.930 ± 0.002 | 0.947 ± 0.006 | 1.094 ± 0.014 |
| LSTM | 1 | 0.930 ± 0.002 | 0.947 ± 0.007 | 1.098 ± 0.017 |
| GRU | 1 | 0.934 ± 0.001 | 0.956 ± 0.009 | 1.064 ± 0.009 |
| RNN | 7 | 0.280 ± 0.004 | 0.326 ± 0.009 | 3.516 ± 0.010 |
| LSTM | 7 | 0.281 ± 0.001 | 0.327 ± 0.007 | 3.514 ± 0.003 |
| GRU | 7 | 0.279 ± 0.003 | 0.337 ± 0.008 | 3.521 ± 0.008 |

- All 8 settings are close: the mean NSE goes from 0.6016 to 0.6058. The gap between 7 and 30 days without water level (0.0008) is within the seed noise.
- The horizons disagree: 7 days is best at h = 7, but at h = 1 windows of 30 days or more are about 0.006 better.
- LSTM and GRU gain almost nothing from 90 or 365 days, so long memory does not help here.
- Longer windows have slightly fewer training windows (6,667 for 365 days against 7,002 for 30 days, h = 1). The 3,652 validation dates are the same for all.
- Validation is now predicted in batches of 256 to fit in GPU memory; this changed NSE by less than 0.00002.

#### Rehearsal of the final run, validation (step 2.6)
[ours, `python src/final_test.py val`, 2026-12-28]

- The 30 networks give exactly the NSE of step 2.5, and the baselines are unchanged. Linear regression uses its best setting (7 days, with water level): NSE 0.867 at h = 1 and 0.252 at h = 7.
- Peaks are the highest day of each year. Peak bias keeps the sign, peak error ignores it. Both are reported because the signed errors cancel: GRU at h = 1 has a small bias but misses single peaks by up to 42 %. Decided before any test score.

### Test scores, 2000 to 2020 (final run, done once)
[ours, `python src/final_test.py test`, 2026-12-28, commit `1644f62`; 7,671 days, networks: mean ± standard deviation over 5 seeds]

| Model | h | NSE | KGE | RMSE (m³/s) | Peak bias % | Peak error % | Time (s) | Params |
|---|---|---|---|---|---|---|---|---|
| Persistence | 1 | 0.819 | 0.909 | 1.617 | -35.2 | 35.2 | - | - |
| Climatology | 1 | 0.133 | 0.190 | 3.538 | -82.7 | 82.7 | - | - |
| Linear regression | 1 | 0.901 | 0.938 | 1.198 | -22.1 | 22.3 | - | 43 |
| RNN | 1 | 0.940 ± 0.003 | 0.960 ± 0.005 | 0.927 ± 0.022 | -8.1 ± 1.2 | 14.0 ± 1.2 | 7.3 | 4,609 |
| LSTM | 1 | 0.943 ± 0.002 | 0.958 ± 0.005 | 0.906 ± 0.013 | -6.4 ± 1.2 | 15.2 ± 0.5 | 5.3 | 18,241 |
| GRU | 1 | 0.945 ± 0.001 | 0.967 ± 0.004 | 0.893 ± 0.009 | -3.9 ± 1.4 | 14.9 ± 0.3 | 6.1 | 13,697 |
| Persistence | 7 | -0.135 | 0.432 | 4.048 | -78.5 | 78.5 | - | - |
| Climatology | 7 | 0.133 | 0.190 | 3.538 | -82.7 | 82.7 | - | - |
| Linear regression | 7 | 0.288 | 0.367 | 3.206 | -81.0 | 81.0 | - | 43 |
| RNN | 7 | 0.301 ± 0.007 | 0.384 ± 0.015 | 3.176 ± 0.017 | -79.9 ± 0.8 | 79.9 ± 0.8 | 3.7 | 4,609 |
| LSTM | 7 | 0.313 ± 0.007 | 0.395 ± 0.009 | 3.149 ± 0.015 | -79.6 ± 0.8 | 79.6 ± 0.8 | 3.0 | 18,241 |
| GRU | 7 | 0.310 ± 0.005 | 0.404 ± 0.007 | 3.157 ± 0.011 | -79.9 ± 0.6 | 79.9 ± 0.6 | 3.1 | 13,697 |

- h = 1: all three networks beat linear regression. GRU has the best mean (NSE 0.945), but the gaps between networks are not clear when whole years are resampled.
- h = 7: small gain over linear regression (NSE 0.301 to 0.313 against 0.288). Persistence still has the best KGE (0.432) with a negative NSE.
- NSE gain over linear regression, 95 % interval from resampling whole test years (5,000 draws): h = 1, RNN 0.028 to 0.051, LSTM 0.030 to 0.056, GRU 0.030 to 0.059; h = 7, RNN -0.003 to 0.032 (not clear), LSTM 0.010 to 0.042, GRU 0.005 to 0.041. [ours, `python src/report_checks.py`, seed 0]
- Between the networks, the same intervals contain zero, except LSTM against RNN at h = 7: 0.002 to 0.021. This gain is small (0.012) and it is one of six pairs compared.
- Yearly peaks: missed by 14 to 15 % at h = 1 and by about 80 % at h = 7. No model forecasts floods 7 days ahead.
- Largest flood (54.0 m³/s, 2002-01-28), mean of 5 seeds: 53.9 (RNN), 49.5 (LSTM), 54.7 (GRU) at h = 1; 7.0 to 7.7 at h = 7. The day before was already 46.2 m³/s, and that sharp rise was missed at h = 1: 23.3 (RNN), 23.3 (LSTM), 25.4 (GRU).
- NSE is higher than on validation for every model, persistence included, so the test period is easier to forecast; it does not mean the networks improved.
- Negative forecasts remain and are not clipped (h = 1: 6 to 306 days per network run, 664 for linear regression).
- Checks: scores recomputed from the saved forecasts; observations and persistence equal to the raw file; all 7,671 dates present.
- Figures and table: `notebooks/02_results.ipynb`.

## 7. AI agent (Week 3)
- Decision: option A, an agent in pure Python that uses our trained networks, compared with the plain model call. An LLM forecasting by itself (option B, free API) is extra work for the end. To confirm with Dr. Bouchemha. [ours, 2026-12-29]
- `src/tools.py`: data check, river state, forecast (mean of the 15 networks), simple forecasts, likely range, reasons (Shapley values, see below), similar weeks of 1970-1989, what if 20 mm more rain fell.
- `src/agent.py`: observe, act, decide if the day needs a closer look, set alert and confidence, explain, log every step in `results/agent/logs/`.
- The agent does not switch between networks: on validation no network was best in every river state.
- No future data: with all values after "today" replaced by 999, 8 of 8 reports were unchanged. The likely range uses only past forecasts whose result was already known.
- Broken data (missing, negative or impossible values): it repairs them (average for rain, last good value for the rest), says so, gives low confidence and no range. If the flow is broken all week, it uses the usual flow of the date. The repair rules were chosen on validation; the first version dropped the networks and was worse.

Agent on validation, rules tuned on 1991-1994 and checked on 1995-1999 (1990 has too few past forecasts for a range). Not the benchmark. [ours, check script run on every day, 2026-12-29]

| Check, h = 1 | 1991-1994 | 1995-1999 |
|---|---|---|
| Observation inside the likely range (goal 80 %) | 80 % | 81 % |
| The same, on days when the networks disagree | 78 % | 77 % |
| RMSE when confidence is high (m³/s) | 0.50 | 0.56 |
| RMSE when confidence is medium (m³/s) | 1.66 | 2.92 |
| Flood days (18.5 m³/s or more) with a warning or a watch | 16 of 17 | 26 of 29 |
| Warnings that were right | 15 of 15 | 23 of 26 |
| Persistence rule: floods caught / warnings given | 10 / 17 | 20 / 29 |

- h = 7: the range holds 77 % and 80 % of the time, but the forecast itself passes the flood limit on 0 of 43 flood days, and the top of the range on 4 of 43, with 48 false alarms, so the agent gives none and never claims high confidence. These two limits were set by looking at all of 1991-1999, so they have no separate check.
- 18.5 m³/s is the 99th percentile of 1970-1989, our own limit, not an official alert level.
- Known weakness: on 1998-09-14 (76 mm of rain in 3 days) it forecast 29.3 with a range of 23.2 to 36.6; 51.1 m³/s was observed. The warning was given, the size was too low.

### Are the agent's reasons true? (step 3.3)
[ours, `python src/explain.py`, validation 1990-1999, 2026-12-29]

- Method: Shapley values. Start from an average week, add the 5 real inputs in all 120 orders, and average what each one changes. The reasons add up exactly to the forecast minus the forecast for an average week.
- This replaced a first version (remove one input at a time): its reasons did not add up, with a typical gap of 10 % at h = 1 and 35 % at h = 7. [ours, separate check script]

| Input | NSE lost when shuffled, h=1 | Average reason, h=1 (m³/s) | Daily agreement, h=1 | NSE lost, h=7 | Average reason, h=7 (m³/s) | Daily agreement, h=7 |
|---|---|---|---|---|---|---|
| River's own flow | 1.645 | 2.347 | 0.94 | 0.275 | 1.404 | 0.93 |
| Rain | 0.168 | 0.354 | 0.92 | 0.041 | 0.462 | 0.86 |
| Temperature | 0.022 | 0.129 | 0.88 | 0.071 | 0.639 | 0.90 |
| Sunlight | 0.010 | 0.070 | 0.87 | 0.020 | 0.268 | 0.75 |
| Air humidity | 0.001 | 0.035 | 0.85 | 0.019 | 0.276 | 0.85 |

- Permutation importance (NSE lost, 10 shuffles) and the agent's reasons give the same order at h = 1, and the same first three at h = 7.
- Daily agreement: correlation between the agent's reason and a second measure that uses other real weeks instead of the average week. The main reason has the same sign in both on 92 % (h = 1) and 97 % (h = 7) of days.
- Reality check: when the agent says rain adds 1 m³/s or more, the river really rose on 90 % of 213 days at h = 1 (29 % on all days), and on 59 % of 157 days at h = 7 (40 % on all days).
- Limit: these checks show that the reasons describe what the networks use. They do not prove a physical cause. Inputs are also linked to each other (rain and humidity).

### Benchmark, rehearsal on validation (step 3.4)
[ours, `python src/benchmark.py val`, target days 1991-01-08 to 1999-12-31, 3,280 days, 2026-12-29]

- Rules fixed before the test: every day is used; "GRU, plain call" is the mean result of the 5 GRUs, each used alone, without any data check; broken data use 200 random days (seed 0), 1 day ahead.

| Method | h | NSE | KGE | RMSE (m³/s) |
|---|---|---|---|---|
| Agent | 1 | 0.934 | 0.952 | 1.070 |
| GRU, plain call | 1 | 0.933 | 0.955 | 1.078 |
| Persistence | 1 | 0.759 | 0.879 | 2.051 |
| Agent | 7 | 0.282 | 0.325 | 3.538 |
| GRU, plain call | 7 | 0.272 | 0.332 | 3.562 |
| Persistence | 7 | -0.218 | 0.398 | 4.608 |

| Flood days, h = 1 (43 in total) | Caught | False alarms |
|---|---|---|
| Agent, warning | 36 | 3 |
| Agent, warning or watch | 40 | 19 |
| GRU, plain call | 36.8 | 3.4 |
| Persistence | 28 | 15 |

| Broken data, h = 1 | Agent RMSE | GRU, plain call |
|---|---|---|
| Rain missing today | 2.742 | no answer |
| Flow missing today | 2.447 | no answer |
| Flow sensor at -5 | 2.447 | 8.184 |
| Temperature sensor at 99 | 1.631 | 6.558 |
| Flow missing all week | 4.338 | no answer |

- On normal days the agent is not clearly more accurate than the plain GRU: its small gain comes from averaging 15 networks. What it adds is the range, the confidence, the watch level, the explanation and the handling of broken data.
- The likely range holds 80.6 % (h = 1) and 78.7 % (h = 7) of the time. Time: 19 ms per forecast against 1 ms.
- These years were also used to build the agent, so the test period below is the fair comparison.

### Benchmark on the test period, 2000 to 2020 (done once)
[ours, `python src/benchmark.py test`, 7,671 days, 2026-12-29; same code and rules as the rehearsal]

| Method | h | NSE | KGE | RMSE (m³/s) |
|---|---|---|---|---|
| Agent | 1 | 0.947 | 0.969 | 0.871 |
| GRU, plain call | 1 | 0.945 | 0.967 | 0.893 |
| Persistence | 1 | 0.819 | 0.909 | 1.617 |
| Agent | 7 | 0.318 | 0.395 | 3.138 |
| GRU, plain call | 7 | 0.310 | 0.404 | 3.157 |
| Persistence | 7 | -0.135 | 0.432 | 4.048 |

| Flood days, h = 1 | Caught, of 72 | False alarms | First days of a flood caught, of 32 |
|---|---|---|---|
| Agent, warning | 53 | 13 | 15 |
| Agent, warning or watch | 68 | 61 | 28 |
| GRU, plain call (mean of 5) | 55.6 | 15 | 18 |
| Persistence | 40 | 32 | 0, by definition |

The plain GRU has no repair at all. Section 8c compares with a simple repair, which is about as good as the agent.

| Broken data, h = 1 (200 random days) | Agent RMSE | GRU, plain call |
|---|---|---|
| Rain missing today | 0.830 | no answer |
| Flow missing today | 1.514 | no answer |
| Flow sensor at -5 | 1.514 | 7.468 |
| Temperature sensor at 99 | 0.507 | 6.377 |
| Flow missing all week | 2.552 | no answer |

- Accuracy: the gain over the plain GRU is small but steady: better in 17 of 21 years at both horizons; NSE gain, 95 % interval from resampling years, 0.0005 to 0.0053 (h = 1) and 0.004 to 0.012 (h = 7). [intervals and first flood days: `python src/report_checks.py`]
- This gain comes from averaging networks, not from the agent's decisions: the plain average of the 5 GRUs already gives 0.947 at h = 1 and 0.314 at h = 7.
- Likely range (goal 80 %): 81.5 % (h = 1) and 80.4 % (h = 7). RMSE is 0.54 with high confidence and 1.75 with medium confidence at h = 1.
- Warnings alone catch slightly fewer floods than the plain GRU (53 against 55.6). The watch level adds 15 flood days for 48 more false alarms.
- 4 of 72 flood days had no alert: 2000-01-31, 2002-02-26, 2005-02-12 and 2015-01-10. All four had medium confidence.
- Largest flood, 2002-01-28 (54.0 m³/s): forecast 52.7, range 42.8 to 70.1, WARNING.
- Time: 32 ms per forecast against 2 ms.

## 8. Extra checks (validation only)
[ours, `python src/extra_checks.py`, 1990-1999, 5 seeds, 2026-12-29. No test data used, no setting changed.]

### a and b. MLP, and MLP with perfect weather
MLP: one hidden layer of 64 units, same inputs, same training days, same early stopping as the networks. RMSE in m³/s, mean ± standard deviation.

| Model | Days | NSE, h=1 | RMSE, h=1 | NSE, h=7 | RMSE, h=7 |
|---|---|---|---|---|---|
| Linear regression | 7 | 0.867 | 1.509 | 0.252 | 3.585 |
| RNN | 7 | 0.930 ± 0.002 | 1.094 ± 0.014 | 0.280 ± 0.004 | 3.516 ± 0.010 |
| LSTM | 7 | 0.930 ± 0.002 | 1.098 ± 0.017 | 0.281 ± 0.001 | 3.514 ± 0.003 |
| GRU | 7 | 0.934 ± 0.001 | 1.064 ± 0.009 | 0.279 ± 0.003 | 3.521 ± 0.008 |
| MLP | 1 | 0.918 ± 0.001 | 1.184 ± 0.009 | 0.265 ± 0.000 | 3.554 ± 0.001 |
| MLP | 3 | 0.924 ± 0.001 | 1.140 ± 0.010 | 0.275 ± 0.001 | 3.528 ± 0.002 |
| MLP | 7 | 0.920 ± 0.001 | 1.170 ± 0.005 | 0.270 ± 0.003 | 3.542 ± 0.008 |
| *MLP + perfect weather, upper bound, not a real forecast* | 1 | 0.924 ± 0.001 | 1.141 ± 0.007 | 0.800 ± 0.004 | 1.854 ± 0.017 |
| *MLP + perfect weather, upper bound, not a real forecast* | 3 | 0.936 ± 0.003 | 1.046 ± 0.025 | 0.810 ± 0.004 | 1.804 ± 0.019 |
| *MLP + perfect weather, upper bound, not a real forecast* | 7 | 0.932 ± 0.002 | 1.081 ± 0.012 | 0.819 ± 0.004 | 1.764 ± 0.020 |

- The best simple MLP (3 days) is close to the networks: NSE 0.924 against 0.930 to 0.934 at h = 1, and 0.275 against 0.279 to 0.281 at h = 7.
- So most of the gain over linear regression comes from being non-linear. Memory adds a small part: RMSE 7 % lower for the GRU than for the MLP at h = 1, and less than 1 % at h = 7.
- Perfect weather adds the observed rain, temperature, humidity and radiation of days t+1 to t+h. At h = 7, NSE goes from about 0.27 to 0.80-0.82 and RMSE is halved. At h = 1 it helps little (0.924 to 0.936 with 3 days).
- The limit at 7 days is therefore mainly the unknown weather, not the type of network. This is an upper bound: a real weather forecast has errors, so the real gain would be smaller.

### c. Broken data, 1 day ahead, all 3,652 days and 50 flood days
"GRU + last good value" replaces the broken value by the last good one. GRU lines are the mean of the 5 GRUs. A flood is caught when the forecast is 18.5 m³/s or more. RMSE in m³/s.

| Data | Method | Answers % | RMSE, all days | RMSE, flood days | Floods caught, of 50 | False alarms |
|---|---|---|---|---|---|---|
| good | Agent | 100 | 1.05 | 7.50 | 39.0 | 6.0 |
| good | GRU, plain call | 100 | 1.06 | 7.42 | 39.8 | 6.2 |
| rain missing today | Agent | 100 | 1.75 | 13.37 | 20.0 | 4.0 |
| rain missing today | GRU, plain call | 0 | - | - | - | - |
| rain missing today | GRU + last good value | 100 | 1.98 | 14.28 | 32.6 | 14.2 |
| flow missing today | Agent | 100 | 2.21 | 14.49 | 20.0 | 22.0 |
| flow missing today | GRU, plain call | 0 | - | - | - | - |
| flow missing today | GRU + last good value | 100 | 2.17 | 14.02 | 21.2 | 19.6 |
| flow sensor at -5 | Agent | 100 | 2.21 | 14.49 | 20.0 | 22.0 |
| flow sensor at -5 | GRU, plain call | 100 | 8.86 | 33.48 | 0.0 | 0.0 |
| flow sensor at -5 | GRU + last good value | 100 | 2.17 | 14.02 | 21.2 | 19.6 |
| temperature sensor at 99 | Agent | 100 | 1.12 | 8.05 | 38.0 | 8.0 |
| temperature sensor at 99 | GRU, plain call | 100 | 6.42 | 13.51 | 45.8 | 189.6 |
| temperature sensor at 99 | GRU + last good value | 100 | 1.14 | 8.07 | 38.8 | 8.4 |
| flow missing all week | Agent | 100 | 3.99 | 25.45 | 0.0 | 0.0 |
| flow missing all week | GRU, plain call | 0 | - | - | - | - |
| flow missing all week | GRU + last good value | 100 | 4.07 | 20.55 | 8.6 | 42.8 |

- The very simple repair is about as good as the agent. The large advantage in section 7 is over a GRU with no repair at all, so it should not be presented as a strength of the agent's reasoning.
- Rain missing: the agent has a lower RMSE (1.75 against 1.98) but catches fewer floods (20 against 32.6), with fewer false alarms (4 against 14.2).
- Flow missing all week: the agent uses the usual flow of the date and catches no flood. The simple repair catches 8.6 of 50, with 42.8 false alarms.
- The agent was not changed after seeing this, because its test benchmark is already done.

### d. Likely range when the flow rises fast (1991-1999, goal 80 % inside)

| Days | h | Count | Inside % | Above % |
|---|---|---|---|---|
| All days | 1 | 3,280 | 80.6 | 10.2 |
| Flow rises over 5 m³/s from today to the target day | 1 | 37 | 48.6 | 51.4 |
| Flow already rose over 5 m³/s since yesterday | 1 | 37 | 83.8 | 13.5 |
| All days | 7 | 3,280 | 78.7 | 11.6 |
| Flow rises over 5 m³/s from today to the target day | 7 | 156 | 23.1 | 76.9 |
| Flow already rose over 5 m³/s since yesterday | 7 | 39 | 79.5 | 12.8 |

- The 80 % is true on average, not on the days that matter most. When the flow is about to rise fast, the range holds about half the time at h = 1 and a quarter of the time at h = 7, and every miss is too low.
- These days are chosen by their result, so some loss is expected for any method. When the rise has already started, the range works normally.

## 9. Demo notebook (step 3.5)
[ours, `notebooks/03_agent_demo.ipynb`, 1990-1999 only, one day ahead, 2026-12-29. The table reads the validation files in `results/agent/`.]

| Part | Today | Forecast | Likely range | Observed next day | Message |
|---|---|---|---|---|---|
| Calm day | 1994-07-20 | 0.13 | 0.11 to 0.18 | 0.19 | High confidence, very small miss |
| Good warning | 1994-04-12 | 24.2 | 14.5 to 33.4 | 32.2 | Flow was 6.7 today, flood limit 18.5 |
| Failure | 1998-09-14 | 29.3 | 23.2 to 36.6 | 51.1 | Warning correct, size far too low |
| Broken data | 1994-04-12, flow removed | 20.3 | none | 32.2 | Repaired, low confidence, warning kept |

Flows in m³/s.

- The good warning is one of the best cases, not a typical one: of 15 flood starts in 1991-1999, 10 had a warning and 5 had both a warning and a range that held. [`python src/report_checks.py`]
- New weakness found while preparing the demo: with very heavy rain, more rain no longer raises the forecast (1994-04-12: 72 mm, then 20 mm more gives 23.7 instead of 24.2). The training years have one day with 60 mm or more. [scratch check, 3,652 validation days: 20 mm more lowers the forecast on 11 days]

## 10. Extension (Week 4)
- Decided on 2026-12-29: finance, Brent oil volatility 1 and 5 trading days ahead. Plan: `docs/week4_plan.md`.

### Day 1: data, target and split
[ours, `python src/oil_data.py`, 2026-12-29. Counts only: no volatility of the test period was printed.]

Source: U.S. Energy Information Administration, Europe Brent Spot Price FOB, file released on 2026-12-23, downloaded on 2026-12-29. `data/brent.csv` stops at 2026-09-30, SHA-256 `e9aff56c70d3c9aa07899e6de42ecac7c77e3f0650cd0d1295ed6427fabe39da`.

| | Train | Validation | Test |
|---|---|---|---|
| Period | 2008-2015 | 2016-2019 | 2020-01-01 to 2026-09-30 |
| Prices | 2,014 | 1,020 | 1,707 |
| Empty weekdays, removed | 74 | 23 | 54 |
| Returns | 2,014 | 1,020 | 1,707 |
| Windows, 1 day ahead | 1,992 | 998 | 1,685 |
| Windows, 5 days ahead | 1,988 | 994 | 1,681 |

- No return is in two splits, and each split gives the same windows when all other returns are erased.
- Changing all prices after day t changes 0 of 4,675 input windows, and all 4,675 targets.
- One 5-day target by hand (2012-03-01): 1.268961 %², the same as the code. Volatility 1.126 % per day.
- FRED has the same 9,157 prices, but its terms forbid machine learning, so we use EIA. [scratch comparison of the two files]

### Day 2: baselines on validation
[ours, `python src/oil_baselines.py`, 2026-12-29. Fitted on 2008-2015, scored on 2016-2019. Prices after 2019 are removed first. Files: `results/oil/baseline_*_val_h1.csv` and `_h5.csv`.]

QLIKE and RMSE: lower is better. Gain: QLIKE of HAR minus QLIKE of the model, positive if the model is better. Interval from 10,000 draws of the 16 quarters. The year columns are QLIKE.

**1 day ahead, 998 days**

| Model | QLIKE | RMSE, %² | Gain over HAR, 95 % interval | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|---|---|---|
| Constant | 2.495 | 9.21 | -0.088 (-0.176 to -0.018) | 3.152 | 2.121 | 2.324 | 2.439 |
| 5-day average | 2.876 | 9.56 | -0.469 (-0.662 to -0.297) | 3.456 | 2.444 | 2.788 | 2.866 |
| HAR, squared error | 2.413 | 9.07 | -0.005 (-0.020 to +0.008) | 3.054 | 2.019 | 2.193 | 2.436 |
| HAR, QLIKE | 2.407 | 9.06 | reference | 3.047 | 2.026 | 2.203 | 2.406 |
| GARCH | 2.401 | 8.99 | +0.006 (-0.011 to +0.025) | 3.015 | 2.004 | 2.214 | 2.421 |

**5 days ahead, 994 days**

| Model | QLIKE | RMSE, %² | Gain over HAR, 95 % interval | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|---|---|---|
| Constant | 2.495 | 4.87 | -0.087 (-0.173 to -0.019) | 3.139 | 2.121 | 2.334 | 2.438 |
| 5-day average | 2.881 | 5.62 | -0.473 (-0.662 to -0.317) | 3.533 | 2.421 | 2.642 | 2.982 |
| HAR, squared error | 2.410 | 4.54 | -0.002 (-0.013 to +0.012) | 3.041 | 2.018 | 2.207 | 2.423 |
| HAR, QLIKE | 2.408 | 4.57 | reference | 3.046 | 2.022 | 2.207 | 2.408 |
| GARCH | 2.407 | 4.50 | +0.000 (-0.018 to +0.021) | 3.020 | 2.000 | 2.220 | 2.439 |

| Fitted parameters | Constant | Last day | Last 5 days | Last 22 days |
|---|---|---|---|---|
| HAR, squared error, h = 1 | 0.793 | 0.037 | -0.233 | 1.034 |
| HAR, QLIKE, h = 1 | 0.302 | 0.000 | 0.004 | 0.982 |
| HAR, squared error, h = 5 | 0.888 | 0.005 | -0.203 | 1.015 |
| HAR, QLIKE, h = 5 | 0.343 | 0.000 | 0.000 | 0.973 |

- GARCH: omega 0.00939, alpha 0.04965, beta 0.95002, alpha + beta 0.99967. Constant: 4.77 %² (h = 1) and 4.78 %² (h = 5).
- HAR kept: the QLIKE version at both horizons, but its gap with the other version (0.005 and 0.002) is not clear.
- No clear difference between GARCH and HAR: both intervals contain 0. HAR clearly beats the constant and the 5-day average, and so does GARCH (over the constant: +0.094, interval +0.028 to +0.179 at h = 1; +0.088, +0.023 to +0.170 at h = 5). [GARCH intervals: scratch run of `gain_interval` on the saved forecasts]
- The 5-day average is worse than the constant. Five returns are too few: with normal returns, an average of 5 days costs about 0.45 of QLIKE from noise alone, an average of 22 days about 0.05. [scratch calculation]
- HAR uses almost only the 22-day average. One squared return is too noisy to have a weight of its own.
- RMSE hardly separates the models at 1 day (8.99 to 9.56). One day, forecast on 2019-09-13 (target day 2019-09-16), gives about 16 % of the squared error of HAR, and five days give 41 %. [scratch check on the saved forecasts]
- Floor: 0.274 %² (0.52 % per day). Only the 5-day average hits it, on 9 days at each horizon.
- Checks: our GARCH equals arch (largest relative difference 9e-16 on 3,034 days). Changing all returns after day t changes 0 of 29,860 forecasts. Changing all returns after 2015 does not change any fitted parameter. All models have the same days.
- The first variance of GARCH comes from arch, which uses the first 75 training returns. It is a fitted value, like omega, alpha and beta.
- The HAR version was chosen on the same years as this table, so its score is slightly optimistic. With only 16 quarters, the intervals are approximate.

### 30 December step: 22-day average, cards, fit and forecast
[ours, `python src/oil_baselines.py` and `python src/auto_checks.py`, 2026-12-29. Validation only.]

**22-day average**, added to the oil baselines. Same columns as the tables of day 2.

| h | QLIKE | RMSE, %² | Gain over HAR, 95 % interval | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|---|---|---|
| 1 | 2.425 | 9.06 | -0.018 (-0.030 to -0.008) | 3.056 | 2.052 | 2.224 | 2.420 |
| 5 | 2.426 | 4.58 | -0.018 (-0.032 to -0.007) | 3.056 | 2.048 | 2.228 | 2.422 |

- Fitting HAR adds a small but clear gain over this average, at both horizons, even though HAR puts almost all its weight on it. HAR was fitted with QLIKE and its version was chosen on these years, so the gain is slightly optimistic.
- This does not decide the model of the agent: its rule compares with the best model, not with HAR.
- All the other saved scores and forecasts are identical, digit for digit. With the new model, changing all returns after day t changes 0 of 35,832 forecasts. The average never goes below the floor.

**Cards and models.** `src/auto_cards.py` has the cards of oil and DE214030. `src/auto_models.py` has `fit` and `forecast` for the simple models. HAR and GARCH use the functions of `oil_baselines.py`, and the oil card brings them.

| Check | Oil, h = 1 | Oil, h = 5 | DE214030, h = 1 | DE214030, h = 7 |
|---|---|---|---|---|
| Validation days | 998 | 994 | 3,652 | 3,652 |
| Largest difference with the saved scores | 0 (QLIKE and RMSE) | 0 (QLIKE and RMSE) | 1.1e-9 (NSE) | 6.1e-10 (NSE) |
| Forecasts changed when all values after day t change | 0 of 4,990 | 0 of 4,970 | 0 of 10,956 | 0 of 10,956 |
| Targets changed by the same test | 998 | 994 | 3,652 | 3,652 |
| Last day loaded | 2019-12-31 | 2019-12-31 | 1999-12-31 | 1999-12-31 |

- DE214030: NSE 0.765, 0.073 and 0.867 at h = 1, and -0.209, 0.073 and 0.252 at h = 7 (persistence, climatology, linear regression), as in Week 2. Compared before the lowest forecast is applied.
- Replacing all values after training before fitting gives the same forecasts, so `fit` reads training only.
- The leakage check can fail: with a history one day too long, all 30 forecasts tried changed for each model that reads recent days. The constant and climatology never change, because they ignore recent days. [scratch check]
- The differences above are from one computer. On another one, the optimizer gives oil differences up to 7e-7, so the check accepts 1e-5.
- Lowest forecast allowed: 0.274 %² for oil, as on day 2, and 0.030 m³/s for DE214030.
- `auto_models.py` does not contain "oil", "river" or "DE2".

### 31 December step: the networks
[ours, `python src/auto_train.py DE214030`, `python src/auto_train.py oil`, `python src/auto_checks.py`, `python src/oil_tables.py`, 2026-12-29. Validation only. Files: `results/auto/`. The choice rule of the agent has not been applied.]

`src/auto_train.py` trains the MLP, RNN, GRU and LSTM of any card, with MSE or QLIKE as the loss. It has the same training rules as in Week 2. A network model is the mean of its 5 seeds.

**DE214030 first.** 40 runs compared seed by seed with Week 2, before the lowest forecast is applied. The largest NSE difference is 0.00002 (limit 0.01). The mean NSE is the same as in Week 2 to 3 decimals. The small gap comes from the GPU, which uses reduced precision for recurrent layers. Our forecasts are made on the CPU. With the GPU setting of Week 2, the one network tried gives a gap of 3e-10. [scratch check]

**Oil, every setting.** 160 runs, none failed. QLIKE of single networks, mean of 5 seeds. "Mean" is over the 4 networks. "Noise" is its standard deviation over the seeds.

| h | Window | Loss | MLP | RNN | GRU | LSTM | Mean | Noise | Mean RMSE, %² |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 5 | MSE | 2.425 | 2.446 | 2.422 | 2.421 | 2.4285 | 0.0074 | 9.04 |
| 1 | 10 | MSE | 2.420 | 2.434 | 2.403 | 2.405 | 2.4154 | 0.0072 | 8.95 |
| 1 | 22 | MSE | 2.404 | 2.415 | 2.393 | 2.397 | 2.4022 | 0.0111 | 8.93 |
| **1** | **22** | **QLIKE** | 2.387 | 2.395 | 2.387 | 2.383 | **2.3879** | 0.0016 | 8.91 |
| 5 | 5 | MSE | 2.436 | 2.460 | 2.455 | 2.439 | 2.4477 | 0.0088 | 4.62 |
| 5 | 10 | MSE | 2.425 | 2.428 | 2.418 | 2.423 | 2.4236 | 0.0022 | 4.44 |
| 5 | 22 | MSE | 2.398 | 2.392 | 2.399 | 2.398 | 2.3966 | 0.0046 | 4.25 |
| **5** | **22** | **QLIKE** | 2.386 | 2.392 | 2.391 | 2.391 | **2.3902** | 0.0008 | 4.29 |

- **Settings kept: 22 days and QLIKE, at both horizons.** "Within the seed noise" means: the gap with the best setting is at most the noise of the best setting. This was written in the code before the oil runs.
- At h = 1 the window choice is close: 22 days beats 10 days by 0.0132, for a noise of 0.0111.
- QLIKE as the loss lowers the QLIKE score and makes the seeds agree more. At h = 5 its RMSE is slightly worse than with MSE, as expected.

**All models.** Same columns as the tables of day 2. Networks: mean of 5 seeds, settings above.

| Model | QLIKE, h=1 | RMSE, h=1 | Gain over HAR, h=1 | QLIKE, h=5 | RMSE, h=5 | Gain over HAR, h=5 |
|---|---|---|---|---|---|---|
| Constant | 2.495 | 9.21 | -0.088 (-0.176 to -0.018) | 2.495 | 4.87 | -0.087 (-0.173 to -0.019) |
| 5-day average | 2.876 | 9.56 | -0.469 (-0.662 to -0.297) | 2.881 | 5.62 | -0.473 (-0.662 to -0.317) |
| 22-day average | 2.425 | 9.06 | -0.018 (-0.030 to -0.008) | 2.426 | 4.58 | -0.018 (-0.032 to -0.007) |
| HAR | 2.407 | 9.06 | reference | 2.408 | 4.57 | reference |
| GARCH | 2.401 | 8.99 | +0.006 (-0.011 to +0.025) | 2.407 | 4.50 | +0.000 (-0.018 to +0.021) |
| MLP | 2.382 | 8.90 | +0.025 (+0.009 to +0.041) | 2.382 | 4.22 | +0.026 (+0.012 to +0.040) |
| RNN | 2.390 | 8.90 | +0.017 (-0.012 to +0.046) | 2.388 | 4.29 | +0.020 (+0.002 to +0.038) |
| GRU | 2.381 | 8.91 | +0.026 (+0.007 to +0.045) | 2.389 | 4.29 | +0.019 (+0.001 to +0.036) |
| LSTM | 2.379 | 8.86 | +0.028 (+0.008 to +0.047) | 2.387 | 4.23 | +0.020 (+0.003 to +0.039) |

- On validation, the networks have a better QLIKE than HAR in all 8 cases, and the interval is above 0 in 7 of them (not the RNN at h = 1). The gain is small, about the size of the gain of HAR over the 22-day average. RMSE is about 2 % lower at h = 1 and 6 to 8 % lower at h = 5. **The test period does not confirm this:** all the networks have a worse QLIKE than HAR there, never clearly.
- **Against GARCH the gain is not clear:** 7 of 8 intervals contain 0. Only the MLP at h = 5 is above (+0.026, +0.003 to +0.048). [scratch run of `gain_interval` on the saved forecasts]
- **These gains are optimistic.** Validation was used to stop training and to choose the window and the loss. Test: stop early on two of the four years, score the other two, then exchange. The mean gain over HAR stays positive in all 8 cases but is smaller, and 4 of 8 intervals contain 0. The window and the loss had still seen all four years. [scratch check, 80 trainings, not used for any choice]

| Gain over HAR, early stopping on other years | h = 1 | h = 5 |
|---|---|---|
| MLP | +0.017 (-0.001 to +0.036) | +0.025 (+0.010 to +0.041) |
| RNN | +0.002 (-0.031 to +0.034) | +0.013 (-0.007 to +0.032) |
| GRU | +0.022 (+0.002 to +0.041) | +0.018 (+0.001 to +0.035) |
| LSTM | +0.021 (+0.001 to +0.042) | +0.014 (-0.007 to +0.035) |

- **On validation, memory adds nothing visible:** the MLP is as good as the recurrent networks, as on DE214030. On the test period, the recurrent networks have a worse score than the MLP for oil, because of 2020 (clear in 1 case of 6), but the GRU is clearly better than the MLP for DE215050 at 1 day.
- **A probable reason for the gain: the sign of the return.** HAR and GARCH(1,1) only see squares. When all signs are exchanged in the inputs, the gain over HAR disappears (between -0.044 and 0.000). After a fall of more than 3 %, the forecasts are 11 to 41 % higher than with the sign exchanged. So part of the gain may come from this extra information, not from the networks themselves. GJR-GARCH, below, tests this. [scratch check]
- In 2018 the networks do not clearly beat HAR: QLIKE 2.202 to 2.231 against 2.203 at h = 1, 2.198 to 2.211 against 2.207 at h = 5.

**Checks**

| Check | Result |
|---|---|
| All values after day t replaced, every validation day | 0 of 69,056 forecasts changed (both cards, simple models and networks), all 9,296 targets changed |
| Day t itself changed | 50 of 50 GRU forecasts changed at each horizon, so the check above can fail [scratch check] |
| Values after training replaced | same input scaling and target mean for every network kept |
| Lowest variance forecast of the 160 oil runs, before the floor | 0.950 %², all positive. The floor (0.274) is never used by a network |
| 32 training windows learned by heart, 4 networks, both losses | less than 1 % of the error of the best constant is left |
| Seed 0 trained again, for all 10 settings of the two cards | same scores and same best epoch, difference 0 |
| Simple models | same scores as before. Networks loaded from their files give the saved forecasts |

- QLIKE has no lowest value when the observed variance is 0, so days with a zero return are left out of the memorising check only.
- Four models are trained at the same time, so the saved training times cannot be compared with Week 2.

### GJR-GARCH, a reference that sees the sign
[ours, `python src/oil_baselines.py` and `python src/oil_tables.py`, 2026-12-29. Validation only. Files: `results/oil/baseline_*_val_h*.csv` and `results/auto/oil/against_gjr_h*.csv`.]

- **Why:** the networks receive the sign of the return, but HAR and GARCH(1,1) do not. GJR-GARCH(1,1) is GARCH with one more weight, `gamma`, used only after a fall: `σ²_{t+1} = ω + (α + γ × [r_t < 0]) r_t² + β σ²_t`, with zero mean. For the days after t+1, the sign is unknown, so we count half of `gamma`.
- **Reference only.** It is not in the card, so the agent cannot choose it. The list of models and the choice rule were already frozen. It was added after the scores of the networks, and its own validation score (about 2.384 and 2.394) had been seen before this decision.
- **Fitted on 2008-2015:** omega 0.0082, alpha 0.0152, gamma 0.0550, beta 0.9558. A fall weighs 0.070 and a rise 0.015, so a fall counts about 4.6 times more.

| h | QLIKE | RMSE, %² | Gain over HAR, 95 % interval | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|---|---|---|
| 1 | 2.384 | 8.87 | +0.023 (-0.002 to +0.049) | 2.982 | 1.999 | 2.198 | 2.406 |
| 5 | 2.394 | 4.24 | +0.013 (-0.010 to +0.037) | 2.989 | 2.001 | 2.210 | 2.427 |

Gain over GJR-GARCH in QLIKE, with its 95 % interval. Positive: better than GJR-GARCH.

| Model | h = 1 | h = 5 |
|---|---|---|
| GARCH | -0.017 (-0.037 to +0.002) | -0.013 (-0.033 to +0.004) |
| MLP | +0.002 (-0.022 to +0.025) | +0.013 (-0.008 to +0.033) |
| RNN | -0.006 (-0.027 to +0.015) | +0.006 (-0.015 to +0.026) |
| GRU | +0.003 (-0.018 to +0.023) | +0.006 (-0.012 to +0.023) |
| LSTM | +0.005 (-0.020 to +0.028) | +0.007 (-0.012 to +0.026) |

- **No network clearly beats GJR-GARCH on validation:** all 8 intervals contain 0. At h = 1 the gains are almost 0. At h = 5 they are positive but not clear, and the network scores are optimistic (early stopping and settings used these years).
- This agrees with the idea that a large part of the gain over HAR comes from the sign. It does not prove it: GJR-GARCH is not clearly better than GARCH or HAR either. **The test period goes against this idea as a general rule:** GJR-GARCH, which sees the sign, is clearly worse than HAR there.
- **It will be scored in the single test run**, with the other models, as a reference.
- Checks: changing all returns after day t changes 0 of 41,804 forecasts of the simple models, and all the targets. Changing all returns after 2015 does not change any fitted parameter. Our GJR-GARCH equals arch (largest relative difference 9e-16). All the other saved scores and forecasts are identical, digit for digit.

### 3 January step, part 1: the tools of the agent
[ours, `python src/auto_tools.py`, 2026-12-29. Validation only, nothing is saved. No agent, no report and no log yet.]

`src/auto_tools.py`: data check and repair, choice rule, likely range, reasons, what if, alert. The tools only call `forecast`. All that is special about a series is in its card. The loaders of the cards now take the last allowed day, with the end of validation as default. This was tried with an earlier day only, never with a test day.

**Choice rule**, applied for the first time with the networks. Gap: mean loss minus the mean loss of the best model (QLIKE for oil, squared error for the river).

| Series | h | Best | Kept | Gap of the kept model, 95 % interval | Model just before it in the list |
|---|---|---|---|---|---|
| Oil | 1 | LSTM | **GARCH** | 0.022 (-0.005 to 0.049) | HAR: 0.028 (0.008 to 0.047) |
| Oil | 5 | MLP | **MLP** | 0 | GARCH: 0.026 (0.003 to 0.048) |
| DE214030 | 1 | GRU | **MLP** | 0.210 (-0.119 to 0.581) | Linear regression: 1.169 (0.403 to 2.052) |
| DE214030 | 7 | LSTM | **MLP** | 0.212 (-0.053 to 0.494) | Linear regression: 0.572 (0.262 to 0.881) |

- "Kept" means not clearly worse than the best. It does not mean equally good.
- Oil at 5 days is close: the interval of GARCH starts at 0.003, and the scores of the networks are optimistic (early stopping and settings used these years).
- River blocks are the years of the TARGET day. With the year of the forecast day, the last days of 1989 would be an 11th block.
- The intervals are the same as with `gain_interval` of day 2 (difference below 1e-15). [scratch check]

**Reasons.** 100 days x every model x 4 cases: the reasons add up to the shown forecast minus the neutral forecast, largest gap 4e-13. For linear regression, Shapley values are known exactly (weight x distance to the mean): same values, gap 4e-14 on 16 days. [scratch check]
- Average size for the kept models. Oil, h = 1 (GARCH): older days 0.48, rest of the week 0.15, today 0.05 % per day. Oil, h = 5 (MLP): 0.32, 0.10, 0.06. River, h = 1 (MLP): flow 2.33, rain 0.35, the others 0.16 or less. River, h = 7 (MLP): flow 1.60, temperature 0.49, humidity 0.43, rain 0.40, sunlight 0.25 m³/s.
- **A neutral day is rather calm for oil.** The average move of training is 1.49 %, but the average volatility is 2.19 %, because large moves count more in a variance. So the neutral forecast is 1.55 (GARCH) and 1.86 % per day (MLP, h = 5).
- "Up one day, down the next" does not say which one is today. We chose up. With down, the neutral forecast of the MLP is 0.08 % per day higher. [scratch check]
- The constant and climatology have reasons of 0, and "what if" changes nothing, as expected.

**Likely range** (goal 80 %). None before 250 past forecasts with a known result.

| Series, model | h | Days | Inside, all days | Days with a jump | Inside | Above |
|---|---|---|---|---|---|---|
| Oil, GARCH | 1 | 748 | 78.3 % | 44 | 0.0 % | 100.0 % |
| Oil, MLP | 5 | 740 | 78.0 % | 13 | 0.0 % | 100.0 % |
| DE214030, MLP | 1 | 3,402 | 78.2 % | 41 | 39.0 % | 58.5 % |
| DE214030, MLP | 7 | 3,396 | 76.2 % | 169 | 13.0 % | 87.0 % |

- Jump, defined before looking at the results. River: the flow rises over 5 m³/s from today to the target day, as in Week 3. Oil: the volatility is at least 2 times that of the last 22 days.
- For oil, 0 % is almost a consequence of this definition: the top of the range is usually 1.6 (h = 1) or 1.4 times (h = 5) the forecast, below 2 times. The message is still true: the range never covers a sudden jump.
- At 1 day, the oil range usually goes from 0.09 to 1.57 times the forecast. It says little.
- Only known results are used: replacing all values after day t changes 0 of 8,286 ranges. The check can fail: with one unknown result allowed, 13 of 84 ranges change. [scratch check]

**Alerts.** Oil 5 days ahead, limit 3.28 % per day. River 1 day ahead, limit 18.5 m³/s. A first day is a high day after a day that is not high.

| Series | Days | Alert | High days caught | First days caught | False alarms |
|---|---|---|---|---|---|
| Oil | all, 994 | high | 15 of 76 | 2 of 23 | 15 |
| Oil | all, 994 | high or watch | 34 of 76 | 7 of 23 | 126 |
| Oil | with a range, 740 | high | 0 of 31 | 0 of 11 | 0 |
| Oil | with a range, 740 | high or watch | 19 of 31 | 5 of 11 | 111 |
| DE214030 | all, 3,652 | high | 37 of 50 | 7 of 19 | 5 |
| DE214030 | all, 3,652 | high or watch | 43 of 50 | 12 of 19 | 24 |

- **The oil alert is weak.** All its "high" alerts are in the first 254 days, in a period that was already nervous. After that, no forecast reaches the limit. Watch finds more high days, but 111 of its 130 alerts are false. [validation. On the test period, "high" catches 143 of 314 high days, but only 11 of 46 first days]
- This is not special to the MLP: at the same limit, no model catches more than 17 of 76 high days, or more than 2 of 23 first days. [scratch check]
- The river alert is close to Week 3 on the same 50 flood days (agent: 39 caught, 6 false alarms).

**Broken data.** Each input is missing, too low or too high, today, 3 days ago or for 7 days, on 20 days. All 2,520 cases are found, repaired and reported, and give a forecast without a range. No other value moves. Also found: a day written twice and, for the river, an absent day. A value never seen in training is kept and reported. The real data have 0 broken values.
- Impossible, river: further than one training range outside the training values, as in Week 3.
- Impossible, oil: a price 10 times higher or lower than the day before. The river rule would remove every move over about 52 %, which can be a real crisis.
- An older repair, before the last 22 (oil) or 7 days (river), is reported but the range stays.

### 3 January step, part 2: the agent and the final script
[ours, `python src/auto_agent.py <series>`, `python src/auto_final.py <series> val`, `python src/auto_checks.py agent final`, 2026-12-30. Validation only: the "test" option was never run. Files: `report.md`, `log.json` and `final/val_*` in `results/auto/<series>/`.]

**How the agent decides.** `src/auto_agent.py` does everything with one command: check the data, reuse or train the networks, fit the simple models, choose, forecast, give a range and an alert, explain, write. It decides with the rules of `auto_tools.py`, not with new ones. Each decision goes to `log.json` with what, why, the numbers used and the time (20 decisions per run).

| Decision | Rule |
|---|---|
| Is a value broken? | outside the possible values learned from training |
| Train again? | no saved network, or other settings in the card, or other training data (compared by its means and sizes) |
| Which model? | the simplest one that is not clearly worse than the best |
| Give a range? | not after a recent repair, and not before 250 past forecasts with a known result |
| Alert? | high: the forecast reaches the limit. Watch: only the top of the range does |

- **Which days are accepted:** the result must be known at both horizons and be in validation. Oil: 2016-02-02 to 2019-12-23. Without a date, the last of these days. A day of the last week of 2019 is refused, because its 5-day result is in the test period.
- **A past day is a replay, not a real forecast.** It reads nothing after day t, but the model was chosen with all the validation years. The report says it.
- **Kept, as in part 1:** GARCH and MLP for oil, MLP and MLP for DE214030.

**Forecasts of the two reports**, in % per day for oil and m³/s for the river.

| Series, day | h | Model | Forecast | Range | What happened |
|---|---|---|---|---|---|
| Oil, 2019-12-23 | 1 | GARCH | 1.56 | 0.17 to 2.31 | 2.59, outside |
| Oil, 2019-12-23 | 5 | MLP | 1.54 | 0.85 to 2.16 | 1.29, inside |
| DE214030, 1999-12-24 | 1 | MLP | 2.95 | 2.38 to 3.36 | 4.88, outside |
| DE214030, 1999-12-24 | 7 | MLP | 5.09 | 1.78 to 8.54 | 4.80, inside |

**Three oil days, 5 days ahead (MLP).** Calm and nervous are the lowest and the highest forecast among the days with a range, so they were not chosen by their result.

| Day | Forecast | Range | Alert | What happened |
|---|---|---|---|---|
| Calm, 2017-04-17 | 1.28 | 0.59 to 1.82 | none | 2.51, outside |
| Nervous, 2018-12-10 | 3.14 | 1.45 to 4.42 | watch | 1.16, outside |
| Broken, 2018-12-10, price 100 times too high | 2.88 | none | not high, but watch is unknown | not comparable |

- The agent is wrong on the calm day and on the nervous day. Two extreme days do not measure it: the range holds 78 % of the time on all days.
- Broken day: the value is found and removed, the forecast starts from the last good day (2018-12-07), and the report says it. Without a range, *watch* cannot be seen, so the agent does not say "none".

**Final script.** `src/auto_final.py` scores all the models, the choice made on validation (read from `log.json`, never chosen again), each seed, each year, the range and the alerts. It trains nothing. GJR-GARCH is now in the oil card as a *reference*: it is scored, but it is not in the list of the agent, which does not change.

| Check | Result |
|---|---|
| Rehearsal against the saved scores (models, single networks, and for oil GJR-GARCH and gains over HAR) | largest difference 2e-8 |
| Refused with loaders that give an error if any data are loaded | test day (agent), test run of DE214030 ("never"), wrong name typed, results that already exist |
| Test mode tried on the end of validation (oil 2018-2019, river 1995-1999) | same forecasts as the rehearsal, largest relative gap 5e-7. Same ranges for the river |
| Other windows, loss, seeds, output or training data in the card | the agent would train again. Same card: it does not |
| Agent run from nothing in a separate folder, training included | same 200 networks (difference 0), same choices and same reports. Oil: 160 trainings and the report in 1 min 55 s. [scratch check] |
| "oil", "river" and "DE2" in the two files | 0 |
| Older checks of the models and the tools, run again | same results as in the sections above: 0 of 69,056 forecasts change when the future is replaced, 0 of 8,286 ranges, 2,520 of 2,520 faults repaired |

- In test mode, the oil ranges are the same on 433 of 487 days (h = 1) and 363 of 483 (h = 5). This is expected: the first 22 days of a split have no forecast, so there are fewer past forecasts to compare with.
- In the test run, the range will use the validation forecasts as its first past forecasts, then the test forecasts whose result is known.
- "Same training data" does not look at the validation data, which the networks also use to stop early.

**Ready for a third card.** `src/auto_checks.py` now reads everything in the card, with the same code for each series.
- A card says where its older scores are (`"older scores"`), and of which series they are. Without them, or if the name is different, the comparison is skipped and the output says so. So a card made by copying DE214030 is never compared with DE214030.
- The pretend test period is the second half of the validation split of the card: 2018-2019 for oil, 1995-1999 for the river, as before.
- The refusals are now tried on every card. The first and the last day of a split come from the card.
- Tried with a temporary copy of the DE214030 card under another name, in a separate folder: 40 networks trained from nothing, same forecasts and scores as DE214030, all the checks run, both comparisons skipped, also when the Week 2 files are absent. The copy is removed. For oil and DE214030, the results are the same as before the change. [scratch check]

### 4 January step: DE215050, a river the agent had never seen
[ours, `python src/auto_agent.py DE215050`, `python src/auto_final.py DE215050 val`, `python src/auto_checks.py`, `python src/auto_tools.py`, 2026-12-30. Validation only: the "test" option was never run. Files: `results/auto/DE215050/`.]

**Lines changed since the commit of the agent (`f3c09e6`)**, with `git diff --numstat`. **Goal reached: 0.**

| File | Added | Removed |
|---|---|---|
| `auto_cards.py` | 10 | 1 |
| `auto_agent.py`, `auto_checks.py`, `auto_final.py`, `auto_models.py`, `auto_tools.py`, `auto_train.py` | 0 | 0 |

- The card is the DE214030 card with four changes: name, station, test period "once", and no older scores. Nothing was tuned. The agent trained the 40 networks, chose and wrote the report in one command (2 min 34 s).
- DE215050: Partenstein, river Lohr, 218 km². 0 missing and 0 broken values from 1970 to 1999.

**The two rivers**, validation 1990-1999, 3,652 days. Kept by the agent: MLP, for both rivers and both horizons.

| NSE | DE214030, h = 1 | DE215050, h = 1 | DE214030, h = 7 | DE215050, h = 7 |
|---|---|---|---|---|
| Persistence | 0.765 | 0.948 | -0.209 | 0.315 |
| Climatology | 0.073 | 0.189 | 0.073 | 0.189 |
| Linear regression | 0.868 | 0.962 | 0.254 | 0.534 |
| **MLP, kept** | **0.924** | **0.978** | **0.275** | **0.550** |
| RNN | 0.933 | 0.975 | 0.287 | 0.564 |
| GRU | 0.936 | 0.979 | 0.283 | 0.561 |
| LSTM | 0.932 | 0.978 | 0.288 | 0.561 |
| KGE of the MLP | 0.951 | 0.983 | 0.320 | 0.618 |
| RMSE of the MLP, m³/s | 1.142 | 0.503 | 3.529 | 2.280 |
| Squared error removed by the MLP, against persistence | 68 % | 58 % | 40 % | 34 % |
| The same, against linear regression | 42 % | 43 % | 2.8 % | 3.5 % |

- **The higher NSE does not mean that the agent is better here.** This river changes more slowly: the correlation between the flow of today and of tomorrow is 0.974, against 0.882 for DE214030 (validation). Persistence alone has 0.948. The error removed is similar on the two rivers.
- At 7 days, the gain over linear regression is clear but very small (squared error 0.187 lower, 95 % interval 0.046 to 0.327).

| Choice on DE215050 | Best | Gap of the MLP, 95 % interval | Linear regression, just before it |
|---|---|---|---|
| h = 1 | GRU | 0.007 (-0.016 to 0.022) | 0.197 (0.043 to 0.467) |
| h = 7 | RNN | 0.165 (-0.048 to 0.486) | 0.352 (0.042 to 0.756) |

- **One year weighs a lot.** 1995 gives 54 % (h = 1) and 47 % (h = 7) of the squared error of the MLP, against 26 % and 20 % for DE214030. So there are 10 blocks for the intervals, but much of the information comes from one flood. [scratch check on the saved forecasts]

**Range** (goal 80 %) **and alert** of the MLP.

| | DE214030 | DE215050 |
|---|---|---|
| Range right, h = 1, all days | 78.2 % of 3,402 | 75.9 % of 3,402 |
| Range right, h = 1, days with a jump | 39.0 % of 41 | 12.5 % of 8 (1 day) |
| Range right, h = 7, all days | 76.2 % of 3,396 | 77.8 % of 3,396 |
| Range right, h = 7, days with a jump | 13.0 % of 169 | 5.8 % of 86 (5 days) |
| Limit of the alert | 18.5 m³/s | 15.5 m³/s |
| High days caught by "high" | 37 of 50 | 28 of 31 |
| First days caught by "high" | 7 of 19 | 3 of 5 |
| False alarms of "high" | 5 | 0 |
| "High" or "watch": high days, first days, false alarms | 43, 12, 24 | 29, 3, 4 |
| Persistence as an alert: high days, first days, false alarms | 31 of 50, 0, 19 | 26 of 31, 0, 5 |

- **The alert looks better, mainly because it is easier here.** The 31 high days are only 5 floods, so "already high today" catches 26 of them. The agent adds 2 high days net and removes the 5 false alarms. Only the 5 first days are a real warning test, and 5 is too few for a rate. [persistence: `auto_test_report.py`] On the test period, the agent does better than this simple alert: 55 of 58 high days against 48, and 7 of 10 first days against 0.
- At h = 1 the range is narrower here: usually 0.91 to 1.10 times the forecast, against 0.76 to 1.24 for DE214030.
- The range fails on sudden rises, as on DE214030. On most jump days the result is above the range. The jump limit (5 m³/s) is the one of DE214030, kept as it is. It is passed on 8 days only at h = 1.
- At 7 days no model sees the largest flood. Flow of 49.8 m³/s on 1995-01-30: the MLP gives 12.7 (range 8.0 to 17.1), and the highest forecast of all the models is 17.5.
- At 7 days the KGE of the MLP is lower than that of persistence (0.618 against 0.658), as on DE214030.

**Report of the default day, 1999-12-24.**

| h | Forecast | Range | What happened |
|---|---|---|---|
| 1 | 3.59 | 3.30 to 3.84 | 4.85, outside |
| 7 | 6.14 | 3.69 to 9.93 | 6.51, inside |

**Checks**, run again on the three cards.

| Check | DE215050 | All cards |
|---|---|---|
| Forecasts changed when all values after day t are replaced | 0 of 51,128 | 0 of 120,184 (all 16,600 targets change) |
| Ranges changed by the same test | 0 of 6,798 | 0 of 15,084 |
| Values after training replaced | same fitted models, same scaling | same |
| Rehearsal against the scores saved after training | largest difference 8e-9 | 2e-8 |
| Seed 0 trained again | difference 0 | difference 0 |
| 32 training windows learned by heart | less than 0.02 % of the error left | less than 0.1 % |
| Broken values found, repaired, forecast without a range | 2,160 of 2,160 | 4,680 of 4,680 |
| Reasons add up to the forecast, every model | largest gap 1e-13 | 4e-13 |
| Test mode tried on 1995-1999 | same forecasts (largest relative gap 1e-7), same ranges | as before |
| Refusals: test day, wrong name, results that exist | refused, with no data loaded | as before |

- The comparison with older scores is skipped for DE215050, because Week 2 did not use this river. For oil and DE214030, the comparisons give the same differences as before, and their saved results did not change.

**What this proves, and what it does not**
- It proves that the agent works on a second river with a card of a few lines and no change in its code: data check, training, choice, range, alert, report and log.
- It shows that the settings of DE214030 also give good validation scores on this river, without tuning.
- It does **not** prove that the agent is general. The file format, the inputs, the target and the region (Bavaria) are the same. This is the easy test. The harder one is oil and rivers with the same code.
- This step does **not** give a test score (it came later, see the test results). The networks used 1990-1999 to stop their training, so their scores are a little optimistic.
- It does **not** prove that the MLP is as good as the GRU or the RNN, only that it is not clearly worse. The test period then showed that the GRU is clearly better at 1 day.
- The river is not a random choice: it was our backup station, picked in Week 1 with its benchmark score on the test period (NSE 0.949). So it is probably an easier river than average.

### What we expect on the test period
[ours, written on 2026-12-30, before any test run of oil or DE215050. Only validation results are used. Nothing was computed on a test period. Gains from `results/auto/<series>/final/val_gains.csv`. Those over the simplest model, and over the best model of validation, are a scratch run of `mean_interval` on the saved validation forecasts.]

**Already fixed on validation**

| Series | h | Model of the agent | Test period |
|---|---|---|---|
| Oil | 1 | GARCH | 2020-01-01 to 2026-09-30, 27 quarters |
| Oil | 5 | MLP, 22 days, QLIKE, mean of 5 seeds | the same |
| DE215050 | 1 and 7 | MLP, 7 days, MSE, mean of 5 seeds | 2000-01-01 to 2020-12-31, 21 years |

**How we will read each comparison.** Gain: mean loss of the other model minus mean loss of the agent's model (QLIKE for oil, squared error for the river). Positive: the agent's model is better. The interval draws whole quarters or years.

| Result on the test period | We will write |
|---|---|
| Gain above 0, and the interval does not contain 0 | **confirmed** |
| The interval contains 0 | **not decided**. We give the sign, but we do not call it a win or a loss |
| Gain below 0, and the interval does not contain 0 | **contradicted** |

**The comparisons that matter**

| Series, h | Agent's model against | Gain on validation, 95 % interval | What we expect on the test period |
|---|---|---|---|
| Oil, 1 | Constant (simplest) | +0.094 (+0.028 to +0.179) | confirmed |
| Oil, 1 | HAR | +0.006 (-0.011 to +0.025) | not decided |
| Oil, 1 | GJR-GARCH | -0.017 (-0.037 to +0.002) | below 0, perhaps clearly |
| Oil, 5 | Constant (simplest) | +0.113 (+0.050 to +0.196) | confirmed |
| Oil, 5 | HAR | +0.026 (+0.012 to +0.040) | above 0 but smaller, perhaps not decided |
| Oil, 5 | GARCH | +0.026 (+0.003 to +0.048) | above 0 but smaller, probably not decided |
| Oil, 5 | GJR-GARCH | +0.013 (-0.008 to +0.033) | not decided |
| DE215050, 1 | Persistence (simplest) | +0.349 (+0.132 to +0.653) | confirmed |
| DE215050, 1 | Linear regression | +0.191 (+0.022 to +0.483) | confirmed |
| DE215050, 7 | Persistence (simplest) | +2.710 (+0.586 to +5.970) | confirmed |
| DE215050, 7 | Linear regression | +0.187 (+0.046 to +0.327) | above 0 but small, perhaps not decided |

- At 1 day, the agent's oil model is GARCH itself, so there is no comparison with GARCH.
- GJR-GARCH is a reference. The agent could not choose it. If it is clearly better, the list of the agent lacked a good model. We will write it, and not add it afterwards.
- We expect smaller gains for the MLP than on validation, because validation was used to stop its training, and for oil also to choose its window and loss.
- With 11 comparisons, one can look clear by chance. We will report all of them, not only the good ones.

**Was the simple model a good choice?** The rule kept a simpler model because the best one of validation was not clearly better. The same three words apply:

| Series, h | Kept, against the best of validation | Gain on validation, 95 % interval |
|---|---|---|
| Oil, 1 | GARCH against LSTM | -0.022 (-0.049 to +0.005) |
| Oil, 5 | MLP was the best | - |
| DE215050, 1 | MLP against GRU | -0.007 (-0.022 to +0.016) |
| DE215050, 7 | MLP against RNN | -0.165 (-0.486 to +0.048) |

- We expect "not decided" for the three. If one is contradicted, choosing the simpler model had a real cost. It would not mean that the rule was applied badly.

**Range** (goal 80 %). We will say that it holds if it is right on 75 to 85 % of all days. This limit is ours, fixed now.

| | Validation, all days | Validation, days with a jump | What we expect |
|---|---|---|---|
| Oil, 1 | 78 % | 0 % of 44 | 75 to 80 %, lower in crisis years |
| Oil, 5 | 78 % | 0 % of 13 | below 80 %, perhaps below 75 % because of the crises |
| DE215050, 1 | 76 % | 1 day of 8 | about 76 %, so close to the lower limit |
| DE215050, 7 | 78 % | 5 days of 86 | 75 to 80 % |

- On days with a jump, we expect the range to fail almost always, with results above it. This is a known weakness, not a surprise.
- Every test day should have a range, because the validation forecasts are used as the first past forecasts.

**Alerts**

| | Validation, "high" | Validation, "high" or "watch" | What we expect |
|---|---|---|---|
| Oil, 5 days ahead | 15 of 76 high days, 2 of 23 first days, 15 false alarms | 34, 7, 126 | more high days caught if the crises last long, but few first days. "Watch" gives many false alarms |
| DE215050, 1 day ahead | 28 of 31 high days, 3 of 5 first days, 0 false alarms | 29, 3, 4 | most high days caught, few false alarms, about half of the first days, or fewer |

- **The first days are the real test of a warning.** High days inside a crisis or a flood are easy: "already high today" caught 26 of the 31 high days of DE215050. We will give this simple alert next to that of the agent, for the river.
- Many high days caught with few first days caught means: the alert follows the event, it does not announce it.

**The crises may dominate the scores**
- We know from the news, not from our data, that oil had crises in 2020 and 2026. No test return, volatility or score was looked at.
- RMSE is very sensitive to this. On validation, 5 days already give 42 % of the squared error of GARCH at 1 day, and 17 % for the MLP at 5 days. QLIKE is much less sensitive: 3 % and 2 %. So QLIKE stays the main score.
- One extreme quarter makes the intervals wider. So "not decided" is more likely for oil than on validation, even if a gain is real.
- The training period (2008-2015) has its own crisis, but the test values can go beyond it. There, we expect all the models to be too low at the start of a crisis.
- The river has the same problem: on validation, 1995 alone gives about half of the squared error of the MLP. One large flood can decide the result.
- The main result is the whole period. We will also give the scores year by year, but never remove a year to improve a result. 2026 stops on 30 September.

**What will not change.** Whatever the result, no model, setting, limit, rule or order of the models changes afterwards, and no test period is run again. A bad result goes into the report as it is. An idea that comes from the test results is future work, not a new version of the agent.

**To know before the run.** `auto_final.py` saves the gains over HAR, GARCH and GJR-GARCH for oil, and over linear regression for the river. It does not save the intervals over the constant, over persistence, or over the best model of validation. They will be computed from the saved test forecasts, with the same function (`mean_interval`) and the same blocks. No second run is needed.

### Test results of oil and DE215050 (done once each)
[ours, `python src/auto_final.py oil test` and `python src/auto_final.py DE215050 test`, one run each on 2026-12-30. Tables below: `python src/auto_test_report.py`, which only reads the saved files. Files: `test_*.csv` and `report_*.csv` in `results/auto/<series>/final/`. Every number of this section comes from this script or from the `test_*` files. The section above was not changed after the runs.]

**Scores.** In bold: the model of the agent, fixed on validation.

| Oil, 2020-01 to 2026-09 | QLIKE, h = 1 | RMSE, h = 1 | QLIKE, h = 5 | RMSE, h = 5 |
|---|---|---|---|---|
| Constant | 4.398 | 117.0 | 4.396 | 69.2 |
| 5-day average | 3.249 | 123.0 | 3.300 | 84.2 |
| 22-day average | 2.904 | 114.9 | 2.967 | 68.0 |
| HAR | 2.880 | 114.8 | 2.936 | 67.6 |
| GARCH | **2.917** | **113.7** | 2.976 | 66.0 |
| MLP | 2.943 | 114.3 | **2.975** | **64.4** |
| RNN | 3.224 | 116.4 | 3.281 | 68.2 |
| GRU | 3.157 | 116.3 | 3.180 | 67.8 |
| LSTM | 3.134 | 116.1 | 3.142 | 67.6 |
| GJR-GARCH (reference) | 2.962 | 113.4 | 3.024 | 66.6 |

| DE215050, 2000-2020 | NSE, h = 1 | KGE | RMSE, m³/s | NSE, h = 7 | KGE | RMSE, m³/s |
|---|---|---|---|---|---|---|
| Persistence | 0.944 | 0.972 | 0.733 | 0.407 | 0.704 | 2.378 |
| Climatology | 0.271 | 0.320 | 2.637 | 0.271 | 0.320 | 2.637 |
| Linear regression | 0.964 | 0.978 | 0.587 | 0.576 | 0.635 | 2.010 |
| **MLP, the agent** | **0.977** | **0.984** | **0.463** | **0.601** | **0.677** | **1.952** |
| RNN | 0.981 | 0.981 | 0.423 | 0.596 | 0.674 | 1.963 |
| GRU | 0.983 | 0.986 | 0.405 | 0.605 | 0.693 | 1.941 |
| LSTM | 0.980 | 0.979 | 0.434 | 0.599 | 0.680 | 1.955 |

**The announced comparisons.** Gain of the agent's model, with its 95 % interval. Positive: the agent's model is better.

| Series, h | Kept, against | Validation | Test | Word | Our expectation |
|---|---|---|---|---|---|
| Oil, 1 | GARCH, constant | +0.094 | +1.481 (+0.130 to +3.882) | confirmed | right |
| Oil, 1 | GARCH, HAR | +0.006 | -0.037 (-0.099 to +0.010) | not decided | right |
| Oil, 1 | GARCH, GJR-GARCH | -0.017 | +0.044 (-0.014 to +0.109) | not decided | **wrong sign** |
| Oil, 5 | MLP, constant | +0.113 | +1.421 (+0.132 to +3.663) | confirmed | right |
| Oil, 5 | MLP, HAR | +0.026 | -0.039 (-0.106 to +0.015) | not decided | **wrong sign** |
| Oil, 5 | MLP, GARCH | +0.026 | +0.000 (-0.059 to +0.065) | not decided | right: the gain is gone |
| Oil, 5 | MLP, GJR-GARCH | +0.013 | +0.048 (-0.040 to +0.130) | not decided | right |
| DE215050, 1 | MLP, persistence | +0.349 | +0.323 (+0.148 to +0.552) | confirmed | right |
| DE215050, 1 | MLP, linear regression | +0.191 | +0.130 (+0.044 to +0.253) | confirmed | right |
| DE215050, 7 | MLP, persistence | +2.710 | +1.845 (+0.887 to +3.031) | confirmed | right |
| DE215050, 7 | MLP, linear regression | +0.187 | +0.232 (+0.070 to +0.389) | confirmed | too careful |

**Was the simple model a good choice?** Against the best model of validation:

| Series, h | Kept, against | Validation | Test | Word | Our expectation |
|---|---|---|---|---|---|
| Oil, 1 | GARCH, LSTM | -0.022 | +0.217 (-0.039 to +0.655) | not decided | right |
| Oil, 5 | the MLP was the best | - | - | - | - |
| DE215050, 1 | MLP, GRU | -0.007 | -0.050 (-0.092 to -0.017) | **contradicted** | **wrong** |
| DE215050, 7 | MLP, RNN | -0.165 | +0.044 (-0.059 to +0.161) | not decided | right |

**What we got wrong**
1. **DE215050 at 1 day: the GRU is clearly better than the MLP.** We expected "not decided". The squared error of the MLP is 31 % higher (0.215 against 0.164), and the GRU is better in 19 of 21 years [`auto_test_report.py`]. So choosing the simpler model had a real cost here. The rule was applied correctly: on validation the gap was tiny (0.007), and half of the error came from one year. "Not clearly worse" was not "equally good". The RNN is also clearly better than the MLP (0.036, 0.005 to 0.074), the LSTM is not (0.026, -0.004 to 0.065) [`auto_test_report.py`]. The MLP still clearly beats persistence and linear regression.
2. **Oil: GJR-GARCH did not keep its validation advantage.** We expected it to be better than GARCH at 1 day, perhaps clearly. It is behind GARCH at both horizons (not decided), and clearly behind HAR: -0.081 (-0.172 to -0.003) at h = 1 and -0.087 (-0.177 to -0.010) at h = 5. So seeing the sign of the return did not help on the test period.
3. **Oil: the MLP has no gain over HAR at 5 days.** We expected a small gain above 0. The sign is now below 0 (not decided). The four networks all had a better QLIKE than HAR on validation. All of them are behind HAR on the test period, never clearly.
4. **Oil: the recurrent networks failed in the 2020 crash.** We expected all the models to be too low at the start of a crisis. This is right, but we did not expect the RNN, GRU and LSTM to stay too low.
   - On 2020-04-20 the real move of the next day was 64 % (all our moves are log returns). HAR said 13 % per day, GARCH 11.5, the MLP 7.4, and the RNN, GRU and LSTM 3.9 to 4.6. In the whole test period, these three never go above 4.9. HAR and GARCH go up to 20, the MLP to 10. [`auto_test_report.py`]
   - 2020 gives 87 to 96 % of their gap with HAR at h = 1, and 90 to 97 % at h = 5 [`auto_test_report.py`].
   - Probable reason: inside, a recurrent network has functions that are limited (tanh), so its answer stops growing when the moves are far above those of training (largest move: 18 %, from the training data). HAR and GARCH are sums of squares, with no limit. We did not test this explanation.
5. **DE215050 at 7 days: the gain over linear regression is clear.** We expected it to be smaller than on validation, perhaps not decided. It is slightly larger. It is still small: 6 % of the squared error.
6. **Oil range: we expected lower values in crisis years at 1 day.** It held in 2020 (80 %). At 5 days we were right.
7. **QLIKE is not protected against everything.** It is much less sensitive than RMSE for a model that follows the crisis (5 days give 4 % of the loss of GARCH, but 89 % of its squared error). But for a model that stays far too low, one day is enough: 2020-04-20 alone gives 0.145 of the 0.343 between the RNN and HAR. [`auto_test_report.py`]

**Oil: highest forecasts and largest move**, in % per day.

| Model | Highest forecast, h = 1 | Made on 2020-04-20, h = 1 (happened: 64.4) | Highest forecast, h = 5 | Made on 2020-04-20, h = 5 (happened: 34.6) |
|---|---|---|---|---|
| Constant | 2.2 | 2.2 | 2.2 | 2.2 |
| 5-day average | 35.0 | 8.6 | 35.0 | 8.6 |
| 22-day average | 20.7 | 13.3 | 20.7 | 13.3 |
| HAR | 20.5 | 13.2 | 20.4 | 13.1 |
| GARCH | 20.0 | 11.5 | 20.0 | 11.5 |
| MLP | 9.9 | 7.4 | 10.1 | 8.0 |
| RNN | 4.1 | 3.9 | 4.1 | 3.9 |
| GRU | 4.3 | 4.2 | 4.4 | 4.4 |
| LSTM | 4.9 | 4.6 | 4.8 | 4.7 |
| GJR-GARCH | 20.9 | 12.0 | 20.8 | 11.9 |

**How much a few days weigh**, for the model of the agent.

| Series, h | Largest day, squared error | 5 largest days, squared error | 5 largest days, QLIKE |
|---|---|---|---|
| Oil, 1 (GARCH) | 74 % | 89 % | 4 % |
| Oil, 5 (MLP) | 19 % | 86 % | 3 % |
| DE215050, 1 (MLP) | 14 % | 29 % | - |
| DE215050, 7 (MLP) | 6 % | 21 % | - |

- So the RMSE of oil says almost nothing about ordinary days. For the river, a few floods count a lot, but do not decide everything.

**Without 2020, only to understand.** This is not a result: the main scores are those above.

| QLIKE | h = 1, all | h = 1, without 2020 | h = 5, all | h = 5, without 2020 |
|---|---|---|---|---|
| HAR | 2.880 | 2.699 | 2.936 | 2.724 |
| GARCH | 2.917 | 2.694 | 2.976 | 2.718 |
| MLP | 2.943 | 2.714 | 2.975 | 2.734 |
| RNN | 3.224 | 2.715 | 3.281 | 2.737 |
| GRU | 3.157 | 2.711 | 3.180 | 2.742 |
| LSTM | 3.134 | 2.736 | 3.142 | 2.747 |
| GJR-GARCH | 2.962 | 2.758 | 3.024 | 2.788 |

- 2020 explains the failure of the recurrent networks: without it, they are close to the others.
- 2020 does **not** explain the lost gain of the networks. Without it, they are still not better than HAR (MLP at h = 5: -0.011, -0.059 to +0.028).
- It does not explain GJR-GARCH either: without 2020, it is even clearly behind the agent's model (0.064 at h = 1, 0.054 at h = 5).

**Range** (goal 80 %, "holds" between 75 and 85 %)

| | Validation | Test | Holds? | Days with a jump, test | Years below 75 % |
|---|---|---|---|---|---|
| Oil, 1 | 78 % | 79.8 % of 1,685 | yes | 10 of 110 | none of 7 |
| Oil, 5 | 78 % | 76.1 % of 1,681 | yes | 0 of 78 | 2020 (70 %), 2021 (73 %), 2026 (55 %) |
| DE215050, 1 | 76 % | 80.2 % of 7,671 | yes | 2 of 21 | 2004 (72 %) |
| DE215050, 7 | 78 % | 77.9 % of 7,671 | yes | 10 of 153 | 7 of 21, the lowest is 2019 (67 %) |

- The range holds on average in the four cases, as announced. Every test day has a range.
- **The average hides bad years.** For oil at 5 days, 2026 holds only 55 % of the time, and 29 % of the results are above the range.
- On days with a jump it fails almost always, as announced.

**Alerts, test period**, with the same limit for the simple alert.

| Series | Alert | High days caught | First days caught | False alarms |
|---|---|---|---|---|
| Oil | agent, "high" | 143 of 314 | 11 of 46 | 65 |
| Oil | agent, "high" or "watch" | 258 of 314 | 35 of 46 | 591 |
| Oil | simple: 5-day average | 166 of 314 | 14 of 46 | 149 |
| DE215050 | agent, "high" | 55 of 58 | 7 of 10 | 6 |
| DE215050 | agent, "high" or "watch" | 55 of 58 | 7 of 10 | 16 |
| DE215050 | simple: already high today | 48 of 58 | 0 of 10 | 10 |

- **River: the alert has real value here.** It catches more high days than "already high today", with fewer false alarms, and 7 first days instead of 0. This is better than we expected (about half, or fewer), but there are only 10 floods. "Watch" adds nothing but false alarms.
- **Oil: more high days caught than on validation** (46 % against 20 %), because the crises lasted long, as expected. But only 11 of 46 first days. The simple 5-day average catches a few more, with more than twice the false alarms. So the oil alert follows the crisis, it does not announce it. "Watch" sees 35 first days, but 591 of its 849 alarms are false.

**Does the test confirm the choices made on validation?**

| Choice | Answer |
|---|---|
| Oil, 1 day: GARCH | Partly. It beats the constant, and the best network of validation is not better. But it does not beat HAR, which is simpler and has a slightly better score |
| Oil, 5 days: MLP | No proof. It beats the constant, but not HAR nor GARCH, which are simpler. A network was not needed |
| DE215050, 1 day: MLP | Better than the simple models, but contradicted against the GRU |
| DE215050, 7 days: MLP | Yes. It beats persistence and linear regression, and no other network is clearly better [`auto_test_report.py`] |

- For oil, HAR has the lowest QLIKE of all the models at both horizons. But it does not clearly beat the agent's models, so we do not call it the winner.
- 14 comparisons were read, so one can look clear by chance.
- **Nothing changes after this:** no model, setting, limit or rule. The two test periods are used.

**Checks of the report:** the 7 gains that the test runs also saved are found again (difference 0). The validation gains are those of the section above. The ranges by year give the saved totals. The `test_*` files did not change after their commit (`38a2e95`).

### Demo notebook of the general agent
[ours, `notebooks/04_auto_demo.ipynb`, 2026-12-30. Forecasts on validation days only, with the saved networks. The test results are read from the saved files. No result file is written.]

**The two river days** (DE214030, 1 day ahead, MLP, m³/s). They are chosen by a rule among the 19 flood starts of 1990-1999: the first day at or above the limit of 18.5.

| Day | Rule | Flow today | Forecast | Range | Alert | What happened |
|---|---|---|---|---|---|---|
| Correct warning, 1993-01-11 | alert "high" and range right, lowest flow today | 10.1 | 25.2 | 19.8 to 29.5 | high | 23.2, inside |
| Failure, 1995-01-22 | no alert, largest miss | 3.0 | 11.6 | 8.9 to 13.2 | none | 29.4, outside |

- **Flood starts are the hard days.** Alert "high" on 7 of 19, "watch" on 5, none on 7. The range is right on 5 of the 18 that have one, against 78 % on all days.
- The correct warning is one of the best cases: only 3 of 19 have both the alert and a range that is right. A start with no alert is common (7 of 19), but this one is the largest miss of the seven.
- The failure does not come from unknown rain: 33 mm fell on the day of the forecast, and 2 mm the next day. The three days before were below 0 °C, so melting snow is possible. We did not test it. [rain and temperature: scratch check on the station file]
- **Wrong price:** 2018-12-10, price 100 times too high. Found, removed, reported, no range. The forecast starts from 2018-12-07: 2.99 and 2.88 % per day, as in the check of the agent.
- **0 lines changed** for DE215050: the notebook asks git, between `f3c09e6` and `888b7bc`.

## 11. Limitations
- **Two easy rivers.** Both were chosen with a benchmark score from the test period, and both are in Bavaria. Weeks 2 and 3 use only the first one. The conclusions may not hold elsewhere.
- **No future weather.** The models do not know the rain after day t. With perfect weather, NSE at h = 7 goes from about 0.27 to 0.82 on validation, so this is the main limit at 7 days.
- **Value of memory: it depends.** On DE214030 (validation), a simple MLP is close to RNN, LSTM and GRU. On DE215050 (test), the GRU is clearly better than the MLP at 1 day, but no recurrent network is clearly better at 7 days. For oil (test), the recurrent networks have a worse score than the MLP, because of 2020, but this is clear in 1 case of 6 only [`auto_test_report.py`].
- **Likely range.** It holds about 80 % of the time on average, but only 49 % (h = 1) and 23 % (h = 7) of the time when the flow rises over 5 m³/s, always too low.
- **Broken data.** The agent is much better than a GRU with no repair, but not better than a GRU with a one-line repair. The faults are artificial, one input at a time.
- **Very heavy rain.** Training has only one day with 60 mm or more. Above that, more rain does not raise the forecast, so the largest floods are probably underestimated.
- **Floods.** Few flood days (50 in 1990-1999, 72 in 2000-2020). The limit of 18.5 m³/s is ours, not official. Daily data miss flash floods.
- **Reasons.** They describe what the networks use, not physical causes.
- **Validation scores are optimistic** for the networks and the MLP: early stopping and settings used the same years.
- **Oil: networks and simple models do not see the same thing.** The networks receive the sign of the return, HAR and GARCH(1,1) do not. GJR-GARCH also sees it, and no network clearly beats it, on validation or on the test period. On the test period, no network beats HAR either. So we have no proof that a network is needed.
- **Networks in an extreme crisis.** In the 2020 crash, the RNN, GRU and LSTM never forecast more than 5 % per day, for real moves up to 64 % (log return). They are not safe far outside their training values.
- **Cost of the choice rule.** "Not clearly worse" on validation can hide a real difference: on DE215050 at 1 day, the GRU is clearly better on the test period than the MLP that was kept.
- **Oil alert.** "High" catches 15 of 76 high days and 2 of 23 first days on validation, 143 of 314 and 11 of 46 on the test period. It follows a crisis, it does not announce it.
- **Range of the general agent.** It holds 76 to 78 % of the time on validation and 76 to 80 % on the test periods, for a goal of 80 %. But some years are much worse: 55 % for oil at 5 days in 2026. When the target jumps, on the test period: 10 of 110 and 0 of 78 days for oil, 2 of 21 and 10 of 153 for DE215050. On validation: 39 % (h = 1) and 13 % (h = 7) for DE214030, 1 day of 8 and 5 of 86 for DE215050, 0 % for oil, where a jump is by definition close to the top of the range or above.
- **All the test periods are used.** DE214030: once for the models and once for the agent of Week 3. Oil and DE215050: once each, on 2026-12-30. The extra checks have no test score.

## Log
- 2026-12-24: Week 1 reviewed; work plan and notes created.
- 2026-12-26: Dataset ignored by git; notebook moved to `notebooks/01_station_selection.ipynb` and rerun with identical outputs; missing days counted (0); `dams_num` checked.
- 2026-12-27: `src/evaluate.py` written and checked on the small example.
- 2026-12-27: `src/baselines.py` written, checked against the raw file and run on validation only.
- 2026-12-28: `src/models.py` and `src/train.py` written and checked; six networks trained with one seed, validation only. Learning curves in `results/learning_curves_seed0.csv`.
- 2026-12-28: Step 2.4: 30 trainings (3 networks, 2 horizons, 5 seeds), validation only. Seed 0 gave the same learning curves as in step 2.3. `src/summarise.py` written.
- 2026-12-28: Step 2.5: 240 trainings on validation; 7-day window without water level fixed for the networks. `src/tune.py` and `src/summarise_tuning.py` written.
- 2026-12-28: Step 2.6: `src/final_test.py` written and rehearsed on validation. The test period has not been scored.
- 2026-12-28: Step 2.6 done: test period scored once with the settings fixed in step 2.5. `notebooks/02_results.ipynb` written.
- 2026-12-29: Steps 3.1 and 3.2: `src/tools.py` and `src/agent.py` written and checked on validation dates only.
- 2026-12-29: Step 3.3: `src/explain.py` written; the agent's reasons changed to Shapley values and checked on validation.
- 2026-12-29: Step 3.4: `src/benchmark.py` written and rehearsed on validation. The agent has not been run on the test period.
- 2026-12-29: Step 3.4 done: the agent benchmark was run once on 2000-2020, with the code unchanged since the rehearsal.
- 2026-12-29: Shared settings moved to `src/config.py`; validation scores unchanged.
- 2026-12-29: `src/extra_checks.py` written and run on validation: MLP, perfect weather, broken data with a simple repair, range when the flow rises. Limitations rewritten.
- 2026-12-29: Step 3.5 done: `notebooks/03_agent_demo.ipynb` written and run from top to bottom without errors, on validation days only. It takes about 6 seconds, or 22 seconds the first time. Week 3 is finished.
- 2026-12-29: Week 2 and Week 3 reports added in `reports/week2/` and `reports/week3/`.
- 2026-12-29: `src/report_checks.py` written. It reads saved forecasts only and reproduces the intervals, the first flood days and the 15 flood starts. Differences found with the first version of the reports, now corrected there: Week 2 gave 0.040 instead of 0.041 (GRU, h = 7) and said that no order between the networks is clear, but LSTM is better than RNN at h = 7; Week 3 gave "1 of 43" flood days at 7 days, a number from an early version of the agent (now 0 with the forecast, 4 with the top of the range).
- 2026-12-29: Week 4, day 1: `src/oil_config.py` and `src/oil_data.py` written and checked. No baseline, no network and no score yet.
- 2026-12-29: Week 4, day 2: `src/oil_evaluate.py` and `src/oil_baselines.py` written, checked and run on validation only. HAR with QLIKE kept as the reference. No network yet, and nothing computed on the test period.
- 2026-12-29: Week 4, 30 December step: 22-day average added to `src/oil_baselines.py`; `src/auto_cards.py`, `src/auto_models.py` and `src/auto_checks.py` written and checked on validation only. `CLAUDE.md` updated with the rules of the general agent. No network and no agent yet.
- 2026-12-29: Week 4, 31 December step: `src/auto_train.py` and `src/oil_tables.py` written, networks added to both cards, `src/auto_checks.py` extended. DE214030 matches Week 2, then 160 oil trainings on validation only. Kept: 22 days and QLIKE at both horizons. The choice rule is not applied yet, and nothing was computed on the test period.
- 2026-12-29: Week 4: GJR-GARCH added to `src/oil_baselines.py` and to the tables as a reference, validation only. It is not in the card. The agent, its list and its rule do not change.
- 2026-12-29: Week 4, 3 January step, part 1: `src/auto_tools.py` written, and the cards extended (blocks, unit shown, limits, repair, alert, groups, what if, last day to load). Checked on validation only. The choice rule keeps GARCH and MLP for oil, MLP and MLP for DE214030. No agent yet, and nothing computed on the test period.
- 2026-12-30: Week 4, 3 January step, part 2: `src/auto_agent.py` and `src/auto_final.py` written, and run on validation only for oil and DE214030. Report, log and rehearsal saved. Cards extended with the words of the report, the reference model and the permission for the test period. The test option was never run, and DE215050 is not added.
- 2026-12-30: `src/auto_checks.py` works for any number of cards: older scores and pretend test period come from the card. Tried with a temporary third card, then removed. Week 4 commands added to `README.md`.
- 2026-12-30: Week 4, 4 January step: card of DE215050 added, 0 lines changed in the other `auto_` files. Agent, rehearsal and all the checks run on validation only. MLP kept at both horizons. The test period of DE215050 was not used.
- 2026-12-30: Expectations for the test periods of oil and DE215050 written before any test run, from validation results only. No test period was used.
- 2026-12-30: Single test runs of oil and DE215050 done and committed as they were. `src/auto_test_report.py` written: it only reads saved files. Results compared one by one with the expectations, and the sentences that the test contradicts corrected. No model, setting, limit or rule changed.
- 2026-12-30: `notebooks/04_auto_demo.ipynb` written and run from top to bottom without errors, in about 45 seconds. Validation days only, no training. README updated.
