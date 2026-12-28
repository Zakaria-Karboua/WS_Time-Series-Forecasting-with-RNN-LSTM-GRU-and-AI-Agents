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
- NSE gain over linear regression, 95 % interval from resampling whole test years (5,000 draws): h = 1, RNN 0.028 to 0.051, LSTM 0.030 to 0.056, GRU 0.030 to 0.059; h = 7, RNN -0.003 to 0.032 (not clear), LSTM 0.010 to 0.042, GRU 0.005 to 0.041. [ours, separate check script, 2026-12-28]
- Yearly peaks: missed by 14 to 15 % at h = 1 and by about 80 % at h = 7. No model forecasts floods 7 days ahead.
- Largest flood (54.0 m³/s, 2002-01-28), mean of 5 seeds: 53.9 (RNN), 49.5 (LSTM), 54.7 (GRU) at h = 1; 7.0 to 7.7 at h = 7. The day before was already 46.2 m³/s, and that sharp rise was missed at h = 1: 23.3 (RNN), 23.3 (LSTM), 25.4 (GRU).
- NSE is higher than on validation for every model, persistence included, so the test period is easier to forecast; it does not mean the networks improved.
- Negative forecasts remain and are not clipped (h = 1: 6 to 306 days per network run, 664 for linear regression).
- Checks: scores recomputed from the saved forecasts; observations and persistence equal to the raw file; all 7,671 dates present.
- Figures and table: `notebooks/02_results.ipynb`.

## 7. AI agent (Week 3)
- [to run]

## 8. Extension (Week 4)
- Finance or 5G: not decided.

## 9. Limitations
- One easy catchment; daily data miss flash floods; no future weather for t+7; selection used test-period scores.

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
