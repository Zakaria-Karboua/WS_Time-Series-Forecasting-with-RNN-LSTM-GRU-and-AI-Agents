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
- Baselines and models: [to run]

## 6. Results
| Model | h | NSE | KGE | RMSE | Time | Params |
|---|---|---|---|---|---|---|
| Persistence | 1, 7 | | | | | |
| Linear | 1, 7 | | | | | |
| RNN | 1, 7 | | | | | |
| LSTM | 1, 7 | | | | | |
| GRU | 1, 7 | | | | | |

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
