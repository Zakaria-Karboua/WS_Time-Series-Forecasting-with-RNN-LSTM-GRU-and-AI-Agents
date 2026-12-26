# Work plan, Weeks 2–4

Team: Zakaria Karboua, Kada Yakoub. Task split and design choices below are proposals.

## Fix first (before any training)

1. **Benchmark is not like-for-like.** The CAMELS-DE LSTM simulates discharge from weather and static attributes, with no past discharge, using a 365-day sequence (Loritz et al. 2024, section 6.1). Your task forecasts with past discharge. Keep NSE 0.956 as context, not as a baseline to beat.
2. **Count missing days exactly.** "0.0%" is rounded to one decimal and can hide a few days. Check target and all inputs, and check that the dates are continuous.
3. **Say what is known at forecast time.** Inputs stop at day t. No observed weather from t+1 to t+h.
4. **Split.** Train 1970-10-01 to 1989-12-31, validation 1990–1999, test 2000–2020. Assign each window by its *target* date.

## Week 2: PyTorch models

| Step | Work | Lead | Done when |
|---|---|---|---|
| 2.1 | Load, check gaps, split, scale on train only, make windows | Zaki | A test shows no target date is shared between splits |
| 2.2 | Baselines: persistence, day-of-year climatology (train only), linear regression on lags | Yakoub | NSE, KGE, RMSE on validation for h = 1 and 7 |
| 2.3 | One model class switching nn.RNN / nn.LSTM / nn.GRU | Zaki | All three train with the same settings |
| 2.4 | Early stopping, gradient clipping, 5 seeds | Zaki | Learning curves saved, mean ± std reported |
| 2.5 | Window length (7, 30, 90, 365), water level on/off, chosen on validation | Yakoub | One choice fixed and written down |
| 2.6 | Final test run: NSE, KGE, RMSE, peak error, time, parameter count | Both | One results table, reproducible notebook |

Starting choices to tune: 1 layer, hidden size 64, Adam 1e-3, batch 256, MSE loss, direct forecast (one output per horizon, not recursive).

## Week 3: AI agent

- Ask Dr. Bouchemha what is compared: the agent against the plain model call, or an LLM forecasting by itself against your model.
- Start with a pure Python agent: load data, run the model, compare with persistence, explain. Add LLM tool-calling only if time allows.
- Fix the same test dates for every method. Log inputs, tool calls, outputs and latency.
- Explainability: permutation importance per input variable; check the text explanation against it.
- Deliver: prototype, execution logs, benchmark table.

## Week 4: extension

- Suggested: **finance** (fits SESA). Forecast volatility of one index or exchange rate.
- Baselines: GARCH(1,1) and HAR, with the same leakage rules and a time split.
- Deliver: extended prototype, final report, live demo.

## Every session

Add results and decisions to `report_notes.md`, with where each number came from.
