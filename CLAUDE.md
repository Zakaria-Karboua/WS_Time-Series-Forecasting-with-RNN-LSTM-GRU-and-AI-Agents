# CAMELS-DE discharge forecasting

NHSM workshop project (Dr. Amel Bouchemha) by Zakaria Karboua and Yakoub Kada.
Goal: forecast daily discharge at Neukenroth (DE214030) 1 and 7 days ahead with
RNN, LSTM and GRU in PyTorch, then an AI agent (Week 3), then an extension to
finance: Brent oil volatility, 1 and 5 trading days ahead (Week 4).

Read `docs/work_plan.md`, `docs/week4_plan.md` and `docs/report_notes.md` at the start of a session, if they exist.

## Code style
- Simple, readable Python: short functions, clear names, settings at the top.
- One job per file in `src/`: data, baselines, models, train, evaluate. Shared settings are in `src/config.py`.
- Explain a new idea in this order: intuition, math, code.

## Rules for the river experiments
- Split by TARGET date: train 1970-10-01 to 1989-12-31, validation 1990 to 1999, test 2000 to 2020.
- Fit scaling on the training period only. Inputs stop at day t.
- Choose settings on validation. Use the test period only for the final run.
- Compare with persistence, day-of-year climatology and linear regression.
- The CAMELS-DE benchmark LSTM (NSE 0.956 here) does not use past discharge. It is context, not a baseline.
- Report metrics in m³/s, after undoing the scaling: NSE, KGE, RMSE.
- Never write a result that did not come from a run.

## Rules for the oil experiments (Week 4)
- Plan and reasons: `docs/week4_plan.md`. Settings: `src/oil_config.py`.
- New files only, prefix `oil_`. Never edit the river code, `results/` or `checkpoints/` outside their `oil/` folders.
- Price from EIA, not FRED: the FRED terms forbid machine learning. Cite EIA.
- Remove empty days, never fill them.
- Target: average squared return (a variance, in %²) of the next 1 or 5 trading days. Show volatility, its square root, in the text and plots only.
- Split by return date: train 2008 to 2015, validation 2016 to 2019, test 2020-01-01 to 2026-09-30. Fixed before any score, do not move it.
- Each split uses only its own returns, for inputs and targets. Its first 22 returns are never targets.
- Never print or plot a volatility, return or score of the test period before the single final run.
- Fit scaling, baselines and the mean of the target on training only.
- Networks and MLP: softplus output, target divided by its training mean.
- Choose window (5, 10, 22) and loss (MSE, QLIKE) on validation, separately for each horizon. HAR: same choice of loss.
- Baselines: constant, 5-day average, HAR, GARCH(1,1) with zero mean. Same floor for every model. Scores: QLIKE first, then RMSE on the variance.
- HAR kept on validation: the QLIKE version, at both horizons. It is the reference for every gain.

## Git
- The dataset is in `CAMELS_DE/` at the root. Never commit it.
- Small commits with clear messages. Show the diff and ask before committing or pushing.
- After each step, update `docs/report_notes.md` with the result and where it came from.

## River settings fixed on validation (step 2.5)
- Networks: 7-day window, without water level, 5 seeds. Do not change them after seeing a test score.
- Linear regression: 7-day window, with water level.

## Next steps
Weeks 2 and 3 are done. The river test period has been scored once for the networks and once for the agent: do not run it again or tune on it.
1. Week 4, day 3: networks and MLP, window and loss chosen on validation. Days 1 and 2 (data, scores, baselines) are done.
2. Live demo: `notebooks/03_agent_demo.ipynb`, 1990-1999 only. It needs `checkpoints/` (`python src/final_test.py val`).
