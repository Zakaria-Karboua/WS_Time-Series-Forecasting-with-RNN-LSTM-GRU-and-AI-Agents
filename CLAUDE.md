# CAMELS-DE discharge forecasting

NHSM workshop project (Dr. Amel Bouchemha) by Zakaria Karboua and Yakoub Kada.
Goal: forecast daily discharge at Neukenroth (DE214030) 1 and 7 days ahead with
RNN, LSTM and GRU in PyTorch, then an AI agent (Week 3), then one general agent
for any daily series (Week 4). Its main series is Brent oil volatility, 1 and 5
trading days ahead. It is also tested on two rivers: DE214030 and DE215050.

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
- New files only, prefix `oil_` (oil study) or `auto_` (general agent). Never edit the river code, nor `results/` or `checkpoints/` outside their `oil/` and `auto/` folders.
- Price from EIA, not FRED: the FRED terms forbid machine learning. Cite EIA.
- Remove empty days, never fill them.
- Target: average squared return (a variance, in %²) of the next 1 or 5 trading days. Show volatility, its square root, in the text and plots only.
- Split by return date: train 2008 to 2015, validation 2016 to 2019, test 2020-01-01 to 2026-09-30. Fixed before any score, do not move it.
- Each split uses only its own returns, for inputs and targets. Its first 22 returns are never targets.
- Never print or plot a volatility, return or score of the test period before the single final run.
- Fit scaling, baselines and the mean of the target on training only.
- Networks and MLP: softplus output, target divided by its training mean.
- Choose window (5, 10, 22) and loss (MSE, QLIKE) on validation, separately for each horizon: lowest QLIKE averaged over the networks. Within the seed noise, keep the shorter window and MSE. HAR: same choice of loss.
- Baselines: constant, 5-day average, 22-day average, HAR, GARCH(1,1) with zero mean. Same floor for every model. Scores: QLIKE first, then RMSE on the variance.
- HAR kept on validation: the QLIKE version, at both horizons. It is the reference for every gain, and the only HAR that the agent can choose.

## Rules for the general agent (Week 4)
- Everything about a series is in its card, in `src/auto_cards.py`. The words "oil", "river" and "DE2" never appear in `auto_models.py`, `auto_train.py`, `auto_tools.py`, `auto_agent.py` or `auto_final.py`.
- Every model has `fit` (training only; networks also read validation to stop early) and `forecast` (one number, from a history that stops at day t).
- A network model is the mean of its 5 seeds.
- Choice rule, for each horizon: go up the list of the card from the simplest model, and keep the first one whose 95 % interval of (its loss minus the loss of the best) contains 0. Draw whole quarters (oil) or years (rivers).
- The rule and the order of the models are frozen since 2026-12-29.
- Data are cut at the end of validation when they are loaded.
- River cards keep the Week 2 settings, never tuned again. DE214030 must match Week 2 on validation, before the floor: within 0.001 NSE for the baselines, 0.01 for the networks and the MLP.
- Do not run DE215050 before the agent is committed. Then add its card only, and count the lines changed in the other `auto_` files (goal: 0).
- **All the test periods are used: DE214030, oil and DE215050 (2026-12-30). Never run them again**, and never delete a `test_*` file to do it.
- After the test, no model, setting, limit or rule changes. An idea that comes from the test results is future work.
- Test results are read from saved files only, with `src/auto_test_report.py`. Scores without 2020 are only to understand, never the main result.
- Never edit the section "What we expect on the test period" of `docs/report_notes.md`: it was written before the runs.

## Git
- The dataset is in `CAMELS_DE/` at the root. Never commit it.
- Small commits with clear messages. Show the diff and ask before committing or pushing.
- After each step, update `docs/report_notes.md` with the result and where it came from.
- After each step, also update `docs/final_report_points.md`, and keep it to one page.

## River settings fixed on validation (step 2.5)
- Networks: 7-day window, without water level, 5 seeds. Do not change them after seeing a test score.
- Linear regression: 7-day window, with water level.

## Oil settings fixed on validation (Week 4)
- Networks and MLP: 22-day window, QLIKE loss, at both horizons, 5 seeds. Do not change them after seeing a test score.

## Next steps
Weeks 2 and 3 are done. In Week 4, the agent, its three cards, the single test runs and the demo notebook are done. No test period can be run or tuned on again. Check the agent with `python src/auto_checks.py` (validation only).
1. Final report and slides, from `docs/final_report_points.md`. Every number comes from a saved file.
2. Live demo of Week 4: `notebooks/04_auto_demo.ipynb`, validation days only (about 45 seconds). It needs `checkpoints/auto/` (`python src/auto_agent.py oil`, then `DE214030`).
3. Live demo of Week 3: `notebooks/03_agent_demo.ipynb`, 1990-1999 only. It needs `checkpoints/` (`python src/final_test.py val`).
