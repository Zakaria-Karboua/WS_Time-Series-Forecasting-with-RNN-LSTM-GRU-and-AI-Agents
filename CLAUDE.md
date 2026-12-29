# CAMELS-DE discharge forecasting

NHSM workshop project (Dr. Amel Bouchemha) by Zakaria Karboua and Yakoub Kada.
Goal: forecast daily discharge at Neukenroth (DE214030) 1 and 7 days ahead with
RNN, LSTM and GRU in PyTorch, then an AI agent (Week 3), then an extension to
finance or 5G (Week 4, not decided).

Read `docs/work_plan.md` and `docs/report_notes.md` at the start of a session, if they exist.

## Code style
- Simple, readable Python: short functions, clear names, settings at the top.
- One job per file in `src/`: data, baselines, models, train, evaluate. Shared settings are in `src/config.py`.
- Explain a new idea in this order: intuition, math, code.

## Rules for the experiments
- Split by TARGET date: train 1970-10-01 to 1989-12-31, validation 1990 to 1999, test 2000 to 2020.
- Fit scaling on the training period only. Inputs stop at day t.
- Choose settings on validation. Use the test period only for the final run.
- Compare with persistence, day-of-year climatology and linear regression.
- The CAMELS-DE benchmark LSTM (NSE 0.956 here) does not use past discharge. It is context, not a baseline.
- Report metrics in m³/s, after undoing the scaling: NSE, KGE, RMSE.
- Never write a result that did not come from a run.

## Git
- The dataset is in `CAMELS_DE/` at the root. Never commit it.
- Small commits with clear messages. Show the diff and ask before committing or pushing.
- After each step, update `docs/report_notes.md` with the result and where it came from.

## Settings fixed on validation (step 2.5)
- Networks: 7-day window, without water level, 5 seeds. Do not change them after seeing a test score.
- Linear regression: 7-day window, with water level.

## Next steps
Week 2 is done. The test period has been scored once: do not run it again or tune on it.
1. Week 3: agent in pure Python (option A), compared with the plain model call. `src/tools.py`, `src/agent.py` and `src/explain.py` are written. `src/benchmark.py` was run once on the test period: do not run it again or tune the agent on it. Next: the demo notebook (step 3.5). Build on 1990-1999 only.
2. Week 4: choose finance or 5G.
