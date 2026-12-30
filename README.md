# River discharge forecasting with RNN, LSTM, GRU and AI agents

NHSM workshop project by Zakaria Karboua and Yakoub Kada.

We forecast daily discharge at Neukenroth (CAMELS-DE, DE214030) 1 and 7 days ahead.

## Setup

1. `pip install -r requirements.txt`
2. Download CAMELS-DE (https://doi.org/10.5281/zenodo.13837553) and unzip it into `CAMELS_DE/` at the repository root. It is not committed.

A GPU is used if PyTorch finds one. The times below were measured on a laptop with an RTX 4050.
Run every command from the repository root.

## Run the steps in order

### Week 2: networks

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/data.py` | Counts the missing days and prints the size of each split |
| 2 | `python src/evaluate.py` | Checks NSE, KGE, RMSE and the peak errors on a small example |
| 3 | `python src/baselines.py` | Validation scores of persistence, climatology and linear regression |
| 4 | `python src/train.py` | Trains RNN, LSTM and GRU with a 30-day window and 5 seeds (2 to 3 minutes) |
| 5 | `python src/summarise.py` | Mean and standard deviation of step 4, and the learning curves |
| 6 | `python src/tune.py` | Compares 8 settings with 5 seeds, 240 trainings (20 minutes with 3 seeds at a time, see below) |
| 7 | `python src/summarise_tuning.py` | Table and plot of step 6 |
| 8 | `python src/final_test.py val` | Trains the final networks, scores them on validation and **creates `checkpoints/`** (4 minutes) |

To save time in steps 4 and 6, give a seed and run several terminals side by side, for example `python src/tune.py 3`. With 6 GB of GPU memory, use at most 3 for step 6.

### Week 3: agent

The agent needs the trained networks. They are not on GitHub, so **run step 8 first**:

```
python src/final_test.py val
```

| Step | Command | What it does |
|---|---|---|
| 9 | `python src/agent.py 1995-01-25` | Forecast, likely range, flood alert and reasons for one day of 1990 to 1999 |
| 10 | `python src/explain.py` | Checks that the reasons given by the agent are true (30 seconds) |
| 11 | `python src/benchmark.py val` | Compares the agent with a plain GRU and persistence on validation (1 minute) |
| 12 | `python src/extra_checks.py` | MLP, perfect weather, simple repair of broken data, likely range when the flow rises. Validation only (7 minutes) |

### Reports

| Step | Command | What it does |
|---|---|---|
| 13 | `python src/report_checks.py` | 95 % intervals, first flood days caught and the 15 flood starts of 1991 to 1999. It only reads saved forecasts, so it is safe to run again (7 seconds) |

### Week 4: one general agent for any daily series

The agent reads a short card (`src/auto_cards.py`) for each series: `oil` (Brent volatility, 1 and 5 trading days ahead), `DE214030` (the river) and `DE215050` (a second river). Steps 14 to 23 use training and validation only. Steps 18 and 21 work in the same way for `DE215050`.

| Step | Command | What it does |
|---|---|---|
| 14 | `python src/oil_data.py` | Downloads the Brent price (source: EIA) if it is missing, and checks returns and targets |
| 15 | `python src/oil_evaluate.py` | Checks the scores on small examples |
| 16 | `python src/oil_baselines.py` | Validation scores of the simple oil models |
| 17 | `python src/auto_agent.py oil` | The agent: checks the data, trains the networks if needed (about 2 minutes the first time), chooses a model, writes `report.md` and `log.json` in `results/auto/oil/` |
| 18 | `python src/auto_agent.py DE214030` | The same agent on the river |
| 19 | `python src/oil_tables.py` | Tables of all the oil models. Needs steps 16 and 17 |
| 20 | `python src/auto_final.py oil val` | Rehearsal of the final scores, in `results/auto/oil/final/` |
| 21 | `python src/auto_final.py DE214030 val` | The same for the river |
| 22 | `python src/auto_tools.py` | Checks the choice rule, the range, the reasons and the repairs |
| 23 | `python src/auto_checks.py` | Checks models, leakage, networks, refusals and the rehearsal, for every card. Needs steps 14 to 21, also for `DE215050` |
| 24 | `python src/auto_test_report.py` | Compares the saved test results with what we announced before the runs. It only reads saved files, so it is safe to run again |

For another day of validation, give a date: `python src/auto_agent.py oil 2018-11-20`.

`python src/auto_final.py oil test` and `python src/auto_final.py DE215050 test` were each run once, on 2026-12-30. **These test periods are used: never run them again.** The script refuses while the results exist. Do not delete `results/auto/<series>/final/test_*` to run it again.

### Test period of the river: already used, do not run again

`python src/final_test.py test` and `python src/benchmark.py test` were each run once on 2000 to 2020.
They refuse to run while their results exist. Do not delete `results/final/test_*` or `results/agent/benchmark_test_*` to run them again.

### Results

- `reports/week2/Week2_Report_RNN_LSTM_GRU_CAMELS-DE.pdf`: RNN, LSTM and GRU, methods and results.
- `reports/week3/Week3_Report_AI_Agent_CAMELS-DE.pdf`: the agent, its benchmark and its limits.
- `notebooks/01_station_selection.ipynb`: how the station was chosen.
- `notebooks/02_results.ipynb`: final test results. It only reads saved files.
- `notebooks/03_agent_demo.ipynb`: live demo of the agent on 1990 to 1999. It needs steps 8, 10 and 11.
- `notebooks/04_auto_demo.ipynb`: live demo of the general agent, on validation days (about 45 seconds). It needs steps 17 and 18, and the git history. It trains nothing and writes no result file.
- `docs/report_notes.md`: every result, with the command that produced it.

Settings shared by several files (inputs, windows, horizons, seeds, dates) are in `src/config.py`.

## Data split (by target date)

| Split | Period |
|---|---|
| Train | 1970-10-01 to 1989-12-31 |
| Validation | 1990-01-01 to 1999-12-31 |
| Test | 2000-01-01 to 2020-12-31 |

Scaling uses the training period only. Inputs stop at day t.
