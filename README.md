# River discharge forecasting with RNN, LSTM, GRU and AI agents

NHSM workshop project by Zakaria Karboua and Yakoub Kada.

We forecast daily discharge at Neukenroth (CAMELS-DE, DE214030) 1 and 7 days ahead.

## Setup

1. `pip install -r requirements.txt`
2. Download CAMELS-DE (https://doi.org/10.5281/zenodo.13837553) and unzip it into `CAMELS_DE/` at the repository root. It is not committed.
3. `python src/data.py` prints the missing days and the size of each split.

## Data split (by target date)

| Split | Period |
|---|---|
| Train | 1970-10-01 to 1989-12-31 |
| Validation | 1990-01-01 to 1999-12-31 |
| Test | 2000-01-01 to 2020-12-31 |

Scaling uses the training period only. Inputs stop at day t.
