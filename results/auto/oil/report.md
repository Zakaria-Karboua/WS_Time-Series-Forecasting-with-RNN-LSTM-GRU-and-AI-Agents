# Brent oil volatility: forecast made on 23 December 2019

Volatility is the usual size of the daily price moves, up or down. It does not say if the price will rise or fall. All values are in % per day.

*This is a replay of a past day. The forecast reads nothing after today, but the models were chosen with all the years 2016 to 2019. So the replay is a little too optimistic.*

## 1. The forecast

|  | next trading day | next 5 trading days, on average |
| --- | --- | --- |
| **Forecast** | **1.56** | **1.54** |
| Likely range (goal: right 8 times out of 10) | 0.17 to 2.31 | 0.85 to 2.16 |
| Alert for a nervous market | not given here | none |
| Model used | GARCH | MLP |
| To compare: last 22 days | 1.30 | 1.30 |
| What really happened (not used by the agent) | 2.59 (outside the range) | 1.29 (inside the range) |

- **Alert:** *high* if the forecast reaches 3.28, a level passed on about 10 % of the training days. *Watch* if only the top of the range reaches it. We chose this limit.

## 2. Are the data good?

Yes. 3,029 days checked: no missing, double or impossible value, and no recent value outside those seen in training.

## 3. Why these models?

The rule: start from the simplest model, and keep the first one that is **not clearly worse than the best**. This means that the 95 % interval of the gap contains 0. It does not mean equally good. The loss is QLIKE, a score that punishes a forecast that is too low more than one that is too high. Lower is better. It is measured on 2016 to 2019. The networks also used these years to stop their training, so their loss is a little optimistic.

- **Next trading day: GARCH**, a formula with a memory: each new forecast mixes today's move with the previous forecast. LSTM has the lowest loss. GARCH loses 0.022 more, but the interval goes from -0.005 to 0.049. It contains 0, so it is not clearly worse. HAR, just before it in the list, is clearly worse than LSTM: 0.008 to 0.047.
- **Next 5 trading days, on average: MLP**, a small neural network that reads all the last days at once, with no memory. It has the lowest loss. GARCH, just before it in the list, is clearly worse than MLP: 0.003 to 0.048.

| Model, simplest first | Loss: next trading day | Forecast today: next trading day | Loss: next 5 trading days, on average | Forecast today: next 5 trading days, on average |
| --- | --- | --- | --- | --- |
| Constant | 2.495 | 2.18 | 2.495 | 2.19 |
| 5-day average | 2.876 | 1.25 | 2.881 | 1.25 |
| 22-day average | 2.425 | 1.30 | 2.426 | 1.30 |
| HAR | 2.407 | 1.40 | 2.408 | 1.41 |
| GARCH | **2.401** | **1.56** | 2.407 | 1.57 |
| MLP | 2.382 | 1.54 | **2.382** | **1.54** |
| RNN | 2.390 | 1.57 | 2.388 | 1.61 |
| GRU | 2.381 | 1.66 | 2.389 | 1.62 |
| LSTM | 2.379 | 1.64 | 2.387 | 1.50 |

## 4. Why these numbers?

We start from a forecast for neutral days (days with a move of average size). Then each group of real values moves it up or down.

|  | next trading day | next 5 trading days, on average |
| --- | --- | --- |
| Neutral days | 1.55 | 1.86 |
| Today | +0.01 | +0.08 |
| Rest of the week | -0.06 | -0.09 |
| Older days | +0.06 | -0.31 |
| **= Forecast** | **1.56** | **1.54** |
| What if the price had fallen 5 % today? | 1.90 | 1.79 |

These reasons say what the model uses, not the real causes. A group at exactly 0 is not used by the model. Sums can differ by 0.01 or 0.02 because of rounding.

## 5. How much can we trust it?

Measured on all the days of 2016 to 2019. In brackets: the simplest model, Constant. QLIKE and RMSE: lower is better. RMSE is on the variance, in %².

|  | next trading day | next 5 trading days, on average |
| --- | --- | --- |
| QLIKE | 2.401 (2.495) | 2.382 (2.495) |
| RMSE | 8.995 (9.214) | 4.219 (4.866) |
| Range right, all days | 78 % | 78 % |
| Range right, days with a jump | 0 % of 44 days | 0 % of 13 days |

- **Jump:** volatility at least 2 times that of the last 22 days.
- **Alert:** *high* caught 15 of 76 high days and 2 of 23 first days, with 15 false alarms. With *watch*: 34 high days, 7 first days, 126 false alarms. A first day starts a high period: it is the hardest to see coming.
- This is a student project, not investment advice.
