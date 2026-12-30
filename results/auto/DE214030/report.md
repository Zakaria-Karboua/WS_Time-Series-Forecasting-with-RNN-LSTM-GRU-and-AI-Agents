# River flow at Neukenroth: forecast made on 24 December 1999

River flow is the volume of water that passes each second. All values are in m³/s.

*This is a replay of a past day. The forecast reads nothing after today, but the models were chosen with all the years 1990 to 1999. So the replay is a little too optimistic.*

## 1. The forecast

|  | tomorrow | in 7 days |
| --- | --- | --- |
| **Forecast** | **2.95** | **5.09** |
| Likely range (goal: right 8 times out of 10) | 2.38 to 3.36 | 1.78 to 8.54 |
| Alert for a flood level | none | not given here |
| Model used | MLP | MLP |
| To compare: last 7 days | 3.63 | 3.63 |
| What really happened (not used by the agent) | 4.88 (outside the range) | 4.80 (inside the range) |

- **Alert:** *high* if the forecast reaches 18.50, a level passed on about 1 % of the training days. *Watch* if only the top of the range reaches it. We chose this limit.

## 2. Are the data good?

Yes. 10,677 days checked: no missing, double or impossible value, and no recent value outside those seen in training.

## 3. Why these models?

The rule: start from the simplest model, and keep the first one that is **not clearly worse than the best**. This means that the 95 % interval of the gap contains 0. It does not mean equally good. The loss is the mean squared error. Lower is better. It is measured on 1990 to 1999. The networks also used these years to stop their training, so their loss is a little optimistic.

- **Tomorrow: MLP**, a small neural network that reads all the last days at once, with no memory. GRU has the lowest loss. MLP loses 0.210 more, but the interval goes from -0.119 to 0.581. It contains 0, so it is not clearly worse. Linear regression, just before it in the list, is clearly worse than GRU: 0.403 to 2.052.
- **In 7 days: MLP**, a small neural network that reads all the last days at once, with no memory. LSTM has the lowest loss. MLP loses 0.212 more, but the interval goes from -0.053 to 0.494. It contains 0, so it is not clearly worse. Linear regression, just before it in the list, is clearly worse than LSTM: 0.262 to 0.881.

| Model, simplest first | Loss: tomorrow | Forecast today: tomorrow | Loss: in 7 days | Forecast today: in 7 days |
| --- | --- | --- | --- | --- |
| Persistence | 4.044 | 2.39 | 20.776 | 2.39 |
| Climatology | 15.920 | 4.84 | 15.920 | 6.36 |
| Linear regression | 2.263 | 3.51 | 12.813 | 4.06 |
| MLP | **1.303** | **2.95** | **12.452** | **5.09** |
| RNN | 1.144 | 2.66 | 12.250 | 4.34 |
| GRU | 1.094 | 3.47 | 12.323 | 5.12 |
| LSTM | 1.176 | 3.12 | 12.240 | 4.41 |

## 4. Why these numbers?

We start from a forecast for neutral days (days where every input is at its training average). Then each group of real values moves it up or down.

|  | tomorrow | in 7 days |
| --- | --- | --- |
| Neutral days | 2.59 | 3.17 |
| Rain | +0.77 | +0.64 |
| Temperature | -0.10 | +0.66 |
| Air humidity | -0.05 | +0.42 |
| Sunlight | +0.28 | +0.57 |
| Flow | -0.54 | -0.36 |
| Water level | +0.00 | +0.00 |
| **= Forecast** | **2.95** | **5.09** |
| What if 20 mm more rain had fallen today? | 8.73 | 7.85 |

These reasons say what the model uses, not the real causes. A group at exactly 0 is not used by the model. Sums can differ by 0.01 or 0.02 because of rounding.

## 5. How much can we trust it?

Measured on all the days of 1990 to 1999. In brackets: the simplest model, Persistence. NSE and KGE: higher is better, 1 is perfect. RMSE: a typical error, in m³/s.

|  | tomorrow | in 7 days |
| --- | --- | --- |
| NSE | 0.924 (0.765) | 0.275 (-0.209) |
| KGE | 0.951 (0.882) | 0.320 (0.395) |
| RMSE | 1.142 (2.011) | 3.529 (4.558) |
| Range right, all days | 78 % | 76 % |
| Range right, days with a jump | 39 % of 41 days | 13 % of 169 days |

- **Jump:** flow rises over 5 m³/s from today to the target day.
- **Alert:** *high* caught 37 of 50 high days and 7 of 19 first days, with 5 false alarms. With *watch*: 43 high days, 12 first days, 24 false alarms. A first day starts a high period: it is the hardest to see coming.
- This is a student project, not an official flood warning.
