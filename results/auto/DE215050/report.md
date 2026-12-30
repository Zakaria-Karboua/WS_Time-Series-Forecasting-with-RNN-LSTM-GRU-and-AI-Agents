# River flow at Partenstein: forecast made on 24 December 1999

River flow is the volume of water that passes each second. All values are in m³/s.

*This is a replay of a past day. The forecast reads nothing after today, but the models were chosen with all the years 1990 to 1999. So the replay is a little too optimistic.*

## 1. The forecast

|  | tomorrow | in 7 days |
| --- | --- | --- |
| **Forecast** | **3.59** | **6.14** |
| Likely range (goal: right 8 times out of 10) | 3.30 to 3.84 | 3.69 to 9.93 |
| Alert for a flood level | none | not given here |
| Model used | MLP | MLP |
| To compare: last 7 days | 4.42 | 4.42 |
| What really happened (not used by the agent) | 4.85 (outside the range) | 6.51 (inside the range) |

- **Alert:** *high* if the forecast reaches 15.54, a level passed on about 1 % of the training days. *Watch* if only the top of the range reaches it. We chose this limit.

## 2. Are the data good?

Yes. 10,677 days checked: no missing, double or impossible value, and no recent value outside those seen in training.

## 3. Why these models?

The rule: start from the simplest model, and keep the first one that is **not clearly worse than the best**. This means that the 95 % interval of the gap contains 0. It does not mean equally good. The loss is the mean squared error. Lower is better. It is measured on 1990 to 1999. The networks also used these years to stop their training, so their loss is a little optimistic.

- **Tomorrow: MLP**, a small neural network that reads all the last days at once, with no memory. GRU has the lowest loss. MLP loses 0.007 more, but the interval goes from -0.016 to 0.022. It contains 0, so it is not clearly worse. Linear regression, just before it in the list, is clearly worse than GRU: 0.043 to 0.467.
- **In 7 days: MLP**, a small neural network that reads all the last days at once, with no memory. RNN has the lowest loss. MLP loses 0.165 more, but the interval goes from -0.048 to 0.486. It contains 0, so it is not clearly worse. Linear regression, just before it in the list, is clearly worse than RNN: 0.042 to 0.756.

| Model, simplest first | Loss: tomorrow | Forecast today: tomorrow | Loss: in 7 days | Forecast today: in 7 days |
| --- | --- | --- | --- | --- |
| Persistence | 0.602 | 3.44 | 7.909 | 3.44 |
| Climatology | 9.368 | 4.67 | 9.368 | 5.07 |
| Linear regression | 0.444 | 3.63 | 5.387 | 4.46 |
| MLP | **0.253** | **3.59** | **5.199** | **6.14** |
| RNN | 0.289 | 3.60 | 5.035 | 5.68 |
| GRU | 0.246 | 3.78 | 5.075 | 6.35 |
| LSTM | 0.251 | 3.80 | 5.071 | 6.17 |

## 4. Why these numbers?

We start from a forecast for neutral days (days where every input is at its training average). Then each group of real values moves it up or down.

|  | tomorrow | in 7 days |
| --- | --- | --- |
| Neutral days | 3.02 | 3.66 |
| Rain | +0.20 | +0.40 |
| Temperature | +0.16 | +0.88 |
| Air humidity | -0.04 | +0.14 |
| Sunlight | +0.03 | +0.51 |
| Flow | +0.23 | +0.56 |
| Water level | +0.00 | +0.00 |
| **= Forecast** | **3.59** | **6.14** |
| What if 20 mm more rain had fallen today? | 5.32 | 9.33 |

These reasons say what the model uses, not the real causes. A group at exactly 0 is not used by the model. Sums can differ by 0.01 or 0.02 because of rounding.

## 5. How much can we trust it?

Measured on all the days of 1990 to 1999. In brackets: the simplest model, Persistence. NSE and KGE: higher is better, 1 is perfect. RMSE: a typical error, in m³/s.

|  | tomorrow | in 7 days |
| --- | --- | --- |
| NSE | 0.978 (0.948) | 0.550 (0.315) |
| KGE | 0.983 (0.974) | 0.618 (0.658) |
| RMSE | 0.503 (0.776) | 2.280 (2.812) |
| Range right, all days | 76 % | 78 % |
| Range right, days with a jump | 12 % of 8 days | 6 % of 86 days |

- **Jump:** flow rises over 5 m³/s from today to the target day.
- **Alert:** *high* caught 28 of 31 high days and 3 of 5 first days, with 0 false alarms. With *watch*: 29 high days, 3 first days, 4 false alarms. A first day starts a high period: it is the hardest to see coming.
- This is a student project, not an official flood warning.
