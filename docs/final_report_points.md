# Final report: key points

One short page. Details, checks and sources are in `report_notes.md`.
Update this file after each step. Every number must also be in `report_notes.md`.
"Validation" and "test" are never mixed.

## Main message
We built one agent that forecasts any daily series described by a short card. It checks the data, compares simple models with networks, chooses by a written rule, forecasts with a range and explains itself. We tested it on river flow and on oil volatility.

## Week 1: the review
- The paper is a useful map of the field, but has no numerical comparison and some errors.
- Correction: the gradient bound says gradients *can* explode, not that they must.
- Correction: the CAMELS-DE LSTM (NSE 0.956) does not use past flow. It is context, not a baseline.

## Week 2: networks on the river (test 2000-2020)
- 1 day ahead: NSE 0.940 (RNN), 0.943 (LSTM), 0.945 (GRU), against 0.901 for linear regression.
- 7 days ahead: at most 0.313. No model forecasts floods one week ahead.
- Validation: with perfect weather, NSE at 7 days goes from 0.27 to 0.82. The limit is the unknown rain, not the network.
- Validation: an MLP with no memory is close to the RNN, LSTM and GRU on this river.

## Week 3: first agent (test 2000-2020)
- About as accurate as the plain GRU (NSE 0.947 against 0.945). The small gain comes from averaging.
- Its value: reasons, range, confidence, alert.
- Its range holds 81.5 % of the time at 1 day, but on validation only 49 % when the flow rises fast.
- A one-line repair of broken data is about as good as the agent's.

## Week 4: general agent
**Method**
- Oil target: variance of the next 1 or 5 trading days. It is an estimate, because volatility is never observed.
- The rule keeps the simplest model that is not clearly worse than the best on validation: GARCH and MLP for oil, MLP and MLP for both rivers. It was frozen before the test.
- One command does everything, from the data check to a one-page report. Each decision is saved with its reason and its numbers. With a wrong price, it removes the day, says it, and gives no range.
- **New river, DE215050: 0 lines changed in the agent**, only a short card.

**Validation**
- Oil, QLIKE at 1 day / 5 days: HAR 2.407 / 2.408, GARCH 2.401 / 2.407, best network 2.379 / 2.382. The networks looked a little better.
- DE215050: NSE 0.978 and 0.550. This river is easier: persistence already has 0.948 at 1 day.
- River DE214030, the 19 flood starts: alert "high" on 7, none on 7. The range is right on 5 of 18.

**Test, one run each. What we expected was written before**
- Oil, 2020 to 2026-09: HAR 2.880 / 2.936, GARCH 2.917 / 2.976, MLP 2.943 / 2.975. **No network beats HAR.** The agent beats the constant, but not HAR.
- Oil: the RNN, GRU and LSTM fail in the 2020 crash. They never say more than 5 % per day, for moves up to 64 % (log return).
- Oil: GJR-GARCH was good on validation, but is clearly worse than HAR on the test.
- DE215050, 2000-2020: NSE 0.977 at 1 day and 0.601 at 7 days. Clearly better than persistence (0.944 / 0.407) and linear regression (0.964 / 0.576).
- DE215050 at 1 day: **the GRU is clearly better (0.983) than the MLP that we kept.** The simple choice had a cost.
- Range (goal 80 %): right 76 to 80 % of the time. But 55 % for oil at 5 days in 2026, and almost never on jumps.
- River alert: 55 of 58 high days and 7 of 10 first days. "Already high today" catches 48 and 0.
- Oil alert: 143 of 314 high days, but 11 of 46 first days. It follows a crisis, it does not announce it.

**Does the test confirm our choices?** Partly. The agent always beats the simplest model. River at 7 days: yes. River at 1 day: a better model existed. Oil: the agent does not beat HAR, a simpler model.

## Honest limits
- Two kinds of series only. A person still writes the card. The new river has the same file format, so it is the easy test.
- Both rivers were picked with a benchmark score from the test period: they are probably easier than average.
- Validation scores are a little optimistic: they were also used to stop training and choose settings.
- The rule favours simple models, and compares only with the best one. "Not clearly worse" can hide a real difference.
- A past day is a replay: the model was chosen with all the validation years, also the later ones.
- Fixed after training: the agent does not learn from new data.
- Reasons say what the model uses, not real causes.

## Questions the teacher may ask
- Why keep a simple model? Because validation gave no clear proof that a complex one was better. The test agrees for oil, but not for DE215050 at 1 day.
- Will you now take the GRU? No. Changing after the test would make the test useless. It is an idea for future work.
- Where is the intelligence of the agent? In the automatic checks, choice, range and explanation. Every rule is written and can be tested. No LLM.
- How do you know there is no leak? Changing all future values changes no forecast.
- How was the test period protected? The agent refuses its days. The final script asks to type the name of the series, and refuses a second run.
- Why QLIKE? It punishes a risk forecast that is too low more than one that is too high. And RMSE depends on a few days: one day of 2020 gives 74 % of the squared error of GARCH.

## Figures to use
- River: observed against forecast, largest flood
- Agent: a good warning (1993-01-11) and a failure (1995-01-22), from `notebooks/04_auto_demo.ipynb`
- Oil: observed volatility and forecast, scores of all models, the 2020 crash
- The same agent on three cards: one diagram
