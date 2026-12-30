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
- Validation: an MLP with no memory is close to the RNN, LSTM and GRU.

## Week 3: first agent (test 2000-2020)
- About as accurate as the plain GRU (NSE 0.947 against 0.945). The small gain comes from averaging.
- Its value: reasons, range, confidence, alert.
- Its range holds 81.5 % of the time at 1 day, but on validation only 49 % when the flow rises fast.
- A one-line repair of broken data is about as good as the agent's.

## Week 4: general agent (validation only for now)
- Oil target: variance of the next 1 or 5 trading days. It is an estimate, because volatility is never observed.
- QLIKE at 1 day / 5 days: HAR 2.407 / 2.408, GARCH 2.401 / 2.407, best network 2.379 / 2.382.
- The networks see the sign of the return. GJR-GARCH, a simple model that also sees it, gets 2.384 / 2.394. No network clearly beats it: no proof that a network is needed.
- The rule keeps the simplest model that is not clearly worse than the best: GARCH and MLP for oil, MLP and MLP for both rivers.
- The rule was previewed on validation, then frozen before the test.
- One command does everything, from the data check to a one-page report. Each decision is saved with its reason and its numbers.
- Started from nothing, it trains the 160 oil networks and gives the same report in about 2 minutes.
- With a wrong price, it removes the day, says it, and gives no range.
- Range: holds 76 to 78 % of the time (goal 80 %), but fails on sudden jumps.
- **New river, DE215050: 0 lines changed in the agent**, only a short card. NSE 0.978 at 1 day and 0.550 at 7 days.
- This river is easier: persistence already has 0.948 at 1 day (0.765 on the first river). The agent removes 58 % of its squared error (68 % on the first river).
- Its flood alert: 28 of 31 high days, but only 5 floods. "Already high today" catches 26.
- Oil alert: "high" catches 15 of 76 high days and 2 of 23 first days. It follows a crisis, it does not announce it.
- What we expect on the test periods was written before the runs, with what would confirm or contradict each choice (`report_notes.md`).

## To fill
- [ ] Test scores: oil
- [ ] Test scores: DE215050
- [ ] Does the test confirm the choices made on validation?

## Honest limits
- Two kinds of series only. A person still writes the card. The new river has the same file format, so it is the easy test.
- Both rivers were picked with a benchmark score from the test period: they are probably easier than average.
- Validation scores are a little optimistic: they were also used to stop training and choose settings.
- The rule favours simple models, and compares only with the best one.
- A past day is a replay: the model was chosen with all the validation years, also the later ones.
- Fixed after training: the agent does not learn from new data.
- Reasons say what the model uses, not real causes.

## Questions the teacher may ask
- Why does a simple model win? Because the data give no clear proof that a complex one is better.
- Where is the intelligence of the agent? In the automatic checks, choice, range and explanation. Every rule is written and can be tested. No LLM.
- How do you know there is no leak? Changing all future values changes no forecast.
- How is the test period protected? The agent refuses its days. The final script asks to type the name of the series, and refuses a second run.
- Why QLIKE? It punishes a risk forecast that is too low more than one that is too high.

## Figures to use
- River: observed against forecast, largest flood
- Agent: a good warning and a failure
- Oil: observed volatility and forecast, scores of all models
- The same agent on three cards: one diagram
