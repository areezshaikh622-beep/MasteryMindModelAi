# MasteryMind AI Tutor

Adaptive study tutor built in PyTorch with three custom models and a Streamlit dashboard.

## Models & Measured Results

1. **Model 1 (`Model_1/fyenmind_grader.py`) — Encoder-only Transformer Regression**
   - Trained from scratch on `nkazi/SciEntsBank` and `nkazi/Beetle` (`5,485`-token WordPiece vocab, `seq_len=64`, `5` epochs, `MSELoss` + `AdamW`).
   - Unseen Answers (`test_ua`): `MSE 0.1600`, `MAE 0.3434`, Pearson `r = 0.425` (down from `0.4099` before fixing parentheses in `LayerNormalization.forward`).
   - Unseen Questions (`test_uq`): `MSE 0.1864`, `MAE 0.3732`, Pearson `r = 0.288`.
   - Unseen Domains (`test_ud`): `MSE 0.2254`, `MAE 0.4182`, Pearson `r = 0.034`.

2. **Model 2 (`Model_2/misconception_net.py`) — BiGRU Multi-Label Classifier**
   - Trained from scratch with `BCEWithLogitsLoss` (`Val BCE 0.4120` at epoch 5) plus `2,000` synthetic keyword/template rows.
   - `test_ua` per-label results (`threshold=0.5`): Buzzword Stuffing (`Acc 0.840`, `F1 0.425`), Missing Cause-and-Effect (`Acc 0.847`, `F1 0.493`), Incomplete Steps (`Acc 0.756`, `F1 0.307`), Direct Contradiction (`Acc 0.847`, `F1 0.318`).
   - Known limitation: reads only the student answer without the reference text, so fluent contradictions score low on single-sentence checks.

3. **Model 3 (`Model_3/mastery_lstm.py`) — Deep Knowledge Tracing LSTM**
   - Trained on simulated student-mastery trajectories (`1,280` train / `320` val, `8` epochs): `Val BCE 0.6464`, `Next-Step Acc 0.633`.
   - Sanity check on Concept 3: `P(Mastery) = 0.825` after repeated unassisted high scores vs. `0.578` after repeated hinted low scores.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
