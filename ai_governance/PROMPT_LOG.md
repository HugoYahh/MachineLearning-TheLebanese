## Prompt 1 (Hugo): data download, function by function

- **Context:** start of the data module (`src/data_download.py`), after the target, features and split rules were fixed.
- **Prompt (verbatim, in French):** "Ok je commence ma phase 1, fonction par fonction, donne la structure vide, et explique ce que la fonction doit faire, et moi je code"
- **Translation:** "OK, I'm starting my phase 1, function by function. Give me the empty structure, explain what each function must do, and I'll write the code."
- **Why this framing:** we asked for an empty function signature and a specification only, so that the implementation stays ours and we understand every line for the oral defence.
- **Constraints set in the specification we received, checked against the `yfinance` documentation:** long format with one row per (date, ticker); `auto_adjust=True` passed explicitly because its default changed across `yfinance` versions; `end` date excluded by `yfinance`, so `2026-01-01` to include 2025-12-31; raise an error naming any ticker with no data; FRED data saved as a dated, frozen copy in `data/raw/`.
- **What we checked:** wrote `download_fred` ourselves, then checked that the output had 3 columns, the expected dates and no duplicates; the full download returned 4,276 trading days for each of the 40 tickers, from 2009-01-02 to 2025-12-31.

## Prompt 2 (Mathis): checking the local Git branches before Phase 4

- **Context:** Before starting Phase 4, I wanted to check that my local repository was up to date with GitHub.
- **Prompt:** "First, give me the commands to check that everything is up to date."
- **Why this framing:** I wanted commands I could run myself and use to understand the state of each branch before continuing.
- **What I checked:** After fetching from GitHub, I ran `git status -sb` and `git branch -vv`. My `mathis/phase-2-eda` branch matched its remote branch, while my local `main` was five commits behind `origin/main`. After updating `main`, I checked that `git status -sb` showed no `ahead` or `behind` count.

## Prompt 3 (Chloé): out-of-course LSTM wired into the shared protocol

- **Context:** week 3, after the shared `src/experiments.py` runner was merged; the out-of-course model (an LSTM) had to be evaluated exactly like the other models.
- **Prompt (verbatim, in French):** "donne le code de la partie A", after asking for an LSTM that plugs cleanly into `experiments.py` without leakage.
- **Translation:** "give me the code for part A" (the out-of-course model).
- **Why this framing:** I wanted the LSTM to reuse the team's `cross_validate` and `evaluate_finalist` functions, so its PR-AUC is comparable to the baselines and finalists on the same folds and the same validation threshold rule.
- **What I checked:** before writing the model, the AI read `experiments.py`, `evaluation.py`, `split.py`, `config.py` and `models.py` to match their signatures (an estimator with `fit`/`predict_proba` that `clone()` can copy). I checked that `python -m src.lstm_model` runs end to end, that the results file has the same columns as the other models, and that the LSTM beats the no-skill PR-AUC (0.089) but not the baselines — a result I kept rather than tuning it on the validation set.