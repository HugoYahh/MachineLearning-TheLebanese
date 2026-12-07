## Flaw 1 (Hugo): target threshold and B1 threshold chosen on the wrong data

- **AI output:** the AI-drafted project specification said to calibrate the drawdown threshold X "during the EDA", without restricting it to the training set. It also chose the B1 VIX threshold on the training set, while its own ML task section said decision thresholds are chosen on the validation set.
- **Problem:** calibrating X on all years uses the test period to define the target, which is leakage. Choosing the B1 and B2 thresholds on different data makes the baseline comparison unfair.
- **How it was caught:** re-reading the specification against the Lab 5 requirements at the start of week 2.
- **Fix:** X is chosen on the training set only (README §6, `config.py`). The B1 and B2 thresholds are both chosen on the validation set with the same cost rule (README §9). Both changes are listed in README §12.

## Flaw 2 (Hugo): ambiguous feature definition in the specification

- **AI output:** the specification listed the feature "distance to the 252-day high" without saying whether the high is the highest daily `high` or the highest close.
- **Problem:** the two definitions give different values, so the feature was not reproducible from the specification alone.
- **How it was caught:** while mapping each feature to the raw columns needed to compute it, before writing `features.py`.
- **Fix:** defined as close(t) / highest close over the last 252 days (t included) - 1, in `features.py` and README §5.

## Flaw 3 (Mathis): checking the remote branch before switching to local main

- **AI output:** The assistant recommended running `git switch main` after comparing my EDA branch with `origin/main`.
- **Problem:** `git switch main` checks out the local `main` branch. Its version of `src/config.py` differed from the one on my EDA branch, where I had an uncommitted edit.
- **How it was caught:** Git refused to switch because the checkout would have overwritten my local edit.
- **Fix:** I stashed only `src/config.py`, switched to `main`, and ran `git pull --ff-only origin main`. I checked the result with `git status -sb`.

## Flaw 4 (Chloé): leakage risk when wrapping the LSTM in the shared protocol

- **AI output:** the shared `cross_validate` in `experiments.py` passes a model only the feature columns and calls it per row. A naive LSTM built from those rows alone would order the data arbitrarily, mix different stocks in one sequence, and — if the scaler were fitted on all rows — use validation statistics at fit time.
- **Problem:** each of these is leakage: sequences could span the fold boundary or cross stocks, and a scaler fitted on all data leaks validation information into training. The kick-off had warned that LSTM sequences leak easily.
- **How it was caught:** checking the LSTM against `experiments.py`'s real interface and the kick-off's warning before trusting the first PR-AUC.
- **Fix:** the LSTM is wrapped in a scikit-learn estimator that also receives `ticker` and `date`; windows are built stock by stock, ordered by date and ending at day t; the scaler is fitted on the fitting rows only; the weights are trained only on fitting-period windows, the earlier history serving only as look-back at predict time. The gap between fitting-set and fold PR-AUC (0.393 vs 0.135) is reported as overfitting, not hidden.

## Flaw 5 (Chloé): comparing PR-AUC across years without normalising by prevalence

- **AI output:** the first error-analysis write-up concluded the model's skill was "concentrated in 2020", comparing each year's PR-AUC to the global no-skill level (0.089).
- **Problem:** PR-AUC's no-skill baseline equals the prevalence of the set it is computed on, and prevalence varies by year (0.043 in 2019, 0.166 in 2020, 0.057 in 2021). Comparing each year to one global baseline mistakes a higher base rate for higher skill. Normalised to each year's own prevalence, the lift is ×1.9 / ×1.7 / ×2.2 — actually lowest in 2020. The same mistake affected the calm-vs-agitated comparison.
- **How it was caught:** a teammate's review of the pull request.
- **Fix:** the year and regime conclusions in README §14 now compare PR-AUC to each group's own prevalence (its no-skill level), not the global one; the "skill concentrated in 2020" claim was removed.