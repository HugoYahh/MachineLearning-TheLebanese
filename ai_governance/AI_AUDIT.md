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