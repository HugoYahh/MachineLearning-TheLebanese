# Contributions

| Module | Owner | Files | Main work |
|---|---|---|---|
| 1. Data | Hugo | `src/data_download.py`, `data/raw/` | Yahoo Finance and FRED download, frozen snapshot |
| 2. Preprocessing, features and leakage control | Hugo | `src/config.py`, `src/data_cleaning.py`, `src/features.py`, `src/target.py`, `src/split.py`, `tests/test_leakage.py` | Data quality checks, FRED alignment, features, target, chronological split, embargo, walk-forward folds, leakage tests |
| 3. EDA, baselines and evaluation | Mathis | `src/baselines.py`, `src/evaluation.py`, README §6 | Training-set EDA, choice of X, B0/B1/B2, metrics, threshold and cost rules |
| 4. Results and review | Chloé | `src/run_results.py`, `results/metrics/`, README §10 | Baseline runs, results table, cost sensitivity, interpretation, pull request reviews and merges |

**Change from the kick-off plan:** the kick-off gave data and EDA to Chloé. In practice, Hugo did the download, Mathis the EDA and Chloé the results. Each owner can explain the code of their module.