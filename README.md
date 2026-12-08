# Predicting Short-Term Drawdowns of US Large-Cap Stocks

An imbalanced classification problem.
Machine Learning Project, ESILV A4 Financial Engineering, 2026-2027.

**Team:** Chloé Choueiry, Hugo Clauzon, Mathis Henry

**Research question:** Using only information available at day *t*, can a model identify the stocks that will suffer a drawdown of at least X% within the next 5 trading days, better than simple baselines, while handling class imbalance without data leakage?

---

## 1. How to Run

Python version: 3.14.8

```bash
pip install -r requirements.txt
python3 -m src.data_cleaning
python3 -m src.features
python3 -m src.run_results
python3 -m pytest
```

## 2. Repository Structure

| Path | Content |
|---|---|
| `src/` | Source code |
| `notebooks/` | Exploratory data analysis |
| `tests/` | Leakage tests |
| `data/raw/` | Frozen data snapshot |
| `data/processed/` | Clean dataset |
| `results/` | Metrics and figures |
| `ai_governance/` | Contributions, prompt log, AI audit |
| `report/` | Final report |

## 3. Data

| Source | Content |
|---|---|
| Yahoo Finance (`yfinance`) | Daily adjusted OHLCV |
| FRED `VIXCLS` | VIX index |
| FRED `T10Y2Y` | 10Y minus 2Y Treasury spread |

- **Snapshot date:** 2026-11-27
- **Download period:** 2009-01-01 to 2025-12-31. 2009 is only a warm-up year for the 252-day window; modelling starts in 2010.
- **Stock universe and selection criteria:** 40 US large caps covering the 11 GICS sectors (3 to 4 stocks per sector), each with a complete daily history since 2009. The list was fixed in `config.py` before any model was run.
- **Final size:** 160,760 labelled rows (40 tickers × 4,019 trading days, from 2010-01-04 to 2025-12-23), with 10 features plus date, ticker, sector, close and the target.

## 4. Data Cleaning

| Issue found | Number of cases | Treatment | Justification |
|---|---|---|---|
| Duplicates, missing values, missing stock-days | 0 | None | Missing days are checked against the dates observed across all stocks |
| Non-positive prices, negative or zero volumes | 0 | None | No issue detected |
| Incoherent high/low prices | 0 | None | Relative tolerance of 1e-6 |
| Daily moves above 25% | 14 | Kept | No correction without evidence of a data error; most occur in early 2009 |
| Missing T10Y2Y on trading days | 32 | Forward-fill | Uses earlier observations only |
| Missing VIX on trading days | 0 | None | No issue detected |

## 5. Features and Target

| Feature | Definition |
|---|---|
| `ret_1d`, `ret_5d`, `ret_22d` | close(t) / close(t-n) - 1 |
| `park_vol_5d`, `park_vol_22d` | Square root of the n-day mean of ln(high/low)² / (4 ln 2), daily scale |
| `dist_high_252d` | close(t) / highest close over the last 252 days (t included) - 1 |
| `volume_ratio_20d` | volume(t) / mean volume over the last 20 days (t included) |
| `vix` | VIX value dated t, forward-filled if missing |
| `vix_chg_5d` | vix(t) - vix(t-5), in points |
| `t10y2y` | 10Y-2Y Treasury spread dated t, forward-filled if missing |

**Target:** y = 1 if the lowest close from t+1 to t+5 is at most (1 - X) × close(t), else y = 0. Rows without 5 future trading days are removed. X is selected using the training set only.


## 6. Exploratory Data Analysis (training set only)

Run `python3 -m src.eda` after generating `data/processed/features.csv` to reproduce the statistics below.

- **Class distribution for each candidate X:** On the training set, a 5% threshold yielded 5,332 positive observations out of 90,360 (5.90%), compared with 2,165 (2.40%) at 7%.
- **Prevalence over time and across tickers:** In 2017, the year with the fewest positives, the 5% threshold yielded 220 positives compared with 57 at 7%. For Coca-Cola (KO), the counts were 36 and 4, respectively.
- **Missing values:** None of the ten features had missing values in the 90,360 training observations.
- **Outliers:** Using the 1.5 × IQR rule, 7.39% of observations were flagged for the five-day VIX change, 5.55% for the one-day return, and 5.49% for the VIX level. No observations were flagged for the 10Y–2Y Treasury spread. All flagged values were retained at this stage.
- **Correlations and VIF:** The strongest pairwise correlation was between the 5-day and 22-day Parkinson volatility estimates (0.81). Their VIFs were 3.56 and 4.16, respectively. All VIFs were below 5, so we retained all ten features for the initial logistic regression baseline.
- **Chosen threshold X and justification:** We selected X = 5% using only the 2010–2018 training set. It provided about 2.5 times as many positive observations as the 7% threshold while keeping the positive class rare (5.90%).

## 7. Data Split and Leakage Control

| Set | Period | Rows | Positive rate | Role |
|---|---|---|---|---|
| Train | 2010-01-04 to 2018-12-21 | 90,360 | 5.90% | Fit models |
| Validation | 2019-01-02 to 2021-12-23 | 30,080 | 8.9% | Tuning and threshold choice |
| Test | 2022-01-03 to 2025-12-23 | 39,920 | not reported yet | Final evaluation, used once |

- **Prevalence shift:** The positive rate rises from 5.90% on train to 8.9% on validation. The validation window (2019–2021) includes 2020, the COVID crash, which mechanically increased the number of drawdowns.
- **Embargo:** The last 5 trading dates of the train and validation sets are removed, because their labels use prices from the next period.
- **Walk-forward folds:** 4 expanding-window folds inside the training set, each validated on one year (2015 to 2018), with a 5-trading-day embargo.
- **Preprocessing fitted on training data only:** The clean dataset is neither scaled nor winsorized. For B2, median imputation and standardisation sit inside a scikit-learn `Pipeline`, fitted on the training set only and then applied to the validation set. No feature has missing values, so the imputer is only a safeguard.
- **Leakage tests:** `tests/test_leakage.py` (8 tests, run with `python3 -m pytest`) checks that: features at date t do not change when future rows are removed; rolling windows do not mix stocks; the target, close, date and ticker are never model features; FRED gaps are filled with the previous value only; the label uses exactly days t+1 to t+5; rows without 5 future days are removed instead of being set to 0; train, validation, test and every walk-forward fold are separated by at least 5 trading days. These tests cover these cases only: they do not prove that no other leakage exists.

## 8. Baselines

| Model | Description | Features | Why this baseline |
|---|---|---|---|
| B0 | Always predicts "no drawdown" | None | Shows why accuracy is misleading on imbalanced data |
| B1 | Alert when the VIX is above a threshold chosen on the validation set (5:1 cost rule) | `vix` | Simple market-stress rule a practitioner could use without ML |
| B2 | Logistic regression with `class_weight="balanced"`, median imputation and scaling in a `Pipeline` | All 10 features | Simplest learned model; the reference for the week 3 models |

## 9. Evaluation Protocol

- **Cost assumption and justification:** A missed drawdown (FN) costs 5 and a false alarm (FP) costs 1. We consider a missed loss more harmful than an unnecessary alert. This is a modelling assumption, not an estimate from data. Ratios of 3:1 and 10:1 are tested as a sensitivity analysis; 5:1 remains the main setting.
- **Threshold selection rule:** For B1 and B2, the threshold minimises 5·FN + FP on the validation set. In case of a tie, the highest threshold is kept. The sensitivity analysis applies the same rule with each ratio.
- **Target precision rule:** Twice the training prevalence, computed once X is chosen and before running the models. If a model never reaches it, recall is reported as 0 (target not reached). We must be twice as good as random alerts.
- **Metrics:** PR-AUC (primary), recall at target precision, F2, ROC-AUC (secondary). Precision, recall, accuracy and cost are also reported. Models are compared with the "never alert" (B0) and "always alert" costs.

## 10. Initial Results (validation set)

No-skill PR-AUC (validation prevalence): 0.089

| Model | Threshold | PR-AUC | Recall at target precision | F2 | ROC-AUC | Precision | Recall | Accuracy | Cost |
|---|---|---|---|---|---|---|---|---|---|
| B0 | — | 0.089 | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 0.911 | 13395 |
| B1 | 31.23 | 0.259 | 0.700 | 0.315 | 0.673 | 0.276 | 0.326 | 0.864 | 11317 |
| B2 | 0.790 | 0.261 | 0.876 | 0.393 | 0.739 | 0.301 | 0.426 | 0.861 | 10340 |
| Always alert | — | 0.089 | 0.000 | 0.328 | 0.500 | 0.089 | 1.000 | 0.089 | 27401 |

*Metrics computed at a threshold selected on the validation set are optimistic.*

**Sensitivity to the cost ratio:**

| Ratio (FN:FP) | B1 threshold | B1 cost | B2 threshold | B2 cost |
|---|---|---|---|---|
| 3:1 | 47.30 | 7093 | 0.896 | 7188 |
| 5:1 | 31.23 | 11317 | 0.790 | 10340 |
| 10:1 | 24.52 | 18500 | 0.657 | 17543 |

**Interpretation:** Accuracy is a trap here: B0 never alerts, scores 91%, and still misses every drawdown. So we look at PR-AUC and cost instead. Both B1 and B2 beat the no-skill level (0.089), so there is real signal. On PR-AUC, the primary metric, B1 and B2 are essentially tied (0.259 vs 0.261). B2 only pulls ahead on cost (10340 vs 11317) and on recall at the target precision, reaching 0.88 against B1's 0.70 — but that target precision is only 11.8% (twice the 5.90% training prevalence), so this recall is measured at a deliberately low precision bar. These numbers are also optimistic, since the threshold was tuned on the validation set. The real test comes later, on the test set.

## 11. Limitations

- **Survivorship bias:** the 40 stocks are today's large caps. Companies that collapsed or were delisted since 2010 are excluded, which can understate the frequency of drawdowns and overstate performance.
- **Prevalence shift:** the validation period includes the 2020 COVID crash (8.9% positives vs 5.90% on train), so validation results may not reflect calmer years.
- **Cost assumption:** the 5:1 ratio between a missed drawdown and a false alarm is a modelling choice, not an estimate. The 3:1 and 10:1 sensitivity analysis shows how the thresholds move.
- **Optimistic validation scores:** thresholds are chosen on the validation set, so metrics at those thresholds are optimistic. Only the test set, used once, gives an unbiased estimate.
- **Overlapping labels:** consecutive days of the same stock share most of their 5-day future window, and the 40 stocks move together on the same day. Observations are not independent, which matters for confidence intervals.
- **Data timing:** FRED values dated t are assumed to be known at day t. Some series are published with a delay, so this may be slightly optimistic.
- **Scope:** 40 US large caps only; results may not transfer to small caps or other markets.

## 12. Changes Since Kick-off

| Topic | Kick-off document | Current choice | Reason |
|---|---|---|---|
| B1 threshold | Chosen on the training set | Chosen on the validation set | Same selection rule as B2 |
| Cost ratio | Cost-aware threshold, no ratio given | 5:1 (3:1 and 10:1 as sensitivity) | Make the decision rule explicit |
| Target precision | Recall at fixed precision, no value given | Twice the training prevalence | Set the rule before seeing model results |
| Target definition | Not written | y = 1 if the lowest close from t+1 to t+5 is at most (1 - X) × close(t) | Required in the dataset description |
| Threshold X | Calibrated during EDA, period not specified | Chosen on the training set only (X = 5%) | Avoid using validation or test data to define the target |
| Features | Not listed | The 10 features of §5 | Reproducibility |
| Embargo | Not mentioned | 5 trading days removed at the end of train and validation, and inside each fold | Labels look 5 days ahead, so they would leak into the next period |
| Training folds | "Training folds", construction not specified | 4 expanding walk-forward folds, one validation year each (2015 to 2018) | Respect time order |
| Warm-up | Not mentioned | Download starts in 2009, modelling in 2010 | Fill the 252-day window |
| Schedule | Download, EDA and choice of X in week 1 | Done in week 2 | Data pipeline had to be built first |

## 13. Next Steps

- Compare imbalance strategies (class weights, undersampling, SMOTE), applied inside the training folds only.
- Train L1-logistic regression, Random Forest and Gradient Boosting, with feature selection (Lab 4 methods) and tuning on the walk-forward folds.
- Add a model outside the course scope (LSTM, Fischer and Krauss, 2018) and an ensemble of the best models.
- Error analysis by market regime, year, sector and stock; bootstrap confidence intervals by date.
- Final evaluation on the test set, used once.

## 14. Experiments (week 3)

**Reproducing.** The out-of-course model uses TensorFlow, which has no build for Python 3.14/3.15, so it was run in a separate Python 3.12 virtual environment (`matplotlib` is also required for the figures). From that environment:

```
pip install tensorflow pandas numpy scikit-learn matplotlib
python -m src.lstm_model        # trains the LSTM, writes results/metrics/week3_lstm_results.csv
python -m src.error_analysis    # error analysis, writes results/figures/ and error_feature_profile.csv
```
### Model tuning and ensemble

Hyperparameters were selected using mean PR-AUC over four expanding-window
folds within the 2010–2018 training period. We tested 21 fixed configurations,
a chronological early-stopping variant for HistGradientBoosting, and an
equal-weight soft-voting ensemble of logistic L1 and Random Forest.

```bash
python3 -m src.tune_models
python3 -m src.tune_boosting_early_stop
python3 -m src.tune_ensemble
python3 -m src.compare_finalists
```

The ensemble achieved the highest mean fold PR-AUC (0.1594), followed by
Random Forest (0.1560). On the 2019–2021 validation set, logistic L1 was the
strongest new model and performed almost identically to B2: PR-AUC of
0.2609 versus 0.2610 and cost of 10,339 versus 10,340. The ensemble's
fold advantage did not carry over to validation, where its PR-AUC was 0.2172.

The full validation comparison is in
[`results/metrics/week3_finalist_results.csv`](results/metrics/week3_finalist_results.csv).
Alert thresholds were selected on validation by minimising `5 × FN + FP`.
The 2022–2025 test set remains reserved for week 4.

### Out-of-course model: LSTM (Fischer and Krauss, 2018)

Our out-of-course model is a Long Short-Term Memory (LSTM) network, following Fischer and Krauss (2018), who apply LSTMs to daily S&P 500 data to predict short-term stock movements — the same setting as ours. An LSTM reads a stock's recent days as an ordered sequence and carries a hidden state through gates that decide which past information to keep or drop, so it can model how a drawdown builds up over time instead of treating each day independently. We feed each stock a window of its last 20 trading days, built stock by stock and ending at day t, with the scaler fitted on the training set only, so no future information enters the sequence. The network is wrapped in a scikit-learn estimator so it runs through the shared protocol (clone, fit, predict_proba) exactly like the other models.

**Results.** On the 4 walk-forward folds the LSTM reaches a mean PR-AUC of 0.135 (std 0.042); on the validation set, 0.142 (cost 12 824, Brier 0.248). It beats the no-skill level (0.089) but stays well below B1 (0.259) and B2 (0.261), and below the tree finalists. The gap between the fitting-set PR-AUC (0.393) and the fold PR-AUC (0.135) shows the network overfits: with only ~5 300 positives over 40 stocks, a 20-day window and no heavy tuning, the sequence structure adds little over the VIX-driven signal the simpler models already capture. Consistent with Fischer and Krauss, who note the LSTM edge is fragile and shrinks after costs, we report it as an honest negative result rather than a winning model.

### Error analysis (validation set, best model)

The best finalist on the walk-forward folds is the soft-voting ensemble (L1 logistic + random forest). On validation it reaches a PR-AUC of 0.217 (bootstrap mean 0.219, 95% CI [0.181, 0.261], resampling trading **dates** rather than rows, because the 40 stocks of one day are correlated). Four patterns stand out:

- **By year.** Raw PR-AUC is highest in 2020 (0.278), but only because 2020 has the most drawdowns (prevalence 0.166). Measured against each year's own no-skill level (its prevalence), the lift is similar across years and in fact lowest in 2020: ×1.9 in 2019 (0.084 / 0.043), ×1.7 in 2020 (0.278 / 0.166), ×2.2 in 2021 (0.126 / 0.057). The model is not more skilful in the crisis year; it simply has more positives to find.
- **By regime.** The same correction applies: raw PR-AUC is higher on high-VIX days (0.253) than calm days (0.117), but agitated days carry twice the base rate (prevalence 0.122 vs 0.056). The lift over each regime's no-skill level is almost identical (≈×2.1 either way), so the apparent stress advantage is a prevalence effect, not extra skill. At the single cost-chosen threshold the model does alert far less in calm markets, missing 732 of 842 drawdowns there.
- **By sector and stock — it over-alerts on volatile names.** Energy and Materials produce the most false alarms (590 and 645); Freeport (FCX) alone raises 526 false alarms for only 8 missed drawdowns.
- **Error mechanism.** False alarms occur at a high but falling VIX (mean 31.8) with the price already far below its 252-day high — stress already priced in. Missed drawdowns occur at a normal, rising VIX (mean 20.6) near recent highs — drawdowns that start from calm. The model therefore tracks the VIX level more than it anticipates turning points.

Overall, the ensemble does not clearly beat B2 (0.261) on validation and its bootstrap interval overlaps the baselines. The complexity learned on the calm 2015–2018 folds does not transfer to a COVID-heavy validation — a point to weigh before the single test-set evaluation in week 4.

### Feature selection (Lab 4) and feature groups

All selection steps sit inside the pipeline, so on each walk-forward fold the features are chosen with the fitting rows only. Model: the B2 logistic regression.

```bash
python3 -m src.feature_selection
python3 -m src.imbalance_forest
```

| Method | Setting | Features kept (fitted on full train) | Mean fold PR-AUC |
|---|---|---|---|
| None | all 10 features | 10 | 0.1500 |
| Filter (mutual information) | k = 3 / 5 / 7 | 3 / 5 / 7 | 0.1492 / 0.1465 / 0.1488 |
| Wrapper (RFE) | k = 3 / 5 / 7 | 3 / 5 / 7 | 0.1463 / 0.1501 / 0.1501 |
| Embedded (L1) | C = 0.0003 / 0.001 / 0.003 | 3 / 8 / 9 | 0.1459 / 0.1499 / 0.1496 |

No method improves on the full feature set: all scores lie within 0.005 of it, while the fold-to-fold standard deviation is about 0.047. We keep the 10 features. Every selection keeps at least one Parkinson volatility, and permutation importance on the fold validation years confirms that `park_vol_22d` carries most of the signal (mean PR-AUC drop 0.050, next `park_vol_5d` at 0.010).

**Market vs stock features.**

| Features | Mean fold PR-AUC (2015-2018) | Validation PR-AUC (2019-2021) | Validation cost |
|---|---|---|---|
| All 10 | 0.150 | 0.261 | 10340 |
| Market only (VIX, VIX change, T10Y2Y) | 0.076 | 0.260 | 11209 |
| Stock only (7 features) | 0.149 | 0.246 | 10533 |

In the calm 2015-2018 folds, market features alone are close to no skill and stock features carry the signal. In the 2019-2021 validation, which includes the COVID crash, market features alone almost match the full model. Stock-level volatility is useful in every regime; the VIX mainly helps in market-wide stress.

**Imbalance strategies on the Random Forest** (best tuned configuration: depth 6, 80 samples per leaf, `sqrt` features).

| Strategy | Mean fold PR-AUC | Fit PR-AUC | Validation PR-AUC | Cost | Brier |
|---|---|---|---|---|---|
| None | 0.142 | 0.287 | 0.179 | 12574 | 0.078 |
| Class weights | 0.157 | 0.288 | 0.176 | 12577 | 0.264 |
| Undersampling | 0.139 | 0.246 | 0.214 | 11619 | 0.274 |
| SMOTE | 0.141 | 0.280 | 0.153 | 12918 | 0.261 |

Unlike the logistic regression, class weights help the Random Forest on the folds, and in all four folds (paired comparison with no correction). Whatever the strategy, the Random Forest stays below the logistic regression on validation (0.261), and all corrections degrade calibration.


## 15. Final Model (frozen before the test set)

This section was committed **before** the test set was used, so the choice cannot depend on test results.

- **Final model:** L1-penalised logistic regression (`C = 0.1`, `class_weight="balanced"`, median imputation and scaling in a `Pipeline`), fitted on the training set (2010-2018) only.
- **Why this model:** on validation it has the best PR-AUC (0.261) and the lowest cost (10,339) of all finalists. The soft-voting ensemble had a slightly higher mean fold PR-AUC (0.159 vs 0.150), but the gap is much smaller than the fold-to-fold standard deviation (about 0.047) and it did not carry over to validation (0.217). The tree models overfit more (train-fold PR-AUC gap of about 0.13 vs 0.03). At `C = 0.1` the L1 penalty sets no coefficient to zero, so the final model is almost identical to B2.
- **Decision threshold:** chosen on validation with the 5:1 cost rule (0.789), applied unchanged to the test set. B1 and B2 keep their validation thresholds too.
- **Test protocol:** `python3 -m src.test_evaluation`, run once. It reports B0, B1, B2 and the final model, 95% bootstrap intervals resampling whole trading dates (1,000 draws), the paired differences between the final model and B1/B2, and PR-AUC per year next to each year's prevalence. Nothing is refitted or re-tuned after the test results.


## 16. Test Results (2022-2025, used once)

Run once with `python3 -m src.test_evaluation`, after the final model and all thresholds were frozen (§15). Test prevalence: 8.82% (no-skill PR-AUC).

| Model | Threshold (from validation) | PR-AUC | Precision | Recall | F2 | Cost (5·FN + FP) |
|---|---|---|---|---|---|---|
| B0 (never alert) | none | 0.088 | 0.000 | 0.000 | 0.000 | **17,610** |
| Always alert | none | 0.088 | 0.088 | 1.000 | 0.326 | 36,398 |
| B1 (VIX rule) | 31.23 | 0.119 | 0.099 | 0.043 | 0.048 | 18,224 |
| B2 (logistic) | 0.790 | 0.143 | 0.165 | 0.178 | 0.175 | 17,647 |
| Final (L1 logistic) | 0.789 | 0.143 | 0.165 | 0.179 | 0.176 | 17,649 |

**Bootstrap by date (1,000 draws, 95% intervals).**

| Quantity | Mean | 95% interval |
|---|---|---|
| Final PR-AUC | 0.144 | [0.128, 0.159] |
| B1 PR-AUC | 0.120 | [0.105, 0.137] |
| Final minus B1, PR-AUC | +0.023 | [+0.016, +0.031] |
| Final minus B1, cost | -582 | [-1,063, -108] |
| Final minus B2, PR-AUC | 0.000 | [0.000, 0.000] |

**PR-AUC by year, relative to each year's prevalence (lift).**

| Year | Prevalence | B1 lift | Final lift |
|---|---|---|---|
| 2022 | 14.2% | 0.98 | 1.24 |
| 2023 | 6.8% | 1.16 | 1.58 |
| 2024 | 5.8% | 0.93 | 1.27 |
| 2025 | 8.5% | 1.36 | 1.70 |

**Interpretation.**

- **There is real but weak ranking skill.** The final model's PR-AUC (0.143) is above the no-skill level (0.088), and its whole 95% interval stays above it. It beats the VIX rule B1 on PR-AUC and on cost, and both intervals of the difference exclude zero. It is indistinguishable from B2, as expected (§15).
- **The skill is much lower than on validation.** PR-AUC drops from 0.261 to 0.143, and the lift from about 2 per year on validation to 1.2-1.7 on test. Part of the validation score came from the 2020 crash and from thresholds tuned on the same data; the test set is the unbiased estimate.
- **At the frozen threshold, the alerts are not worth their cost.** With a 5:1 cost ratio, an alert pays off only if the probability of a drawdown behind it is above 1/(1+5) ≈ 16.7%. The final model's test precision is 16.5%, just below that break-even, so its cost (17,649) is the same as never alerting (17,610). The threshold chosen on the COVID-heavy validation period did not transfer to 2022-2025. We do not re-tune it on the test set.
- **The VIX alone does not generalise.** B1's lift is about 1 in 2022 and 2024, and its cost is worse than never alerting. Stock-level volatility carries the signal that remains (consistent with §14).

**Conclusion.** Using only information available at day t, the models rank stocks by drawdown risk better than chance and better than a VIX rule, but the signal is weak and the more complex models (Random Forest, Gradient Boosting, ensemble, LSTM) did not beat a regularised logistic regression. Under our cost assumption, the alert rule does not beat doing nothing on 2022-2025.
