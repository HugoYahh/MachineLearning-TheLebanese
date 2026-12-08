import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from src.baselines import baseline_vix, build_baseline_logistic
from src.config import FEATURE_COLS, RESULTS_DIR, SEED, TARGET_COL
from src.evaluation import (
    alert_cost, choose_threshold, count_alert_errors, evaluate_fixed_predictions,
    f2_score, precision_and_recall, predict_alerts, recall_at_target_precision,
    roc_auc, target_precision,
)
from src.models import build_logistic_l1
from src.run_results import load_labelled
from src.split import split_by_date

FINAL_C = 0.1
N_BOOTSTRAP = 1000


def score_models(train, validation, holdout):
    # Fit on train, then return {model: (validation scores, holdout scores)}
    b2 = build_baseline_logistic().fit(train[FEATURE_COLS], train[TARGET_COL])
    final = build_logistic_l1(C=FINAL_C).fit(train[FEATURE_COLS], train[TARGET_COL])

    return {
        "B1": (np.array(baseline_vix(validation)), np.array(baseline_vix(holdout))),
        "B2": (b2.predict_proba(validation[FEATURE_COLS])[:, 1],
               b2.predict_proba(holdout[FEATURE_COLS])[:, 1]),
        "final_l1": (final.predict_proba(validation[FEATURE_COLS])[:, 1],
                     final.predict_proba(holdout[FEATURE_COLS])[:, 1]),
    }


def evaluate_at_frozen_threshold(y, scores, threshold, min_precision, probabilities):
    # Metrics on the holdout set, with a threshold chosen beforehand on validation
    y_pred = predict_alerts(scores, threshold)
    precision, recall = precision_and_recall(y, y_pred)
    false_negatives, false_positives = count_alert_errors(y, y_pred)
    target_recall, target_reached = recall_at_target_precision(y, scores, min_precision)

    return {
        "threshold": threshold,
        "pr_auc": average_precision_score(y, scores),
        "roc_auc": roc_auc(y, scores),
        "precision": precision,
        "recall": recall,
        "f2": f2_score(y, y_pred),
        "cost": alert_cost(false_negatives, false_positives),
        "recall_at_target_precision": target_recall,
        "target_precision_reached": target_reached,
        "brier": brier_score_loss(y, scores) if probabilities else None,
    }


def bootstrap_by_date(holdout, scores, thresholds, n_bootstrap=N_BOOTSTRAP, seed=SEED):
    # Resample whole dates (all 40 stocks of a day together), with replacement.

    # Returns one row per bootstrap draw with each model's PR-AUC and cost.
    
    rng = np.random.default_rng(seed)
    y = holdout[TARGET_COL].to_numpy()
    dates = holdout["date"].to_numpy()
    unique_dates = np.unique(dates)
    rows_of_date = [np.flatnonzero(dates == day) for day in unique_dates]

    draws = []
    for _ in range(n_bootstrap):
        picked = rng.integers(0, len(unique_dates), len(unique_dates))
        rows = np.concatenate([rows_of_date[i] for i in picked])
        draw = {}
        for model, model_scores in scores.items():
            s = model_scores[rows]
            draw[f"{model}_pr_auc"] = average_precision_score(y[rows], s)
            fn, fp = count_alert_errors(y[rows], predict_alerts(s, thresholds[model]))
            draw[f"{model}_cost"] = alert_cost(fn, fp)
        draws.append(draw)
    return pd.DataFrame(draws)


def interval(values):
    # Mean and 95% percentile interval
    return values.mean(), np.percentile(values, 2.5), np.percentile(values, 97.5)


def by_year(holdout, scores):
    # PR-AUC of each model per year, next to the year's prevalence (no-skill level)
    rows = []
    for year, rows_of_year in holdout.groupby(holdout["date"].dt.year).groups.items():
        positions = holdout.index.get_indexer(rows_of_year)
        y = holdout[TARGET_COL].to_numpy()[positions]
        row = {"year": year, "prevalence": y.mean()}
        for model, model_scores in scores.items():
            pr_auc = average_precision_score(y, model_scores[positions])
            row[f"{model}_pr_auc"] = pr_auc
            row[f"{model}_lift"] = pr_auc / y.mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main(holdout_name="test"):
    train, validation, test = split_by_date(load_labelled())
    holdout = test if holdout_name == "test" else validation
    y_val = validation[TARGET_COL].tolist()
    y_holdout = holdout[TARGET_COL].tolist()
    min_precision = target_precision(train[TARGET_COL])

    scores = score_models(train, validation, holdout)

    # 1. Thresholds chosen on validation, then frozen
    thresholds = {model: choose_threshold(y_val, val_scores.tolist())[0]
                  for model, (val_scores, _) in scores.items()}
    holdout_scores = {model: s for model, (_, s) in scores.items()}

    # 2. Point estimates on the holdout set
    results = {
        "B0": evaluate_fixed_predictions(y_holdout, [0] * len(holdout), min_precision),
        "Always alert": evaluate_fixed_predictions(y_holdout, [1] * len(holdout), min_precision),
    }
    for model, s in holdout_scores.items():
        results[model] = evaluate_at_frozen_threshold(
            y_holdout, s.tolist(), thresholds[model], min_precision,
            probabilities=(model != "B1"),
        )
    table = pd.DataFrame.from_dict(results, orient="index")

    # 3. Bootstrap confidence intervals, by date
    draws = bootstrap_by_date(holdout, holdout_scores, thresholds)
    draws["final_minus_B1_pr_auc"] = draws["final_l1_pr_auc"] - draws["B1_pr_auc"]
    draws["final_minus_B2_pr_auc"] = draws["final_l1_pr_auc"] - draws["B2_pr_auc"]
    draws["final_minus_B1_cost"] = draws["final_l1_cost"] - draws["B1_cost"]
    draws["final_minus_B2_cost"] = draws["final_l1_cost"] - draws["B2_cost"]
    intervals = pd.DataFrame(
        [interval(draws[col]) for col in draws.columns],
        index=draws.columns, columns=["mean", "ci_low", "ci_high"],
    )

    # 4. Per year
    years = by_year(holdout.reset_index(drop=True), holdout_scores)

    print(f"=== {holdout_name}: prevalence {np.mean(y_holdout):.4f} (no-skill PR-AUC) ===")
    print(table[["threshold", "pr_auc", "precision", "recall", "f2", "cost"]].round(4).to_string())
    print("\n=== Bootstrap by date: mean and 95% interval ===")
    print(intervals.round(4).to_string())
    print("\n=== By year ===")
    print(years.round(4).to_string(index=False))

    if holdout_name == "test":
        out = RESULTS_DIR / "metrics"
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "test_results.csv", index_label="model")
        intervals.to_csv(out / "test_bootstrap_intervals.csv", index_label="quantity")
        years.to_csv(out / "test_by_year.csv", index=False)
        print(f"\nSaved -> {out}/test_*.csv")


if __name__ == "__main__":
    main("test")
