import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss

from src.config import FEATURE_COLS, RESULTS_DIR, TARGET_COL
from src.evaluation import evaluate_scores, target_precision
from src.run_results import load_labelled
from src.split import split_by_date, walk_forward_folds


def load_experiment_data():
    # Train set, validation set and walk-forward folds.

    train, validation, _ = split_by_date(load_labelled())  
    folds = walk_forward_folds(train)
    return train, validation, folds


def positive_scores(model, table, features):
    # Score of the positive class (drawdown) for each row.
    return model.predict_proba(table[features])[:, 1]


def cross_validate(pipeline, train, folds, features=FEATURE_COLS):
    # Fit and score a pipeline on each walk-forward fold.

    # A fresh copy of the pipeline is fitted on each fold, so resampling
    # (SMOTE, undersampling) only ever sees the fitting rows of that fold.

    #It returns a dict with the PR-AUC of each fold on its validation year
    #, their mean and standard deviation, and the mean PR-AUC on the fitting rows
    #  to spot overfitting.
    
    fold_scores = []
    fit_scores = []

    for fit_positions, val_positions in folds:
        fit_rows = train.iloc[fit_positions]
        val_rows = train.iloc[val_positions]

        model = clone(pipeline)  # untrained copy, nothing leaks between folds
        model.fit(fit_rows[features], fit_rows[TARGET_COL])

        val_pr_auc = average_precision_score(
            val_rows[TARGET_COL], positive_scores(model, val_rows, features)
        )
        fit_pr_auc = average_precision_score(
            fit_rows[TARGET_COL], positive_scores(model, fit_rows, features)
        )
        fold_scores.append(val_pr_auc)
        fit_scores.append(fit_pr_auc)

    return {
        "fold_pr_auc": [round(score, 4) for score in fold_scores],
        "cv_pr_auc_mean": float(np.mean(fold_scores)),
        "cv_pr_auc_std": float(np.std(fold_scores)),
        "fit_pr_auc_mean": float(np.mean(fit_scores)),
    }


def evaluate_finalist(pipeline, train, validation, features=FEATURE_COLS):
    # Fit a finalist on the whole training set and evaluate it on validation.

    #The threshold is chosen on validation with the cost rule of
    #evaluation.py, so the metrics at that threshold are optimistic.
   
    model = clone(pipeline)
    model.fit(train[features], train[TARGET_COL])

    y_val = validation[TARGET_COL].tolist()
    scores = positive_scores(model, validation, features).tolist()

    results = evaluate_scores(y_val, scores, target_precision(train[TARGET_COL]))
    results.pop("cost_sensitivity")  
    results["brier"] = brier_score_loss(y_val, scores)
    return results


def save_results(rows, file_name):
    # Save one row per model in results/metrics/ and return the table.
    table = pd.DataFrame(rows).set_index("model")
    output = RESULTS_DIR / "metrics" / file_name
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output)
    print(f"Saved -> {output}")
    return table


if __name__ == "__main__":
    # Example with B2: checks that the protocol runs end to end.
    from src.baselines import build_baseline_logistic

    train, validation, folds = load_experiment_data()
    b2 = build_baseline_logistic()

    cv = cross_validate(b2, train, folds)
    print("B2 walk-forward folds:", cv)

    finalist = evaluate_finalist(b2, train, validation)
    print("B2 on validation: PR-AUC", round(finalist["pr_auc"], 3),
          "| cost", finalist["cost"], "| Brier", round(finalist["brier"], 3))
