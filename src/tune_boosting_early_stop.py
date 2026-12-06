import pandas as pd

from src.config import (
    DRAWDOWN_THRESHOLD, EMBARGO, FEATURE_COLS, PROCESSED_DIR,
    TARGET_COL, TRAIN_END, TRAIN_START,
)
from src.evaluation import pr_auc
from src.experiments import positive_scores, save_results
from src.models import build_hist_gradient_boosting
from src.split import remove_last_dates, select_period, walk_forward_folds
from src.target import add_target


def select_boosting_iterations(
    fit: pd.DataFrame,
    learning_rate: float,
    max_depth: int,
    max_iter: int = 200,
) -> int:
    last_year = fit["date"].dt.year.max()
    stop_val = fit[fit["date"].dt.year == last_year]
    stop_fit = fit[fit["date"] < stop_val["date"].min()]
    stop_fit = remove_last_dates(stop_fit, EMBARGO)

    probe = build_hist_gradient_boosting(learning_rate, max_depth, max_iter)
    probe.set_params(
        early_stopping=True,
        scoring="average_precision",
        n_iter_no_change=10,
    )
    probe.fit(
        stop_fit[FEATURE_COLS],
        stop_fit[TARGET_COL],
        X_val=stop_val[FEATURE_COLS],
        y_val=stop_val[TARGET_COL],
    )

    # Exclude the score recorded before the first boosting iteration.
    return int(probe.validation_score_[1:].argmax()) + 1


def main() -> None:
    features = pd.read_csv(PROCESSED_DIR / "features.csv", parse_dates=["date"])
    train_features = select_period(features, TRAIN_START, TRAIN_END)
    train = add_target(train_features, threshold=DRAWDOWN_THRESHOLD)

    learning_rate = 0.05
    max_depth = 3
    rows = []

    for fit_idx, fold_val_idx in walk_forward_folds(train):
        fit = train.iloc[fit_idx]
        fold_val = train.iloc[fold_val_idx]
        best_iter = select_boosting_iterations(fit, learning_rate, max_depth)

        model = build_hist_gradient_boosting(learning_rate, max_depth, best_iter)
        model.fit(fit[FEATURE_COLS], fit[TARGET_COL])

        rows.append({
            "model": "hist_gradient_boosting_early_stop",
            "fold_year": fold_val["date"].dt.year.iloc[0],
            "stopping_year": fit["date"].dt.year.max(),
            "learning_rate": learning_rate,
            "max_depth": max_depth,
            "selected_iterations": best_iter,
            "fit_pr_auc": pr_auc(fit[TARGET_COL], positive_scores(model, fit, FEATURE_COLS)),
            "fold_pr_auc": pr_auc(
                fold_val[TARGET_COL], positive_scores(model, fold_val, FEATURE_COLS)
            ),
        })

    results = save_results(rows, "week3_boosting_early_stop.csv")
    print(results[["fold_year", "selected_iterations", "fit_pr_auc", "fold_pr_auc"]])
    print(f"\nMean CV PR-AUC: {results['fold_pr_auc'].mean():.6f}")
    print(f"CV PR-AUC std: {results['fold_pr_auc'].std(ddof=0):.6f}")
    print(f"Mean train-CV gap: {(results['fit_pr_auc'] - results['fold_pr_auc']).mean():.6f}")


if __name__ == "__main__":
    main()