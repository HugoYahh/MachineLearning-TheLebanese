import json

import pandas as pd

from src.config import (
    B2_FEATURES, DRAWDOWN_THRESHOLD, PROCESSED_DIR, RESULTS_DIR,
    TRAIN_END, TRAIN_START, VAL_END, VAL_START,
)
from src.evaluation import compare_baselines
from src.experiments import evaluate_finalist
from src.models import (
    build_hist_gradient_boosting, build_logistic_l1, build_random_forest,
)
from src.run_results import METRIC_COLS
from src.split import select_period
from src.target import add_target
from src.tune_boosting_early_stop import select_boosting_iterations
from src.tune_ensemble import build_ensemble


def main() -> None:
    features = pd.read_csv(PROCESSED_DIR / "features.csv", parse_dates=["date"])
    train = add_target(
        select_period(features, TRAIN_START, TRAIN_END),
        threshold=DRAWDOWN_THRESHOLD,
    )
    validation = add_target(
        select_period(features, VAL_START, VAL_END),
        threshold=DRAWDOWN_THRESHOLD,
    )
    print(f"Train: {len(train):,} rows | Validation: {len(validation):,} rows")

    metrics_dir = RESULTS_DIR / "metrics"
    tuning = pd.read_csv(metrics_dir / "week3_tuning_results.csv")
    winners = (
        tuning.sort_values("cv_pr_auc_mean", ascending=False)
        .drop_duplicates("model")
        .set_index("model")
    )

    l1_params = json.loads(winners.loc["logistic_l1", "parameters"])
    rf_params = json.loads(winners.loc["random_forest", "parameters"])
    boosting_rounds = select_boosting_iterations(
        train, learning_rate=0.05, max_depth=3
    )
    print(f"Boosting iterations selected using 2018: {boosting_rounds}")

    models = {
        "logistic_l1": build_logistic_l1(**l1_params),
        "random_forest": build_random_forest(**rf_params),
        "hist_gradient_boosting_early_stop": build_hist_gradient_boosting(
            learning_rate=0.05, max_depth=3, max_iter=boosting_rounds,
        ),
        "soft_voting_l1_rf": build_ensemble(),
    }

    baselines = pd.DataFrame.from_dict(
        compare_baselines(train, validation, B2_FEATURES), orient="index"
    ).loc[["B0", "B1", "B2"], METRIC_COLS]

    finalists = pd.DataFrame.from_dict(
        {
            name: evaluate_finalist(model, train, validation)
            for name, model in models.items()
        },
        orient="index",
    )

    cv_columns = ["cv_pr_auc_mean", "cv_pr_auc_std"]
    cv = winners.loc[["logistic_l1", "random_forest"], cv_columns].copy()

    early_stop = pd.read_csv(metrics_dir / "week3_boosting_early_stop.csv")
    cv.loc["hist_gradient_boosting_early_stop"] = [
        early_stop["fold_pr_auc"].mean(),
        early_stop["fold_pr_auc"].std(ddof=0),
    ]

    ensemble_cv = pd.read_csv(metrics_dir / "week3_ensemble_cv.csv").set_index("model")
    cv.loc["soft_voting_l1_rf"] = ensemble_cv.loc["soft_voting_l1_rf", cv_columns]

    results = pd.concat([baselines, finalists.join(cv)])
    results.index.name = "model"
    output = metrics_dir / "week3_finalist_results.csv"
    results.to_csv(output)

    columns = ["cv_pr_auc_mean", "pr_auc", "precision", "recall", "cost"]
    print("\nValidation results (2019–2021):")
    print(results[columns].round(4).to_string())
    print(f"\nSaved -> {output}")


if __name__ == "__main__":
    main()