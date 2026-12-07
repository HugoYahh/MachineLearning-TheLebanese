import json

import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.config import (
    DRAWDOWN_THRESHOLD,
    PROCESSED_DIR,
    TRAIN_END,
    TRAIN_START,
)
from src.experiments import cross_validate, save_results
from src.model_grids import (
    HIST_GRADIENT_BOOSTING_GRID,
    LOGISTIC_L1_GRID,
    RANDOM_FOREST_GRID,
)
from src.models import (
    build_hist_gradient_boosting,
    build_logistic_l1,
    build_random_forest,
)
from src.split import select_period, walk_forward_folds
from src.target import add_target


MODEL_GRIDS = [
    ("logistic_l1", build_logistic_l1, LOGISTIC_L1_GRID),
    ("random_forest", build_random_forest, RANDOM_FOREST_GRID),
    (
        "hist_gradient_boosting",
        build_hist_gradient_boosting,
        HIST_GRADIENT_BOOSTING_GRID,
    ),
]


def main() -> None:
    features = pd.read_csv(PROCESSED_DIR / "features.csv", parse_dates=["date"])
    train_features = select_period(features, TRAIN_START, TRAIN_END)
    train = add_target(train_features, threshold=DRAWDOWN_THRESHOLD)
    folds = walk_forward_folds(train)

    rows = []
    for name, build_model, grid in MODEL_GRIDS:
        configurations = ParameterGrid(grid)

        for number, params in enumerate(configurations, start=1):
            print(f"{name} {number}/{len(configurations)}: {params}", flush=True)

            scores = cross_validate(build_model(**params), train, folds)
            gap = scores["fit_pr_auc_mean"] - scores["cv_pr_auc_mean"]
            rows.append({
                "model": name,
                "parameters": json.dumps(params, sort_keys=True),
                **scores,
                "pr_auc_gap": gap,
            })

            print(
                f"  CV PR-AUC: {scores['cv_pr_auc_mean']:.4f} "
                f"| std: {scores['cv_pr_auc_std']:.4f} "
                f"| train-CV gap: {gap:.4f}",
                flush=True,
            )

    results = save_results(rows, "week3_tuning_results.csv")
    ranked = results.sort_values("cv_pr_auc_mean", ascending=False)
    winners = ranked[~ranked.index.duplicated(keep="first")]

    print("\nBest configuration per family:")
    print(winners[["parameters", "cv_pr_auc_mean", "cv_pr_auc_std", "pr_auc_gap"]])


if __name__ == "__main__":
    main()