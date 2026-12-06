import pandas as pd
from sklearn.ensemble import VotingClassifier

from src.config import DRAWDOWN_THRESHOLD, PROCESSED_DIR, TRAIN_END, TRAIN_START
from src.experiments import cross_validate, save_results
from src.models import build_logistic_l1, build_random_forest
from src.split import select_period, walk_forward_folds
from src.target import add_target


def build_ensemble() -> VotingClassifier:
    return VotingClassifier(
        estimators=[
            ("l1", build_logistic_l1(C=0.1)),
            ("rf", build_random_forest(
                max_depth=6,
                min_samples_leaf=80,
                max_features="sqrt",
            )),
        ],
        voting="soft",
    )


def main() -> None:
    features = pd.read_csv(PROCESSED_DIR / "features.csv", parse_dates=["date"])
    train_features = select_period(features, TRAIN_START, TRAIN_END)
    train = add_target(train_features, threshold=DRAWDOWN_THRESHOLD)
    folds = walk_forward_folds(train)

    scores = cross_validate(build_ensemble(), train, folds)
    gap = scores["fit_pr_auc_mean"] - scores["cv_pr_auc_mean"]

    save_results(
        [{"model": "soft_voting_l1_rf", **scores, "pr_auc_gap": gap}],
        "week3_ensemble_cv.csv",
    )

    print(f"Fold PR-AUC: {scores['fold_pr_auc']}")
    print(f"Mean CV PR-AUC: {scores['cv_pr_auc_mean']:.6f}")
    print(f"CV PR-AUC std: {scores['cv_pr_auc_std']:.6f}")
    print(f"Mean train-CV gap: {gap:.6f}")


if __name__ == "__main__":
    main()