from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import SEED
from src.experiments import (
    cross_validate, evaluate_finalist, load_experiment_data, save_results,
)


def build_pipeline(strategy, model):
    # Imputation, scaling, optional resampling, then the model.

    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),  # before SMOTE: it uses distances
    ]

    if strategy == "undersampling":
        steps.append(("sampler", RandomUnderSampler(random_state=SEED)))
    elif strategy == "smote":
        steps.append(("sampler", SMOTE(random_state=SEED)))

    steps.append(("model", model))
    return Pipeline(steps)


def logistic_strategies():
    # The four strategies applied to the logistic regression.
    return {
        "none": build_pipeline("none", LogisticRegression(max_iter=1000)),
        "class_weight": build_pipeline(
            "class_weight", LogisticRegression(class_weight="balanced", max_iter=1000)
        ),
        "undersampling": build_pipeline("undersampling", LogisticRegression(max_iter=1000)),
        "smote": build_pipeline("smote", LogisticRegression(max_iter=1000)),
    }


if __name__ == "__main__":
    train, validation, folds = load_experiment_data()

    rows = []
    for name, pipeline in logistic_strategies().items():
        cv = cross_validate(pipeline, train, folds)
        validation_results = evaluate_finalist(pipeline, train, validation)
        rows.append({"model": f"logistic_{name}", **cv, **validation_results})
        print(f"{name:<14} folds={cv['fold_pr_auc']}  "
              f"mean={cv['cv_pr_auc_mean']:.3f}  "
              f"val PR-AUC={validation_results['pr_auc']:.3f}  "
              f"cost={validation_results['cost']}  "
              f"Brier={validation_results['brier']:.3f}")

    save_results(rows, "imbalance_logistic.csv")
