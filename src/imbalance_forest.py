from sklearn.ensemble import RandomForestClassifier

from src.config import SEED
from src.experiments import (
    cross_validate, evaluate_finalist, load_experiment_data, save_results,
)
from src.imbalance import build_pipeline


def forest(class_weight=None):
    #Best Random Forest from week3_tuning_results.csv
    return RandomForestClassifier(
        n_estimators=100, max_depth=6, min_samples_leaf=80, max_features="sqrt",
        class_weight=class_weight, random_state=SEED, n_jobs=-1,
    )


def forest_strategies():
    return {
        "none": build_pipeline("none", forest()),
        "class_weight": build_pipeline("class_weight", forest("balanced")),
        "undersampling": build_pipeline("undersampling", forest()),
        "smote": build_pipeline("smote", forest()),
    }


if __name__ == "__main__":
    train, validation, folds = load_experiment_data()

    rows = []
    for name, pipeline in forest_strategies().items():
        cv = cross_validate(pipeline, train, folds)
        validation_results = evaluate_finalist(pipeline, train, validation)
        rows.append({"model": f"forest_{name}", **cv, **validation_results})
        print(f"{name:<14} folds={cv['fold_pr_auc']}  "
              f"mean={cv['cv_pr_auc_mean']:.3f}  "
              f"fit={cv['fit_pr_auc_mean']:.3f}  "
              f"val PR-AUC={validation_results['pr_auc']:.3f}  "
              f"cost={validation_results['cost']}  "
              f"Brier={validation_results['brier']:.3f}")

    save_results(rows, "imbalance_forest.csv")
