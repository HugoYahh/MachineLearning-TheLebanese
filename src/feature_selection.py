from functools import partial

import pandas as pd
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_COLS, SEED, TARGET_COL
from src.experiments import (
    cross_validate, evaluate_finalist, load_experiment_data, save_results,
)

MARKET_FEATURES = ["vix", "vix_chg_5d", "t10y2y"]  # same value for every stock on a day
STOCK_FEATURES = [col for col in FEATURE_COLS if col not in MARKET_FEATURES]


def logistic():
    # The B2 model: balanced logistic regression
    return LogisticRegression(class_weight="balanced", max_iter=1000)


def with_selector(selector=None):
    #Imputation, scaling, optional selection step, then the logistic regression
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),  # before L1 and RFE: they compare coefficients
    ]
    if selector is not None:
        steps.append(("selector", selector))
    steps.append(("model", logistic()))
    return Pipeline(steps)


def selection_pipelines():
    #One pipeline per (method, setting)
    mutual_info = partial(mutual_info_classif, random_state=SEED)
    pipelines = {"all_features": with_selector()}

    for k in [3, 5, 7]:
        pipelines[f"filter_mi_k{k}"] = with_selector(SelectKBest(mutual_info, k=k))

    for k in [3, 5, 7]:
        pipelines[f"wrapper_rfe_k{k}"] = with_selector(
            RFE(logistic(), n_features_to_select=k)
        )

    for c in [0.0003, 0.001, 0.003]:
        l1 = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=c,
                                class_weight="balanced", random_state=SEED)
        pipelines[f"embedded_l1_C{c}"] = with_selector(SelectFromModel(l1))

    return pipelines


def kept_features(pipeline, train):
    # Features kept by the selection step when fitted on the whole train
    pipeline.fit(train[FEATURE_COLS], train[TARGET_COL])
    if "selector" not in pipeline.named_steps:
        return FEATURE_COLS
    mask = pipeline.named_steps["selector"].get_support()
    return [col for col, kept in zip(FEATURE_COLS, mask) if kept]


def fold_permutation_importance(train, folds):
    # Mean drop in PR-AUC when one feature is shuffled, on each fold's validation year
    drops = []
    for fit_positions, val_positions in folds:
        fit_rows = train.iloc[fit_positions]
        val_rows = train.iloc[val_positions]

        model = with_selector().fit(fit_rows[FEATURE_COLS], fit_rows[TARGET_COL])
        result = permutation_importance(
            model, val_rows[FEATURE_COLS], val_rows[TARGET_COL],
            scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=-1,
        )
        drops.append(pd.Series(result.importances_mean, index=FEATURE_COLS))

    return pd.concat(drops, axis=1).mean(axis=1).sort_values(ascending=False)


if __name__ == "__main__":
    train, validation, folds = load_experiment_data()

    # 1. Selection methods, compared on the folds only
    print("=== Selection methods (walk-forward folds) ===")
    rows = []
    for name, pipeline in selection_pipelines().items():
        cv = cross_validate(pipeline, train, folds)
        kept = kept_features(pipeline, train)
        rows.append({"model": name, **cv, "n_features": len(kept),
                     "features": ", ".join(kept)})
        print(f"{name:<22} mean={cv['cv_pr_auc_mean']:.4f}  std={cv['cv_pr_auc_std']:.4f}  "
              f"kept={len(kept)}: {', '.join(kept)}")
    save_results(rows, "week3_feature_selection.csv")

    # 2. Permutation importance of the full model, on each fold's validation year
    print("\n=== Permutation importance (mean PR-AUC drop over the 4 folds) ===")
    importance = fold_permutation_importance(train, folds)
    print(importance.round(4).to_string())
    save_results(
        [{"model": feature, "pr_auc_drop": drop} for feature, drop in importance.items()],
        "week3_permutation_importance.csv",
    )

    # 3. Ablation: which group carries the signal? Folds AND validation.
    print("\n=== Ablation by feature group ===")
    rows = []
    for name, features in [("all_features", FEATURE_COLS),
                           ("market_only", MARKET_FEATURES),
                           ("stock_only", STOCK_FEATURES)]:
        cv = cross_validate(with_selector(), train, folds, features=features)
        val = evaluate_finalist(with_selector(), train, validation, features=features)
        rows.append({"model": name, **cv, **val})
        print(f"{name:<13} folds mean={cv['cv_pr_auc_mean']:.4f}  "
              f"val PR-AUC={val['pr_auc']:.4f}  cost={val['cost']}")
    save_results(rows, "week3_feature_groups.csv")
