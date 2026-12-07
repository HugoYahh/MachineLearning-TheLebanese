import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display needed, we only save files
import matplotlib.pyplot as plt
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
)

from src.config import B2_FEATURES, FEATURE_COLS, RESULTS_DIR, SEED, TARGET_COL
from src.run_results import load_labelled
from src.split import split_by_date
from src.baselines import (
    baseline_logistic_scores, baseline_vix, fit_baseline_logistic,
)
from src.evaluation import choose_threshold, predict_alerts
from src.models import (
    build_hist_gradient_boosting, build_logistic_l1, build_random_forest,
)

FINALIST_NAMES = [
    "logistic_l1", "random_forest",
    "hist_gradient_boosting_early_stop", "soft_voting_l1_rf",
]


# Model building and scoring
def build_finalists(train):
    """Rebuild the week-3 finalists exactly as compare_finalists.py does.

    Falls back to sensible defaults if the tuning files are missing, so the
    script still runs.
    """
    metrics_dir = RESULTS_DIR / "metrics"
    try:
        from src.tune_boosting_early_stop import select_boosting_iterations
        from src.tune_ensemble import build_ensemble

        tuning = pd.read_csv(metrics_dir / "week3_tuning_results.csv")
        winners = (
            tuning.sort_values("cv_pr_auc_mean", ascending=False)
            .drop_duplicates("model")
            .set_index("model")
        )
        l1_params = json.loads(winners.loc["logistic_l1", "parameters"])
        rf_params = json.loads(winners.loc["random_forest", "parameters"])
        rounds = select_boosting_iterations(train, learning_rate=0.05, max_depth=3)
        return {
            "logistic_l1": build_logistic_l1(**l1_params),
            "random_forest": build_random_forest(**rf_params),
            "hist_gradient_boosting_early_stop": build_hist_gradient_boosting(
                learning_rate=0.05, max_depth=3, max_iter=rounds,
            ),
            "soft_voting_l1_rf": build_ensemble(),
        }
    except Exception as error:  # tuning files or helpers unavailable
        warnings.warn(f"Falling back to default finalist parameters: {error}")
        return {
            "logistic_l1": build_logistic_l1(C=1.0),
            "random_forest": build_random_forest(
                max_depth=6, min_samples_leaf=80, max_features="sqrt",
            ),
            "hist_gradient_boosting_early_stop": build_hist_gradient_boosting(
                learning_rate=0.05, max_depth=3, max_iter=100,
            ),
        }


def validation_scores(train, validation):
    """Fit every model on train and return its positive-class scores on
    validation, as a dict {name: scores}."""
    scores = {}

    # Baselines a practitioner would use.
    scores["B1 (VIX rule)"] = np.asarray(baseline_vix(validation), dtype=float)
    b2 = fit_baseline_logistic(train, B2_FEATURES)
    scores["B2 (logistic)"] = np.asarray(
        baseline_logistic_scores(b2, validation, B2_FEATURES), dtype=float
    )

    # Week-3 finalists.
    for name, model in build_finalists(train).items():
        try:
            model.fit(train[FEATURE_COLS], train[TARGET_COL])
            scores[name] = model.predict_proba(validation[FEATURE_COLS])[:, 1]
        except Exception as error:
            warnings.warn(f"Skipping {name}: {error}")

    # Out-of-course model, only if tensorflow is installed.
    try:
        from src.lstm_model import LSTMClassifier, SEQUENCE_FEATURES
        lstm = LSTMClassifier()
        lstm.fit(train[SEQUENCE_FEATURES], train[TARGET_COL])
        scores["lstm"] = lstm.predict_proba(validation[SEQUENCE_FEATURES])[:, 1]
    except Exception as error:
        warnings.warn(f"LSTM curve skipped (tensorflow missing?): {error}")

    return scores


def pick_best_finalist(scores, y_true):
    """The best finalist, chosen on the walk-forward CV mean if available
    (never on validation), otherwise on validation PR-AUC as a fallback."""
    available = [name for name in FINALIST_NAMES if name in scores]
    try:
        table = pd.read_csv(
            RESULTS_DIR / "metrics" / "week3_finalist_results.csv", index_col="model"
        )
        ranked = (
            table.loc[[n for n in available if n in table.index], "cv_pr_auc_mean"]
            .sort_values(ascending=False)
        )
        if len(ranked):
            return ranked.index[0]
    except Exception:
        pass
    return max(available, key=lambda name: average_precision_score(y_true, scores[name]))


# Analyses
def group_pr_auc(frame):
    y = frame["y_true"].to_numpy()
    if y.sum() == 0:
        return np.nan
    return average_precision_score(y, frame["score"].to_numpy())


def breakdown(frame, by):
    """PR-AUC and error counts for each group of column `by`."""
    rows = []
    for key, group in frame.groupby(by):
        rows.append({
            by: key,
            "rows": len(group),
            "positives": int(group["y_true"].sum()),
            "pr_auc": round(group_pr_auc(group), 4),
            "false_alarms": int(group["fp"].sum()),
            "missed_drawdowns": int(group["fn"].sum()),
        })
    return pd.DataFrame(rows)


def bootstrap_pr_auc_by_date(frame, n_draws=1000, seed=SEED):
    """Resample whole trading days with replacement (dates are the
    independent unit, not rows)."""
    rng = np.random.default_rng(seed)
    dates = frame["date"].unique()
    positions = {date: idx.to_numpy() for date, idx in frame.groupby("date").groups.items()}
    y = frame["y_true"].to_numpy()
    s = frame["score"].to_numpy()

    aucs = []
    for _ in range(n_draws):
        drawn = rng.choice(dates, size=len(dates), replace=True)
        rows = np.concatenate([positions[date] for date in drawn])
        if y[rows].sum() == 0:
            continue
        aucs.append(average_precision_score(y[rows], s[rows]))
    aucs = np.asarray(aucs)
    return float(aucs.mean()), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))



# Figures
def save_pr_curves(scores, y_true, path):
    plt.figure(figsize=(7, 6))
    for name, values in scores.items():
        precision, recall, _ = precision_recall_curve(y_true, values)
        ap = average_precision_score(y_true, values)
        plt.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
    plt.axhline(y_true.mean(), linestyle="--", color="grey",
                label=f"No-skill ({y_true.mean():.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curves on validation")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_confusion_matrix(y_true, y_pred, name, path):
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No alert", "Alert"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["No drawdown", "Drawdown"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix - {name}")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_errors_by_sector(sector_table, path):
    table = sector_table.sort_values("missed_drawdowns")
    plt.figure(figsize=(7, 6))
    y = np.arange(len(table))
    plt.barh(y - 0.2, table["missed_drawdowns"], height=0.4, label="Missed drawdowns (FN)")
    plt.barh(y + 0.2, table["false_alarms"], height=0.4, label="False alarms (FP)")
    plt.yticks(y, table["sector"])
    plt.xlabel("Count on validation")
    plt.title("Errors by sector")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()



def main():
    train, validation, _ = split_by_date(load_labelled())
    y_true = validation[TARGET_COL].to_numpy()

    print("Fitting models and scoring validation (this takes a few minutes)...")
    scores = validation_scores(train, validation)

    best_name = pick_best_finalist(scores, y_true)
    best_scores = scores[best_name]
    threshold, _ = choose_threshold(y_true.tolist(), best_scores.tolist())
    y_pred = np.asarray(predict_alerts(best_scores.tolist(), threshold))
    print(f"\nBest model: {best_name} | threshold={threshold:.4f}")

    # One row per validation observation, for the error analysis.
    frame = validation[["date", "ticker", "sector"] + FEATURE_COLS].copy().reset_index(drop=True)
    frame["y_true"] = y_true
    frame["score"] = best_scores
    frame["y_pred"] = y_pred
    frame["year"] = frame["date"].dt.year
    frame["fp"] = ((frame["y_pred"] == 1) & (frame["y_true"] == 0)).astype(int)
    frame["fn"] = ((frame["y_pred"] == 0) & (frame["y_true"] == 1)).astype(int)
    median_vix = frame["vix"].median()
    frame["regime"] = np.where(frame["vix"] >= median_vix, "agitated", "calm")

    # breakdowns
    print("\n=== By VIX regime (split at median VIX = %.1f) ===" % median_vix)
    print(breakdown(frame, "regime").to_string(index=False))

    print("\n=== By year (2020 is the COVID year) ===")
    print(breakdown(frame, "year").to_string(index=False))

    print("\n=== By sector ===")
    sector_table = breakdown(frame, "sector")
    print(sector_table.sort_values("missed_drawdowns", ascending=False).to_string(index=False))

    print("\n=== Stocks with the most errors (FP + FN) ===")
    ticker_table = breakdown(frame, "ticker")
    ticker_table["errors"] = ticker_table["false_alarms"] + ticker_table["missed_drawdowns"]
    print(ticker_table.sort_values("errors", ascending=False).head(10).to_string(index=False))

    # feature profile of FP and FN 
    label = np.where(frame["fp"] == 1, "false_alarm",
                     np.where(frame["fn"] == 1, "missed_drawdown", "correct"))
    frame["case"] = label
    profile = frame.groupby("case")[FEATURE_COLS].mean().round(4)
    print("\n=== Average feature profile by case ===")
    print(profile.to_string())

    # bootstrap CI of PR-AUC, resampling dates 
    mean_auc, low, high = bootstrap_pr_auc_by_date(frame)
    print(f"\nBest model PR-AUC on validation: {average_precision_score(y_true, best_scores):.4f}")
    print(f"Bootstrap PR-AUC (resampling dates): {mean_auc:.4f} "
          f"[95% CI {low:.4f}, {high:.4f}]")

    # figures and a saved profile table 
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_pr_curves(scores, y_true, fig_dir / "pr_curves_validation.png")
    save_confusion_matrix(y_true, y_pred, best_name, fig_dir / "confusion_matrix_best_model.png")
    save_errors_by_sector(sector_table, fig_dir / "errors_by_sector.png")
    profile.to_csv(RESULTS_DIR / "metrics" / "error_feature_profile.csv")
    print(f"\nSaved figures -> {fig_dir}")
    print(f"Saved feature profile -> {RESULTS_DIR / 'metrics' / 'error_feature_profile.csv'}")


if __name__ == "__main__":
    main()