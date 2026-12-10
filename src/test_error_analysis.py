#Week 4 - Error analysis of the FINAL model on the TEST set (2022-2025).


import numpy as np
import matplotlib
matplotlib.use("Agg")  # no display needed, we only save files
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score

from src.config import FEATURE_COLS, RESULTS_DIR, TARGET_COL
from src.run_results import load_labelled
from src.split import split_by_date
from src.models import build_logistic_l1
from src.evaluation import choose_threshold, predict_alerts
from src.error_analysis import (
    breakdown, bootstrap_pr_auc_by_date, save_confusion_matrix,
)

FINAL_C = 0.1  # same value as src/test_evaluation.py


def save_errors_by_sector_test(sector_table, path):
    """Same figure as the validation analysis, but labelled for the test set."""
    table = sector_table.sort_values("missed_drawdowns")
    plt.figure(figsize=(7, 6))
    y = np.arange(len(table))
    plt.barh(y - 0.2, table["missed_drawdowns"], height=0.4, label="Missed drawdowns (FN)")
    plt.barh(y + 0.2, table["false_alarms"], height=0.4, label="False alarms (FP)")
    plt.yticks(y, table["sector"])
    plt.xlabel("Count on test (2022-2025)")
    plt.title("Errors by sector - final model, test set")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    train, validation, test = split_by_date(load_labelled())

    # Final model, frozen in section 15: L1 logistic (C = 0.1), trained on train only.
    final = build_logistic_l1(C=FINAL_C)
    final.fit(train[FEATURE_COLS], train[TARGET_COL])

    # Threshold chosen on validation (5:1 cost rule), then frozen for the test.
    val_scores = final.predict_proba(validation[FEATURE_COLS])[:, 1]
    threshold, _ = choose_threshold(validation[TARGET_COL].tolist(), val_scores.tolist())
    print(f"Final model threshold (chosen on validation): {threshold:.4f}")

    # Score the test set once, with the frozen model and threshold.
    y_true = test[TARGET_COL].to_numpy()
    test_scores = final.predict_proba(test[FEATURE_COLS])[:, 1]
    y_pred = np.asarray(predict_alerts(test_scores.tolist(), threshold))

    # One row per test observation, for the breakdowns.
    frame = test[["date", "ticker", "sector"] + FEATURE_COLS].copy().reset_index(drop=True)
    frame["y_true"] = y_true
    frame["score"] = test_scores
    frame["y_pred"] = y_pred
    frame["year"] = frame["date"].dt.year
    frame["fp"] = ((frame["y_pred"] == 1) & (frame["y_true"] == 0)).astype(int)
    frame["fn"] = ((frame["y_pred"] == 0) & (frame["y_true"] == 1)).astype(int)
    median_vix = frame["vix"].median()
    frame["regime"] = np.where(frame["vix"] >= median_vix, "agitated", "calm")

    print("\n=== By VIX regime (split at median VIX = %.1f) ===" % median_vix)
    print(breakdown(frame, "regime").to_string(index=False))

    print("\n=== By year ===")
    print(breakdown(frame, "year").to_string(index=False))

    print("\n=== By sector ===")
    sector_table = breakdown(frame, "sector")
    print(sector_table.sort_values("missed_drawdowns", ascending=False).to_string(index=False))

    print("\n=== Stocks with the most errors (FP + FN) ===")
    ticker_table = breakdown(frame, "ticker")
    ticker_table["errors"] = ticker_table["false_alarms"] + ticker_table["missed_drawdowns"]
    print(ticker_table.sort_values("errors", ascending=False).head(10).to_string(index=False))

    # Average feature profile of each case (false alarm, missed, correct).
    frame["case"] = np.where(frame["fp"] == 1, "false_alarm",
                     np.where(frame["fn"] == 1, "missed_drawdown", "correct"))
    profile = frame.groupby("case")[FEATURE_COLS].mean().round(4)
    print("\n=== Average feature profile by case ===")
    print(profile.to_string())

    # Bootstrap CI of PR-AUC, resampling whole trading dates.
    mean_auc, low, high = bootstrap_pr_auc_by_date(frame)
    print(f"\nFinal model PR-AUC on test: {average_precision_score(y_true, test_scores):.4f}")
    print(f"Bootstrap PR-AUC (resampling dates): {mean_auc:.4f} [95% CI {low:.4f}, {high:.4f}]")

    # Figures and the saved profile, all with a _test suffix so the validation
    # figures from error_analysis.py are kept.
    fig_dir = RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(y_true, y_pred, "final_l1 (test)", fig_dir / "confusion_matrix_final_test.png")
    save_errors_by_sector_test(sector_table, fig_dir / "errors_by_sector_test.png")

    metrics_dir = RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    profile.to_csv(metrics_dir / "error_feature_profile_test.csv")
    print(f"\nSaved figures -> {fig_dir}")
    print(f"Saved feature profile -> {metrics_dir / 'error_feature_profile_test.csv'}")


if __name__ == "__main__":
    main()