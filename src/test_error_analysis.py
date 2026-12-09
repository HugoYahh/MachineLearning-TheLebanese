import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from src.baselines import baseline_vix, build_baseline_logistic
from src.config import FEATURE_COLS, RESULTS_DIR, TARGET_COL
from src.evaluation import choose_threshold, predict_alerts
from src.models import build_logistic_l1, build_random_forest
from src.run_results import load_labelled
from src.split import split_by_date
from src.tune_ensemble import build_ensemble

FINAL_C = 0.1
BLUE, RUST, GREY = "#245b8a", "#b25227", "#8a8a8a"


def breakdown(frame, by):
    # Prevalence, PR-AUC, lift and error counts for each group of `by`
    rows = []
    for key, group in frame.groupby(by):
        y = group["y_true"].to_numpy()
        pr_auc = average_precision_score(y, group["score"]) if y.sum() else np.nan
        rows.append({
            by: key, "rows": len(group), "positives": int(y.sum()),
            "prevalence": y.mean(), "pr_auc": pr_auc,
            "lift": pr_auc / y.mean() if y.sum() else np.nan,
            "alerts": int(group["y_pred"].sum()),
            "true_alarms": int(group["tp"].sum()),
            "false_alarms": int(group["fp"].sum()),
            "missed_drawdowns": int(group["fn"].sum()),
        })
    return pd.DataFrame(rows)


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42,
    })


def save_confusion_matrix(y_true, y_pred, path):
    matrix = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}", ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "black")
    ax.set_xticks([0, 1], ["No alert", "Alert"])
    ax.set_yticks([0, 1], ["No drawdown", "Drawdown"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Final L1 model, test 2022-2025")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_errors_by_sector(table, path):
    table = table.sort_values("false_alarms")
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(y + 0.2, table["false_alarms"], height=0.4, color=RUST, label="False alarms (FP)")
    ax.barh(y - 0.2, table["missed_drawdowns"], height=0.4, color=BLUE, label="Missed drawdowns (FN)")
    ax.set_yticks(y, table["sector"])
    ax.set_xlabel("Stock-days on test")
    ax.set_title("Errors by sector, final L1 model")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_validation_pr_curves(train, validation, path):
    """PR curves on validation for a readable subset of models."""
    tuning = pd.read_csv(RESULTS_DIR / "metrics" / "week3_tuning_results.csv")
    winners = tuning.sort_values("cv_pr_auc_mean", ascending=False).drop_duplicates("model").set_index("model")
    rf_params = json.loads(winners.loc["random_forest", "parameters"])

    y = validation[TARGET_COL].to_numpy()
    X_train, y_train, X_val = train[FEATURE_COLS], train[TARGET_COL], validation[FEATURE_COLS]
    models = {
        "B1: VIX rule": None,
        "B2: logistic": build_baseline_logistic(),
        "Final: L1 logistic": build_logistic_l1(C=FINAL_C),
        "Random forest": build_random_forest(**rf_params),
        "Soft voting": build_ensemble(),
    }
    colours = [GREY, "#6a9fca", BLUE, "#4c8c4a", RUST]
    styles = [":", "-", "--", "-", "-"]

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for (name, model), colour, line in zip(models.items(), colours, styles):
        if model is None:
            scores = np.asarray(baseline_vix(validation), dtype=float)
        else:
            scores = model.fit(X_train, y_train).predict_proba(X_val)[:, 1]
        precision, recall, _ = precision_recall_curve(y, scores)
        ax.plot(recall, precision, line, color=colour, lw=1.4,
                label=f"{name} (AP = {average_precision_score(y, scores):.3f})")
    ax.axhline(y.mean(), color="black", lw=0.8, ls="-.", label=f"No skill ({y.mean():.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1)
    ax.set_title("Precision-recall curves, validation 2019-2021")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    style()
    train, validation, test = split_by_date(load_labelled())

    final = build_logistic_l1(C=FINAL_C).fit(train[FEATURE_COLS], train[TARGET_COL])
    val_scores = final.predict_proba(validation[FEATURE_COLS])[:, 1]
    threshold, _ = choose_threshold(validation[TARGET_COL].tolist(), val_scores.tolist())

    frame = test[["date", "ticker", "sector"] + FEATURE_COLS].reset_index(drop=True)
    frame["y_true"] = test[TARGET_COL].to_numpy()
    frame["score"] = final.predict_proba(test[FEATURE_COLS])[:, 1]
    frame["y_pred"] = predict_alerts(frame["score"].tolist(), threshold)
    frame["tp"] = (frame.y_pred == 1) & (frame.y_true == 1)
    frame["fp"] = (frame.y_pred == 1) & (frame.y_true == 0)
    frame["fn"] = (frame.y_pred == 0) & (frame.y_true == 1)
    median_vix = frame["vix"].median()
    frame["regime"] = np.where(frame["vix"] >= median_vix, "high VIX", "low VIX")

    print(f"Frozen threshold (from validation): {threshold:.4f}")
    print(f"\n=== By VIX regime (median VIX on test = {median_vix:.2f}) ===")
    regime = breakdown(frame, "regime")
    print(regime.round(4).to_string(index=False))
    print("\n=== By sector ===")
    sector = breakdown(frame, "sector")
    print(sector.sort_values("false_alarms", ascending=False).round(4).to_string(index=False))
    print("\n=== Stocks with the most false alarms ===")
    ticker = breakdown(frame, "ticker")
    print(ticker.sort_values("false_alarms", ascending=False).head(8).round(4).to_string(index=False))

    frame["case"] = np.select([frame.tp, frame.fp, frame.fn],
                              ["true_alarm", "false_alarm", "missed_drawdown"], "true_negative")
    profile = frame.groupby("case")[FEATURE_COLS].mean()
    print("\n=== Mean feature profile by case ===")
    print(profile.round(4).to_string())

    metrics_dir, fig_dir = RESULTS_DIR / "metrics", RESULTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    regime.to_csv(metrics_dir / "test_errors_by_regime.csv", index=False)
    sector.to_csv(metrics_dir / "test_errors_by_sector.csv", index=False)
    ticker.to_csv(metrics_dir / "test_errors_by_ticker.csv", index=False)
    profile.to_csv(metrics_dir / "test_error_feature_profile.csv")
    save_confusion_matrix(frame.y_true, frame.y_pred, fig_dir / "test_confusion_matrix_final.pdf")
    save_errors_by_sector(sector, fig_dir / "test_errors_by_sector_final.pdf")
    save_validation_pr_curves(train, validation, fig_dir / "pr_curves_validation_selected.pdf")
    print(f"\nSaved -> {metrics_dir}/test_errors_*.csv and {fig_dir}/")


if __name__ == "__main__":
    main()
