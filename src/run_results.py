
import pandas as pd

from src.config import (
    PROCESSED_DIR,
    RESULTS_DIR,
    DRAWDOWN_THRESHOLD,
    B2_FEATURES,
    TARGET_COL,
)
from src.target import add_target
from src.split import split_by_date, walk_forward_folds
from src.evaluation import compare_baselines

# Metrics kept in the results table (one row per model).
METRIC_COLS = [
    "threshold", "pr_auc", "recall_at_target_precision", "f2", "roc_auc",
    "precision", "recall", "accuracy", "cost", "target_precision_reached",
]


def load_labelled():
    """Load the features and add the target using the X chosen in config."""
    features = pd.read_csv(PROCESSED_DIR / "features.csv", parse_dates=["date"])
    return add_target(features, DRAWDOWN_THRESHOLD)


def check_folds_have_positives(train):
    """Every walk-forward validation fold must contain at least one positive."""
    print("=== Positives in each walk-forward fold ===")
    for number, (_, val_pos) in enumerate(walk_forward_folds(train), start=1):
        positives = int(train.iloc[val_pos][TARGET_COL].sum())
        print(f"Fold {number}: {positives} positives")
        if positives == 0:
            raise ValueError(f"Fold {number} has no positive observation.")


def main():
    labelled = load_labelled()
    train, validation, test = split_by_date(labelled)

    print(f"Train:      {len(train)} rows, prevalence {train[TARGET_COL].mean():.4f}")
    print(f"Validation: {len(validation)} rows, prevalence {validation[TARGET_COL].mean():.4f}")
    print()

    check_folds_have_positives(train)
    print()

    # Fit on train, select thresholds on validation. Test is not touched.
    results = compare_baselines(train, validation, B2_FEATURES)

    table = pd.DataFrame.from_dict(results, orient="index")[METRIC_COLS]
    print("=== Validation results ===")
    print(table.to_string())

    metrics_dir = RESULTS_DIR / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    output = metrics_dir / "baseline_results.csv"
    table.to_csv(output)
    print(f"\nSaved -> {output}")

    print("\n=== Cost sensitivity (FN:FP ratio -> threshold, cost) ===")
    for model in ["B1", "B2"]:
        for ratio, (threshold, cost) in results[model]["cost_sensitivity"].items():
            print(f"{model}  {ratio}:1  threshold={threshold:.4f}  cost={cost}")


if __name__ == "__main__":
    main()