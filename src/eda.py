"""Reproduce the training-set statistics reported in README §6."""

import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import (
    DRAWDOWN_THRESHOLD,
    EMBARGO,
    FEATURE_COLS,
    PROCESSED_DIR,
    TARGET_COL,
    TRAIN_END,
    TRAIN_START,
)
from src.split import remove_last_dates, select_period
from src.target import add_target


def class_summary(target: pd.Series, groups: pd.Series) -> pd.DataFrame:
    summary = target.groupby(groups).agg(rows="size", positives="sum")
    return summary.assign(positive_rate=summary["positives"] / summary["rows"])


def main() -> None:
    features = pd.read_csv(PROCESSED_DIR / "features.csv", parse_dates=["date"])
    # Restrict the input before building labels so every future close is in train.
    train_features = select_period(features, TRAIN_START, TRAIN_END)
    eligible_dates = remove_last_dates(train_features, EMBARGO)["date"].unique()

    for threshold in (0.05, 0.07):
        labelled = add_target(train_features, threshold=threshold)
        train = labelled[labelled["date"].isin(eligible_dates)]
        target = train[TARGET_COL]
        print(f"\nDrawdown threshold {threshold:.0%}: "
              f"{target.sum():,} / {len(target):,} ({target.mean():.2%})")
        print("By year:\n", class_summary(target, train["date"].dt.year))
        print("By ticker:\n", class_summary(target, train["ticker"]))

    # Feature statistics are the same for both thresholds. They use the dates
    # retained by the training embargo, regardless of the labels.
    predictors = train_features.loc[train_features["date"].isin(eligible_dates), FEATURE_COLS]
    print(f"\nSelected drawdown threshold: {DRAWDOWN_THRESHOLD:.0%}")
    print("\nMissing values by feature:\n", predictors.isna().sum())

    lower = predictors.quantile(0.25)
    upper = predictors.quantile(0.75)
    iqr = upper - lower
    outliers = (predictors.lt(lower - 1.5 * iqr) | predictors.gt(upper + 1.5 * iqr)).mean()
    print("\nObservations flagged by the IQR rule (%):\n", outliers.mul(100).round(2))
    print("\nPearson correlations:\n", predictors.corr().round(3).to_string())

    vif = {}
    for feature in FEATURE_COLS:
        others = predictors.drop(columns=feature)
        response = predictors[feature]
        r_squared = LinearRegression().fit(others, response).score(others, response)
        vif[feature] = float("inf") if r_squared >= 1 else 1 / (1 - r_squared)
    print("\nVariance inflation factors (VIF):\n", pd.Series(vif).sort_values(ascending=False).round(2))


if __name__ == "__main__":
    main()
