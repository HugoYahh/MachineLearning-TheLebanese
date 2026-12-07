import os
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_COLS, SEED

SEQUENCE_FEATURES = FEATURE_COLS + ["ticker", "date"]


class LSTMClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self, sequence_length=20, units=32, dropout=0.2,
                 epochs=8, batch_size=256, learning_rate=1e-3,
                 feature_cols=None, random_state=SEED):
        self.sequence_length = sequence_length
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.feature_cols = feature_cols
        self.random_state = random_state

    # helpers
    def _features(self):
        return list(self.feature_cols) if self.feature_cols is not None else FEATURE_COLS

    def _build_windows(self, rows, context):
        feats = self._features()
        length = self.sequence_length

        pool = context.drop_duplicates(subset=["ticker", "date"]).reset_index(drop=True)
        scaled = self.scaler_.transform(pool[feats].to_numpy(dtype=float))
        scaled = np.nan_to_num(scaled).astype("float32")

        tickers = pool["ticker"].to_numpy()
        dates = pool["date"].to_numpy()

        # Positions of each stock, in chronological order (stable sort on date
        # keeps each stock's days ordered).
        order = np.argsort(dates, kind="stable")
        positions = defaultdict(list)
        for p in order:
            positions[tickers[p]].append(p)

        per_ticker = {}
        for ticker, pos_list in positions.items():
            pos_list = np.asarray(pos_list)
            arr = scaled[pos_list]
            date_to_local = {dates[p]: k for k, p in enumerate(pos_list)}
            per_ticker[ticker] = (arr, date_to_local)

        n_features = len(feats)
        windows = np.zeros((len(rows), length, n_features), dtype="float32")
        row_tickers = rows["ticker"].to_numpy()
        row_dates = rows["date"].to_numpy()

        for i in range(len(rows)):
            arr, date_to_local = per_ticker[row_tickers[i]]
            end = date_to_local[row_dates[i]]          # index of day t
            start = max(0, end - length + 1)           # window start, days <= t
            sequence = arr[start:end + 1]
            windows[i, length - sequence.shape[0]:, :] = sequence
        return windows

    # scikit-learn API 
    def fit(self, X, y):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        tf.keras.utils.set_random_seed(self.random_state)

        feats = self._features()
        y = np.asarray(y, dtype="float32")

        # Rule 2: scaler fitted on the fitting rows only.
        self.scaler_ = StandardScaler().fit(X[feats].to_numpy(dtype=float))
        # Keep the fitting rows as look-back history for later predictions.
        self.history_ = X[["ticker", "date"] + feats].copy()

        # Rule 1 and 3: windows built from the fitting rows, ending at day t.
        windows = self._build_windows(X, X)

        # Mirror the "class_weight=balanced" choice used by the other models.
        n_pos = float(y.sum())
        n_neg = float(len(y) - n_pos)
        class_weight = {0: len(y) / (2.0 * n_neg), 1: len(y) / (2.0 * n_pos)}

        model = tf.keras.Sequential([
            tf.keras.layers.Input((self.sequence_length, len(feats))),
            tf.keras.layers.LSTM(self.units),
            tf.keras.layers.Dropout(self.dropout),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(self.learning_rate),
            loss="binary_crossentropy",
        )
        model.fit(
            windows, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            class_weight=class_weight,
            verbose=0,
        )

        self.model_ = model
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        feats = self._features()
        # The look-back for a validation day comes from the stored fitting
        # history (its past), plus the rows being scored themselves.
        context = pd.concat(
            [self.history_, X[["ticker", "date"] + feats]],
            ignore_index=True,
        )
        windows = self._build_windows(X, context)
        p = self.model_.predict(windows, batch_size=1024, verbose=0).ravel()
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def main():
    from src.experiments import (
        load_experiment_data, cross_validate, evaluate_finalist, save_results,
    )

    train, validation, folds = load_experiment_data()
    lstm = LSTMClassifier()

    # Same protocol as the other models: selection on the 4 walk-forward
    # folds, never on validation.
    cv = cross_validate(lstm, train, folds, features=SEQUENCE_FEATURES)
    print("LSTM walk-forward folds:", cv)

    # One finalist, fitted on the whole train, threshold chosen on validation.
    finalist = evaluate_finalist(lstm, train, validation, features=SEQUENCE_FEATURES)
    print("LSTM on validation: PR-AUC", round(finalist["pr_auc"], 3),
          "| cost", finalist["cost"], "| Brier", round(finalist["brier"], 3))

    metric_keys = [
        "threshold", "pr_auc", "recall_at_target_precision", "f2", "roc_auc",
        "precision", "recall", "accuracy", "cost", "target_precision_reached",
        "brier",
    ]
    row = {
        "model": "lstm",
        "cv_pr_auc_mean": cv["cv_pr_auc_mean"],
        "cv_pr_auc_std": cv["cv_pr_auc_std"],
        "fit_pr_auc_mean": cv["fit_pr_auc_mean"],
        **{key: finalist[key] for key in metric_keys},
    }
    save_results([row], "week3_lstm_results.csv")


if __name__ == "__main__":
    main()