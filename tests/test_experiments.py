"""Leakage tests for the week 3 experiment protocol (simulated data)."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from src.experiments import cross_validate


class RememberFitRows(ClassifierMixin, BaseEstimator):
    """Fake model that remembers the row ids it was fitted on."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.seen_ids_ = set(X["row_id"])
        RememberFitRows.history.append(self.seen_ids_)
        return self

    def predict_proba(self, X):
        return np.tile([0.5, 0.5], (len(X), 1))


def make_train(n_dates=100):
    """Two stocks, one row per (date, stock), with a unique row id."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    table = pd.DataFrame({
        "date": np.repeat(dates, 2),
        "row_id": np.arange(2 * n_dates),
        "y": rng.integers(0, 2, 2 * n_dates),
    })
    table.loc[:3, "y"] = [0, 1, 0, 1]  
    return table


def test_cross_validate_fits_only_on_fit_rows():
    train = make_train()
    ids = np.arange(len(train))
    folds = [(ids[:100], ids[110:150]), (ids[:150], ids[160:200])]

    RememberFitRows.history = []
    cross_validate(RememberFitRows(), train, folds, features=["row_id"])

    for (fit_positions, val_positions), seen in zip(folds, RememberFitRows.history):
        assert seen == set(train["row_id"].iloc[fit_positions])
        assert seen.isdisjoint(train["row_id"].iloc[val_positions])


def test_smote_is_not_applied_to_prediction_rows():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = np.r_[np.ones(20), np.zeros(180)]

    pipeline = Pipeline([("sampler", SMOTE(random_state=0)),
                         ("model", LogisticRegression())])
    pipeline.fit(X, y)

    # One score per real row: no synthetic row is added at prediction time
    assert pipeline.predict_proba(X).shape == (len(X), 2)
