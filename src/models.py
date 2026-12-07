from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from src.config import SEED


def build_logistic_l1(C: float) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                C=C,
                l1_ratio=1.0,
                solver="liblinear",
                class_weight="balanced",
                max_iter=1000,
                random_state=SEED,
            ),
        ),
    ])

def build_random_forest(
    max_depth: int | None,
    min_samples_leaf: int,
    max_features: str | float,
) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "model",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    ])

def build_hist_gradient_boosting(
    learning_rate: float,
    max_depth: int,
    max_iter: int = 100,
) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_depth=max_depth,
        max_iter=max_iter,
        class_weight="balanced",
        early_stopping=False,
        random_state=SEED,
    )