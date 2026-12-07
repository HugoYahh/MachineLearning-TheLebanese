LOGISTIC_L1_GRID = {
    "C": [0.001, 0.01, 0.1, 1.0, 10.0],
}

RANDOM_FOREST_GRID = {
    "max_depth": [3, 6],
    "min_samples_leaf": [20, 80],
    "max_features": ["sqrt", 0.7],
}

HIST_GRADIENT_BOOSTING_GRID = {
    "learning_rate": [0.05, 0.10],
    "max_depth": [2, 3],
    "max_iter": [100, 200],
}