"""Classical classifiers used by the primary analysis protocol."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def balanced_sample_weight(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    weight = {int(label): len(y) / (len(classes) * int(count)) for label, count in zip(classes, counts)}
    return np.asarray([weight[int(label)] for label in y], dtype=np.float64)


def cap_per_class(y: np.ndarray, max_per_class: int, seed: int) -> np.ndarray:
    if max_per_class <= 0:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    chosen = []
    for label in np.unique(y):
        index = np.flatnonzero(y == label)
        if index.size > max_per_class:
            index = np.sort(rng.choice(index, size=max_per_class, replace=False))
        chosen.append(index)
    return np.sort(np.concatenate(chosen))


def prepare_features(train: np.ndarray, others: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray], StandardScaler]:
    train = np.asarray(train, dtype=np.float64)
    others = [np.asarray(item, dtype=np.float64) for item in others]
    median = np.nanmedian(train, axis=0)
    median = np.where(np.isfinite(median), median, 0.0)

    def fill(matrix: np.ndarray) -> np.ndarray:
        bad = ~np.isfinite(matrix)
        if np.any(bad):
            rows, cols = np.where(bad)
            matrix = matrix.copy()
            matrix[rows, cols] = median[cols]
        return matrix

    train = fill(train)
    others = [fill(item) for item in others]
    keep = train.std(axis=0) > 1e-6
    if not np.any(keep):
        keep[:] = True
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(train[:, keep])
    scaled_others = [scaler.transform(item[:, keep]) for item in others]
    return scaled_train, scaled_others, scaler


def fit_hgb(x_train: np.ndarray, y_train: np.ndarray, seed: int, max_iter: int = 60) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=0.1,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(x_train, y_train, sample_weight=balanced_sample_weight(y_train))
    return model


def fit_forest(x_train: np.ndarray, y_train: np.ndarray, seed: int) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=80,
        min_samples_leaf=5,
        max_samples=0.25,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    model.fit(x_train, y_train)
    return model


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, seed: int) -> LogisticRegression:
    model = LogisticRegression(
        max_iter=400,
        class_weight="balanced",
        solver="lbfgs",
        random_state=seed,
    )
    model.fit(x_train, y_train)
    return model
