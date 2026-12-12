"""Tile-clustered scores.

Segments that share a Sentinel-2 tile are not treated as independent samples.
The bootstrap resamples tiles, then keeps every segment that belongs to the
drawn tiles. A class with no segments inside a particular draw is omitted from
that draw's macro-average rather than scored as a zero.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon


def class_f1(y_true: np.ndarray, y_pred: np.ndarray, label: int) -> float:
    truth = y_true == label
    if not np.any(truth):
        return float("nan")
    predicted = y_pred == label
    tp = int(np.count_nonzero(predicted & truth))
    fp = int(np.count_nonzero(predicted & ~truth))
    fn = int(np.count_nonzero(~predicted & truth))
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return float(2.0 * precision * recall / (precision + recall))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> float:
    scores = [class_f1(y_true, y_pred, int(label)) for label in labels]
    valid = [score for score in scores if np.isfinite(score)]
    if not valid:
        return float("nan")
    return float(np.mean(valid))


def overall_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    return float(np.mean(y_true == y_pred))


def mean_iou(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> float:
    values = []
    for label in labels:
        truth = y_true == label
        if not np.any(truth):
            continue
        predicted = y_pred == label
        intersection = np.count_nonzero(predicted & truth)
        union = np.count_nonzero(predicted | truth)
        values.append(0.0 if union == 0 else intersection / union)
    if not values:
        return float("nan")
    return float(np.mean(values))


def _groups(tiles: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    unique, inverse = np.unique(tiles, return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    return unique, groups


def clustered_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tiles: np.ndarray,
    labels: np.ndarray,
    statistic,
    n_boot: int = 1000,
    seed: int = 20261210,
) -> dict:
    point = float(statistic(y_true, y_pred, labels)) if statistic is not overall_accuracy else float(statistic(y_true, y_pred))
    unique, groups = _groups(tiles)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, len(unique), size=len(unique))
        index = np.concatenate([groups[i] for i in chosen])
        if statistic is overall_accuracy:
            draws[draw] = statistic(y_true[index], y_pred[index])
        else:
            draws[draw] = statistic(y_true[index], y_pred[index], labels)
    finite = draws[np.isfinite(draws)]
    if finite.size == 0:
        low = high = float("nan")
    else:
        low, high = np.percentile(finite, [2.5, 97.5])
    return {
        "estimate": point,
        "ci95": [float(low), float(high)],
        "n_boot": int(n_boot),
        "n_tiles": int(len(unique)),
        "n_units": int(len(y_true)),
    }


def paired_delta_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    tiles: np.ndarray,
    labels: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261210,
) -> dict:
    """Bootstrap of metric(A) - metric(B) on the same tiles."""
    point = macro_f1(y_true, pred_a, labels) - macro_f1(y_true, pred_b, labels)
    unique, groups = _groups(tiles)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, len(unique), size=len(unique))
        index = np.concatenate([groups[i] for i in chosen])
        draws[draw] = macro_f1(y_true[index], pred_a[index], labels) - macro_f1(y_true[index], pred_b[index], labels)
    finite = draws[np.isfinite(draws)]
    low, high = np.percentile(finite, [2.5, 97.5])
    return {
        "estimate": float(point),
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
        "n_boot": int(n_boot),
        "n_tiles": int(len(unique)),
    }


def tile_wilcoxon(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    tiles: np.ndarray,
    labels: np.ndarray,
    min_units: int = 10,
) -> dict:
    """Two-sided Wilcoxon test on per-tile macro-F1 differences."""
    differences = []
    for tile in np.unique(tiles):
        index = np.flatnonzero(tiles == tile)
        if index.size < min_units:
            continue
        score_a = macro_f1(y_true[index], pred_a[index], labels)
        score_b = macro_f1(y_true[index], pred_b[index], labels)
        if np.isfinite(score_a) and np.isfinite(score_b):
            differences.append(score_a - score_b)
    result = {"n_tiles": len(differences), "median_delta": None, "p_value": None}
    if len(differences) < 10:
        return result
    values = np.asarray(differences, dtype=np.float64)
    result["median_delta"] = float(np.median(values))
    if np.allclose(values, 0):
        result["p_value"] = 1.0
        return result
    signed = wilcoxon(values, zero_method="wilcox", alternative="two-sided", method="auto")
    result["p_value"] = float(signed.pvalue)
    return result


def expected_calibration_error(probabilities: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> dict:
    """Confidence ECE: max predicted probability against correctness."""
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for start, stop in zip(edges[:-1], edges[1:]):
        if stop == 1.0:
            chosen = (confidence >= start) & (confidence <= stop)
        else:
            chosen = (confidence >= start) & (confidence < stop)
        count = int(chosen.sum())
        if count == 0:
            continue
        mean_confidence = float(confidence[chosen].mean())
        accuracy = float(correct[chosen].mean())
        ece += (count / len(y_true)) * abs(accuracy - mean_confidence)
        bins.append({"bin_start": float(start), "count": count, "confidence": mean_confidence, "accuracy": accuracy})
    brier = float(np.mean(np.sum((probabilities - _one_hot(y_true, probabilities.shape[1])) ** 2, axis=1)))
    return {"ece": float(ece), "brier": brier, "bins": bins}


def _one_hot(y_true: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y_true), n_classes), dtype=np.float64)
    out[np.arange(len(y_true)), y_true] = 1.0
    return out


def per_class_table(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray, names: dict[int, str]) -> list[dict]:
    rows = []
    for label in labels:
        truth = y_true == label
        support = int(truth.sum())
        rows.append(
            {
                "id": int(label),
                "name": names.get(int(label), str(int(label))),
                "support": support,
                "f1": class_f1(y_true, y_pred, int(label)),
                "recall": float(np.mean(y_pred[truth] == label)) if support else float("nan"),
            }
        )
    return rows
