"""Design rules for the spatial, temporal and spectral comparisons.

The rules are fixed before the models are fit. They do not use classification
accuracy to choose a wavelength map, a fold, or a class tier.
"""

from __future__ import annotations

import numpy as np

from agrihsi.metrics import class_f1, macro_f1, overall_accuracy

WINDOW_SIZE = 192
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"
MONTH_END = {3: 331, 5: 531, 6: 630, 8: 831, 10: 1031, 12: 1231}
WATER_WINDOWS_NM = ((1340.0, 1460.0), (1790.0, 1960.0))
# Column suffix in COPE-GSEG-EOPG-TN-15-0007, in the stored Sentinel-2 order.
SRF_COLUMNS = (
    ("B02", "B2"),
    ("B03", "B3"),
    ("B04", "B4"),
    ("B05", "B5"),
    ("B06", "B6"),
    ("B07", "B7"),
    ("B08", "B8"),
    ("B8A", "B8A"),
    ("B11", "B11"),
    ("B12", "B12"),
)


def mgrs_sort_key(tile: str) -> tuple:
    zone = int(tile[1:3])
    band = tile[3]
    column = LETTERS.index(tile[4])
    row = LETTERS.index(tile[5])
    return (zone, band, row, column)


def contiguous_fold_ids(counts: np.ndarray, n_folds: int) -> np.ndarray:
    """Assign geographically ordered tiles to contiguous folds of similar mass.

    Each fold receives at least one whole tile. A tile is never split. The cut
    after each fold is the tile boundary closest to an equal share of the
    remaining segments, subject to leaving one tile for every later fold.
    """
    counts = np.asarray(counts, dtype=np.float64)
    n_tiles = int(counts.size)
    if n_folds < 2 or n_tiles < n_folds:
        raise ValueError("need at least as many tiles as folds")
    cumulative = np.cumsum(counts)
    total = float(cumulative[-1])
    fold = np.empty(n_tiles, dtype=np.int16)
    start = 0
    for fold_id in range(n_folds - 1):
        remaining_folds = n_folds - fold_id
        base = 0.0 if start == 0 else float(cumulative[start - 1])
        target = base + (total - base) / remaining_folds
        min_end = start + 1
        max_end = n_tiles - (remaining_folds - 1)
        candidates = np.arange(min_end, max_end + 1)
        end = int(candidates[np.argmin(np.abs(cumulative[candidates - 1] - target))])
        fold[start:end] = fold_id
        start = end
    fold[start:] = n_folds - 1
    if len(np.unique(fold)) != n_folds:
        raise RuntimeError("contiguous fold assignment left a fold empty")
    return fold


def blocked_folds(tiles: list[str], counts: dict[str, int], linked_pairs: list[tuple[str, str]], n_folds: int) -> dict:
    """Put tiles that share an acquisition into one fold when that still leaves enough blocks.

    If the linked groups are fewer than the requested folds, the tiles stay
    unmerged and the caller reports the acquisitions that cross a fold boundary.
    """
    parent = {tile: tile for tile in tiles}

    def find(tile: str) -> str:
        while parent[tile] != tile:
            parent[tile] = parent[parent[tile]]
            tile = parent[tile]
        return tile

    def unite(left: str, right: str) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    for left, right in linked_pairs:
        if left in parent and right in parent:
            unite(left, right)
    groups: dict[str, list[str]] = {}
    for tile in tiles:
        groups.setdefault(find(tile), []).append(tile)
    members = list(groups.values())
    if len(members) < n_folds:
        ordered = sorted(tiles, key=mgrs_sort_key)
        fold_ids = contiguous_fold_ids(np.array([counts[tile] for tile in ordered]), n_folds)
        return {
            "merged_acquisitions": False,
            "reason": f"{len(members)} acquisition-linked groups are fewer than {n_folds} folds",
            "fold_of": {tile: int(fold) for tile, fold in zip(ordered, fold_ids)},
        }
    members.sort(key=lambda group: min(mgrs_sort_key(tile) for tile in group))
    group_counts = np.array([sum(counts[tile] for tile in group) for group in members], dtype=np.float64)
    fold_ids = contiguous_fold_ids(group_counts, n_folds)
    fold_of = {}
    for group, fold in zip(members, fold_ids):
        for tile in group:
            fold_of[tile] = int(fold)
    return {"merged_acquisitions": True, "reason": "", "fold_of": fold_of}


def neighbor_pairs(tiles: list[str]) -> list[tuple[str, str]]:
    """Four-neighbor pairs on the MGRS 100 km letters, inside one zone and latitude band."""
    placed = {tile: mgrs_sort_key(tile) for tile in tiles}
    pairs = []
    ordered = sorted(tiles)
    for i, left in enumerate(ordered):
        zone, band, row, column = placed[left]
        for right in ordered[i + 1 :]:
            other = placed[right]
            if other[0] != zone or other[1] != band:
                continue
            if abs(other[2] - row) + abs(other[3] - column) == 1:
                pairs.append((left, right))
    return pairs


def keep_nonoverlapping(group: np.ndarray, x: np.ndarray, y: np.ndarray, size: int = WINDOW_SIZE) -> np.ndarray:
    """Greedy set packing. Kept windows in a group are at least `size` pixels apart in x or y."""
    keep = np.zeros(len(x), dtype=bool)
    for code in np.unique(group):
        index = np.flatnonzero(group == code)
        index = index[np.lexsort((y[index], x[index]))]
        chosen_x: list[int] = []
        chosen_y: list[int] = []
        for row in index:
            xx = int(x[row])
            yy = int(y[row])
            if all(abs(xx - cx) >= size or abs(yy - cy) >= size for cx, cy in zip(chosen_x, chosen_y)):
                keep[row] = True
                chosen_x.append(xx)
                chosen_y.append(yy)
    return keep


def end_of_month(year: np.ndarray, month: int) -> np.ndarray:
    if month not in MONTH_END:
        raise ValueError(f"no cutoff defined for month {month}")
    return year.astype(np.int32) * 10000 + np.int32(MONTH_END[month])


def frames_available(frame_dates: np.ndarray, cutoff: np.ndarray) -> np.ndarray:
    """True where a Sentinel-2 composite date is on or before the cutoff."""
    dates = np.asarray(frame_dates, dtype=np.int32)
    limit = np.asarray(cutoff, dtype=np.int32)
    if dates.ndim != 2 or limit.shape != (dates.shape[0],):
        raise ValueError("expected one cutoff per sample and a date per frame")
    return dates <= limit[:, None]


def masked_series(series: np.ndarray, available: np.ndarray) -> np.ndarray:
    """Zero unavailable frames and append an availability flag for each frame.

    A zero spectrum with a zero flag is an absent observation. It is not treated
    as a dark observation.
    """
    values = np.array(series, dtype=np.float32, copy=True)
    if values.shape[:2] != available.shape:
        raise ValueError("availability mask does not match the time series")
    values[~available] = 0.0
    flags = available.astype(np.float32)
    return np.concatenate([values.reshape(values.shape[0], -1), flags], axis=1)


def wavelength_delta(wavelengths: np.ndarray) -> np.ndarray:
    wavelengths = np.asarray(wavelengths, dtype=np.float64)
    if wavelengths.ndim != 1 or wavelengths.size < 2 or np.any(np.diff(wavelengths) <= 0):
        raise ValueError("wavelengths must be strictly increasing")
    delta = np.empty_like(wavelengths)
    delta[1:-1] = 0.5 * (wavelengths[2:] - wavelengths[:-2])
    delta[0] = wavelengths[1] - wavelengths[0]
    delta[-1] = wavelengths[-1] - wavelengths[-2]
    return delta


def normalize_response(response: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Interval-weighted spectral response. Each row sums to one unless the row is empty."""
    weighted = np.asarray(response, dtype=np.float64) * np.asarray(delta, dtype=np.float64)
    total = weighted.sum(axis=1, keepdims=True)
    empty = total[:, 0] <= 0
    total[empty] = 1.0
    weights = weighted / total
    weights[empty] = 0.0
    return weights


def gaussian_response(wavelengths: np.ndarray, bands) -> np.ndarray:
    wavelengths = np.asarray(wavelengths, dtype=np.float64)
    rows = []
    for _name, centre, fwhm in bands:
        sigma = float(fwhm) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        rows.append(np.exp(-0.5 * ((wavelengths - centre) / sigma) ** 2))
    return np.vstack(rows)


def water_band_index(wavelengths: np.ndarray) -> np.ndarray:
    wavelengths = np.asarray(wavelengths, dtype=np.float64)
    mask = np.zeros(wavelengths.shape, dtype=bool)
    for low, high in WATER_WINDOWS_NM:
        mask |= (wavelengths >= low) & (wavelengths <= high)
    return mask


def uniform_aggregate(spectra: np.ndarray, n_bins: int) -> np.ndarray:
    if n_bins < 1 or n_bins > spectra.shape[1]:
        raise ValueError("bin count must lie inside the spectral length")
    edges = np.linspace(0, spectra.shape[1], n_bins + 1).astype(int)
    columns = [spectra[:, start:stop].mean(axis=1) for start, stop in zip(edges[:-1], edges[1:]) if stop > start]
    return np.column_stack(columns)


def supported_labels(y: np.ndarray, tiles: np.ndarray, min_segments: int, min_tiles: int) -> np.ndarray:
    kept = []
    for label in np.unique(y):
        label = int(label)
        if label <= 0:
            continue
        chosen = y == label
        if int(chosen.sum()) >= min_segments and len(np.unique(tiles[chosen])) >= min_tiles:
            kept.append(label)
    return np.asarray(kept, dtype=np.int32)


def weighted_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> float:
    scores = []
    weights = []
    for label in labels:
        support = int(np.count_nonzero(y_true == label))
        if support == 0:
            continue
        scores.append(class_f1(y_true, y_pred, int(label)))
        weights.append(support)
    if not weights:
        return float("nan")
    return float(np.average(scores, weights=weights))


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> float:
    recalls = []
    for label in labels:
        truth = y_true == label
        if not np.any(truth):
            continue
        recalls.append(float(np.mean(y_pred[truth] == label)))
    if not recalls:
        return float("nan")
    return float(np.mean(recalls))


def score_set(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> dict:
    usable = np.asarray(labels, dtype=np.int32)
    present = [int(label) for label in usable if np.any(y_true == label)]
    return {
        "n": int(len(y_true)),
        "n_labels_in_set": int(len(usable)),
        "n_labels_present": int(len(present)),
        "macro_f1": macro_f1(y_true, y_pred, usable) if present else float("nan"),
        "weighted_f1": weighted_f1(y_true, y_pred, usable) if present else float("nan"),
        "overall_accuracy": overall_accuracy(y_true, y_pred) if len(y_true) else float("nan"),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred, usable) if present else float("nan"),
    }


def spectral_agreement(simulated: np.ndarray, observed: np.ndarray) -> dict:
    error = np.asarray(simulated, dtype=np.float64) - np.asarray(observed, dtype=np.float64)
    rmse = np.sqrt(np.mean(error ** 2, axis=0))
    numerator = np.sum(simulated * observed, axis=1)
    denominator = np.linalg.norm(simulated, axis=1) * np.linalg.norm(observed, axis=1)
    valid = denominator > 0
    angle = np.degrees(np.arccos(np.clip(numerator[valid] / denominator[valid], -1.0, 1.0)))
    return {
        "rmse_mean": float(np.mean(rmse)),
        "mae_mean": float(np.mean(np.abs(error))),
        "bias_mean": float(np.mean(error)),
        "sam_median_degrees": float(np.median(angle)) if angle.size else None,
        "per_band_rmse": [float(value) for value in rmse],
        "per_band_bias": [float(value) for value in error.mean(axis=0)],
    }
