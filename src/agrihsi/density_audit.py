"""Exact observation units and joint, tile-paired inference for the density study."""

from __future__ import annotations

import calendar
import datetime as dt
from functools import lru_cache

import numpy as np
import pandas as pd

from agrihsi.temporal_density import S2_BANDS, select_nested

OFFSETS = ("zero", *(f"{d}{m}" for m in (10, 20, 30) for d in "EWNS"))
SEEDS = (42, 123, 2026)
T1 = "T1_one_per_month"
T2 = "T2_two_per_month"
T3 = "T3_four_per_month"
T4 = "T4_all_valid"
DAILY = "T4_unique_dates"
SHARED = "T3_shared_scenes"
MATCHED = "T3_count_matched"


def scene_id(value: str) -> str:
    """Undo an EE inner join's doubled index, never a genuine underscore."""
    n = len(value) // 2
    return value[:n] if value[n:n+1] == "_" and value[:n] == value[n+1:] else value


def clear_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Match the trained filters before breaking same-day ties in export order."""
    frame = frame.drop_duplicates(["segment_id", "image_id", "s2_date"])
    ok = frame.valid_fraction.ge(.80) & np.isfinite(frame[list(S2_BANDS)].to_numpy(float)).all(axis=1)
    valid = frame.loc[ok].copy()
    valid["scene"] = valid.image_id.map({s: scene_id(s) for s in valid.image_id.unique()})
    valid["first_on_date"] = ~valid.duplicated(["segment_id", "s2_date"])
    return valid


def calendar_from_counts(counts: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the shared calendar using intersecting rows as the denominator."""
    keys = ["tile_id", "year", "s2_date"]
    n = counts.n_intersecting
    if (n <= 0).any() or not counts.n_clear_fraction.between(0, n).all():
        raise ValueError("invalid clear/footprint counts")
    ranked = counts.assign(share=counts.n_clear_fraction / n)
    dates = (ranked.loc[ranked.share >= .5].sort_values(["share", "image_id"], ascending=[False, True])
             .drop_duplicates(keys).sort_values(keys).reset_index(drop=True))
    selected = []
    for _, block in dates.groupby(["tile_id", "year"]):
        choices = select_nested(block.s2_date.tolist(), np.ones(len(block), bool))[T3]
        selected.extend(block.index[choices])
    calendar = dates.loc[selected, [*keys, "image_id"]].copy()
    calendar.insert(2, "month", calendar.s2_date.str[5:7].astype(int))
    return calendar.reset_index(drop=True)


@lru_cache(maxsize=2048)
def month_bin(stamp: str) -> int:
    """Zero-based quarter-month slot, with left-inclusive fractional edges."""
    day = dt.date.fromisoformat(stamp)
    length = calendar.monthrange(day.year, day.month)[1]
    return 4 * (day.month - 1) + 4 * (day.day - 1) // length


def matched_indices(dates, shared, selected=None) -> list[int]:
    """Thin the original segment selection to precisely the shared occupied bins."""
    if selected is None:
        selected = select_nested(dates, np.ones(len(dates), bool))[T3]
    by_bin = {month_bin(dates[i]): i for i in selected}
    targets = [month_bin(day) for day in shared]
    if len(set(targets)) != len(targets) or not set(targets).issubset(by_bin):
        raise ValueError("shared calendar is not a subset of valid segment bins")
    return [by_bin[b] for b in sorted(targets)]


def paired_offsets(frame: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    """Only the planned image and parents passing QC in *all* translations."""
    keys = ["window", "s2_date", "image_id"]
    if sample.window.duplicated().any():
        raise ValueError("one target image per window is required")
    frame = frame.loc[frame.s2_date == frame.target_date].merge(
        sample[keys], on=keys, validate="many_to_one"
    )
    if frame.duplicated(["window", "parent_id", "offset"]).any():
        raise ValueError("duplicate parent/offset on the target image")
    ok = frame.valid_fraction.ge(.8) & np.isfinite(frame[list(S2_BANDS)].to_numpy(float)).all(axis=1)
    frame = frame.loc[ok & frame.offset.isin(OFFSETS)]
    n = frame.groupby(["window", "parent_id"]).offset.transform("size")
    return frame.loc[n.eq(len(OFFSETS))].sort_values(["window", "offset", "parent_id"]).reset_index(drop=True)


def rank_offsets(matrix: pd.DataFrame) -> pd.DataFrame:
    """Competition rank; count equality at floating-point precision, not after printing."""
    if (not matrix.index.is_unique or not matrix.columns.is_unique or set(matrix) != set(OFFSETS)
            or not np.isfinite(matrix.to_numpy()).all()):
        raise ValueError("all thirteen offsets must be present for every window")
    shifts = matrix.drop(columns="zero")
    delta = shifts.sub(matrix.zero, axis=0)
    return pd.DataFrame({
        "zero_rank": 1 + (delta > 0).sum(axis=1),
        "tie_at_zero": (delta == 0).any(axis=1),
        "best_shift": shifts.idxmax(axis=1),
        "zero_minus_best_shift": -delta.max(axis=1),
    })


class TileDraws:
    """Macro-F1 on the observed sample (row 0) and one common set of tile draws.

    Sufficient statistics avoid reslicing the same 66k rows thousands of times.
    As in metrics.macro_f1, labels without true support in a draw are omitted;
    predicted positives include false positives on non-evaluation classes.
    """

    def __init__(self, truth, tiles, labels, n_boot=2000, seed=20261210):
        self.truth = np.asarray(truth)
        self.labels = np.asarray(labels)
        unique, self.index = np.unique(tiles, return_inverse=True)
        if len(self.truth) != len(self.index) or not len(unique):
            raise ValueError("missing tile or test label")
        self.n_tiles = len(unique)
        sample = np.random.default_rng(seed).integers(self.n_tiles, size=(n_boot, self.n_tiles))
        self.weights = np.zeros((n_boot + 1, self.n_tiles), dtype=np.float64)
        self.weights[0] = 1
        np.add.at(self.weights[1:], (np.arange(n_boot)[:, None], sample), 1)
        self.actual = self._totals(self.truth)

    def _totals(self, y, where=None):
        if where is None:
            where = np.ones(len(y), bool)
        counts = np.stack([np.bincount(self.index[where & (y == label)], minlength=self.n_tiles)
                           for label in self.labels], axis=1)
        return self.weights @ counts

    def score(self, pred):
        pred = np.asarray(pred)
        if pred.shape != self.truth.shape or not np.isfinite(pred).all() or np.any(pred < 0):
            raise ValueError("invalid or incomplete out-of-fold predictions")
        tp = self._totals(pred, pred == self.truth)
        denom = self.actual + self._totals(pred)
        supported = self.actual > 0
        f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=supported)
        count = supported.sum(axis=1)
        return np.divide(f1.sum(axis=1), count, out=np.full(len(count), np.nan), where=count > 0)


def summarize(effects) -> dict:
    """Subtract within seed and draw before calling. Intervals hold seeds fixed."""
    values = np.atleast_2d(np.asarray(effects, float))
    if values.shape[1] < 2 or not np.isfinite(values[:, 0]).all():
        raise ValueError("observed scores and corresponding tile draws required")
    avg = values.mean(axis=0)
    lo, hi = np.nanpercentile(avg[1:], [2.5, 97.5])
    return dict(estimate=avg[0], lo=lo, hi=hi, n_seeds=len(values),
                sd=values[:, 0].std(ddof=1) if len(values) > 1 else np.nan)


def transformer_means(scores: pd.DataFrame) -> pd.DataFrame:
    """Summarise absolute scores only; paired effects require raw predictions."""
    keys = ["cutoff", "protocol", "representation", "model", "label_set"]
    rows = []
    for key, frame in scores.groupby(keys, sort=False):
        expected = (42,) if key[1] == T3 else SEEDS
        if tuple(sorted(frame.seed)) != expected or frame.n.nunique() != 1:
            raise ValueError(f"incomplete seed panel: {key}")
        row = dict(zip(keys, key))
        for column in frame.columns:
            if column in keys or column == "seed":
                continue
            if column in {"n", "n_labels_in_set", "n_labels_present"}:
                row[column] = int(frame[column].iloc[0])
            else:
                row[column] = float(frame[column].mean())
        row.update(n_seeds=len(frame), seed_sd=frame.macro_f1.std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)
