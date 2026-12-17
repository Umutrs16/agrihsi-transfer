"""Segment coverage, date selection and paired controls on the frozen sampling panel."""

import numpy as np
import pandas as pd

from agrihsi.density_audit import SEEDS, month_bin
from agrihsi.temporal_density import S2_BANDS

PERIODS = ("annual", "enmap")
INPUTS = ("T", "TM", "TH")


def t3_jobs():
    """The four original seed-42 T/TH vectors are reused, not reselected."""
    return [(cut, seed, rep) for cut in PERIODS for seed in SEEDS for rep in INPUTS
            if seed != 42 or rep == "TM"]


def t3_design(selected, packed):
    """Check the original T3 inputs, then return tokens and a fixed-slot HGB design."""
    data = selected.sort_values(["row", "s2_date"])
    rows = data.row.to_numpy(dtype=np.int64)
    if packed.shape != (len(packed), 531) or not np.array_equal(np.unique(rows), np.arange(len(packed))):
        raise ValueError("T3 subjects or feature dimensions changed")
    bins = data.s2_date.map({d: month_bin(d) for d in data.s2_date.unique()}).to_numpy()
    if np.any(np.diff(rows * 48 + bins) <= 0):
        raise ValueError("multiple dates in one T3 calendar bin")
    # Source slots are left-aligned within each month, even when the first bin is empty.
    pos = (bins // 4) * 4 + data.groupby(["row", bins // 4], sort=False).cumcount().to_numpy()
    bands = data[list(S2_BANDS)].to_numpy(np.float32)
    flags = packed[:, 480:528]
    if not np.all(flags[rows, pos] == 1) or flags.sum() != len(rows):
        raise ValueError("packed T3 missingness differs from date selection")
    if not np.isfinite(bands).all() or not np.array_equal(
            packed[:, :480].reshape(-1, 48, len(S2_BANDS))[rows, pos], bands):
        raise ValueError("packed T3 spectra differ from daily input")
    counts = np.bincount(rows)
    np.testing.assert_array_equal(counts, packed[:, -1])
    fixed = np.full_like(packed, np.nan)
    fixed[:, 480:528] = 0
    fixed[rows, 480 + bins] = 1
    fixed[:, :480].reshape(-1, 48, len(S2_BANDS))[rows, bins] = bands
    fixed[:, -3:] = packed[:, -3:]  # unchanged gap summaries and count
    np.testing.assert_array_equal(fixed[:, 480:528].sum(axis=1), counts)
    np.testing.assert_array_equal(fixed[:, :480].reshape(-1, 48, len(S2_BANDS))[rows, bins], bands)
    doy = pd.to_datetime(data.s2_date, format="%Y-%m-%d").dt.dayofyear.to_numpy(np.int16)
    bounds = np.r_[0, counts.cumsum()]
    return [(bands[i:j], doy[i:j]) for i, j in zip(bounds[:-1], bounds[1:])], fixed


def area_fraction(segments, footprints):
    """Area of segment intersected with its footprint, both projected in the same equal-area CRS."""
    import shapely

    segments = np.asarray(segments)
    footprints = np.asarray(footprints)
    if segments.shape != footprints.shape:
        raise ValueError("unpaired footprints")
    part = ~shapely.covers(footprints, segments)
    c = np.ones(len(segments), float)
    c[part] = (shapely.area(shapely.intersection(segments[part], footprints[part]))
               / shapely.area(segments[part]))
    if not np.all((c >= 0) & (c <= 1 + 1e-9)):
        raise ValueError("undefined segment area or invalid intersection")
    return np.minimum(c, 1)


def effective(c, q):
    """Approximate clear support of the entire segment; not a new per-pixel reduction."""
    c, q = np.asarray(c), np.asarray(q)
    if c.shape != q.shape or not np.all((c >= 0) & (c <= 1) & (q >= .8) & (q <= 1 + 1e-9)):
        raise ValueError("invalid geometry or quality in retained records")
    return c * np.minimum(q, 1)


def day_flags(records, tiles, c):
    """Identify cross-tile days, the recorded first granule and better-covered alternatives."""
    rows = records.row.to_numpy(np.int64)
    codes, scenes = pd.factorize(records.scene)
    if (codes < 0).any() or rows.min() < 0 or rows.max() >= len(tiles) or len(c) != len(records):
        raise ValueError("invalid scene or segment reference")
    native = np.array([name[-6:] for name in scenes])[codes]
    dates = np.array([int(name[:8]) for name in scenes])[codes]
    _, dy, count = np.unique(rows * 100000000 + dates, return_inverse=True, return_counts=True)
    order = records.day_order.to_numpy(np.int64)
    first = order == 0
    if ((order < 0).any() or (order >= count[dy]).any()
            or not np.all(np.bincount(dy[first], minlength=len(count)) == 1)
            or len(np.unique(dy * count.max() + order)) != len(rows)):
        raise ValueError("invalid within-day order")
    same = native == np.asarray(tiles)[rows]
    first_tile = np.empty(len(count), dtype=native.dtype)
    first_tile[dy[first]] = native[first]
    crossed = np.zeros(len(count), bool)
    crossed[dy[native != first_tile[dy]]] = True
    best = np.zeros(len(count))
    np.maximum.at(best, dy, c)
    return dict(first=first, same=same, multiday=count[dy] > 1, cross_tile=crossed[dy],
                smaller=first & (c < best[dy] - 1e-6), better90=first & (c < .90) & (best[dy] >= .90))


def support_counts(panel, labels):
    """Count opportunities to learn a class, not merely its presence in test data."""
    records = []
    for j in sorted(panel.fold.unique()):
        train = panel[panel.fold != j]
        # np.unique in the original trainer sorts tile IDs; use the same tie rule.
        monitor = train.groupby("tile_id", sort=True).size().idxmax()
        outer = train.level2.value_counts()
        fit = train[train.tile_id != monitor].level2.value_counts()
        test = panel[panel.fold == j].level2.value_counts()
        for lab in labels:
            records.append(dict(fold=j, monitor=monitor, label=lab, outer=outer.get(lab, 0),
                                fit=fit.get(lab, 0), test=test.get(lab, 0)))
    return pd.DataFrame(records)


def metrics(truth, pred, sets):
    """Vary the scored labels only. Keep all subjects, including out-of-set false positives."""
    truth, pred = np.asarray(truth), np.asarray(pred)
    if truth.shape != pred.shape or not len(truth) or np.any(pred < 0):
        raise ValueError("incomplete labels")
    n = int(max(truth.max(), pred.max(), max(max(s) for s in sets.values()))) + 1
    actual = np.bincount(truth, minlength=n)
    calls = np.bincount(pred, minlength=n)
    hits = np.bincount(truth[truth == pred], minlength=n)
    f1 = np.divide(2. * hits, actual + calls, out=np.zeros(n), where=actual > 0)
    out = {"overall_accuracy": np.mean(truth == pred), "weighted_all": np.average(f1, weights=actual)}
    for name, labels in sets.items():
        present = np.asarray(labels)[actual[labels] > 0]
        out[name] = np.mean(f1[present])
        if name == "primary":
            out["weighted_primary"] = np.average(f1[present], weights=actual[present])
    return out


def gain_shift(left, right):
    """Each matrix has paired rows for seeds and paired columns for tile draws."""
    arrays = [m[k] for m in (left, right) for k in ("TH", "TM")]
    if len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 2:
        raise ValueError("unpaired seeds or draws")
    return (arrays[0] - arrays[1]) - (arrays[2] - arrays[3])
