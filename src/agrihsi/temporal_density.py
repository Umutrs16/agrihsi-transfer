"""Sentinel-2 temporal-density experiment.

Window offsets in the HDF5 names are 30 m pixel indices. They become map
coordinates only after an origin is estimated from a parcel envelope that
touches all four edges of the same acquisition. A partial envelope is never
used as the window rectangle, and missing dates are never interpolated.
"""

from __future__ import annotations

import calendar
import datetime as dt
from collections import defaultdict

import numpy as np

from agrihsi.metrics import macro_f1, paired_delta_bootstrap
from agrihsi.splits import parse_window

PIXEL_M = 30.0
WINDOW_M = 1920.0
GRID_M = 10.0
GRID_SIZE = 192
FULL_EDGE_TOLERANCE_M = 0.05
S2_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
PROTOCOLS = (
    "T0_original_monthly",
    "T1_one_per_month",
    "T2_two_per_month",
    "T3_four_per_month",
    "T4_all_valid",
    "T5_four_scene_monthly_composite",
    "T6_all_scene_monthly_composite",
)


def acquisition_key(window: str) -> tuple:
    parsed = parse_window(window)
    if parsed is None:
        raise ValueError(f"unrecognised window id: {window}")
    return (parsed["date"], parsed["clock"], parsed["scene"], parsed["tile"])


def is_full_edge(xmin: float, ymin: float, xmax: float, ymax: float) -> bool:
    return abs((xmax - xmin) - WINDOW_M) <= FULL_EDGE_TOLERANCE_M and abs((ymax - ymin) - WINDOW_M) <= FULL_EDGE_TOLERANCE_M


def origin_from_full_edge(x: int, y: int, xmin: float, ymax: float) -> tuple[float, float]:
    """Map origin for one acquisition. x increases east and y increases south."""
    return float(xmin) - PIXEL_M * int(x), float(ymax) + PIXEL_M * int(y)


def window_rectangle(origin_x: float, origin_y: float, x: int, y: int) -> tuple[float, float, float, float]:
    xmin = float(origin_x) + PIXEL_M * int(x)
    ymax = float(origin_y) - PIXEL_M * int(y)
    return xmin, ymax - WINDOW_M, xmin + WINDOW_M, ymax


def calibrate_acquisition(records: list[dict]) -> dict:
    """Estimate one origin from full-edge windows and test every other window.

    records need x, y, xmin, ymin, xmax, ymax. No origin is returned when the
    acquisition has no full-edge window or when full-edge windows disagree.
    """
    full = []
    for row in records:
        if is_full_edge(row["xmin"], row["ymin"], row["xmax"], row["ymax"]):
            ox, oy = origin_from_full_edge(row["x"], row["y"], row["xmin"], row["ymax"])
            full.append((ox, oy))
    if not full:
        return {"accepted": False, "reason": "no_full_edge_window", "n_windows": len(records)}
    ox = np.asarray([item[0] for item in full], dtype=np.float64)
    oy = np.asarray([item[1] for item in full], dtype=np.float64)
    if float(ox.max() - ox.min()) > FULL_EDGE_TOLERANCE_M or float(oy.max() - oy.min()) > FULL_EDGE_TOLERANCE_M:
        return {"accepted": False, "reason": "full_edge_origins_disagree", "n_windows": len(records)}
    origin_x, origin_y = float(ox[0]), float(oy[0])
    outside = []
    for row in records:
        xmin, ymin, xmax, ymax = window_rectangle(origin_x, origin_y, row["x"], row["y"])
        inside = (
            row["xmin"] >= xmin - FULL_EDGE_TOLERANCE_M
            and row["xmax"] <= xmax + FULL_EDGE_TOLERANCE_M
            and row["ymin"] >= ymin - FULL_EDGE_TOLERANCE_M
            and row["ymax"] <= ymax + FULL_EDGE_TOLERANCE_M
        )
        if not inside:
            outside.append(str(row.get("window", f"x{row['x']}_y{row['y']}")))
    return {
        "accepted": True,
        "reason": "ok" if not outside else "some_windows_outside_predicted_rectangle",
        "origin_x": origin_x,
        "origin_y": origin_y,
        "n_windows": len(records),
        "n_full_edge": len(full),
        "outside_windows": outside,
    }


def label_agreement(parcels, level2: np.ndarray, rectangle: tuple[float, float, float, float], level_field: str = "level2") -> dict:
    """Agreement of rasterized parcel codes with the HDF5 level-2 grid."""
    import geopandas as gpd
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    if not isinstance(parcels, gpd.GeoDataFrame):
        parcels = gpd.GeoDataFrame(parcels)
    xmin, ymin, xmax, ymax = rectangle
    transform = from_origin(xmin, ymax, GRID_M, GRID_M)
    shapes = []
    for geometry, code in zip(parcels.geometry, parcels[level_field]):
        if geometry is None or geometry.is_empty:
            continue
        shapes.append((geometry, int(code)))
    burned = rasterize(shapes, out_shape=(GRID_SIZE, GRID_SIZE), fill=0, transform=transform, dtype="int16")
    reference = np.asarray(level2)
    if reference.shape != (GRID_SIZE, GRID_SIZE):
        raise ValueError(f"expected a {GRID_SIZE} level-2 grid, got {reference.shape}")
    both = (burned > 0) & (reference > 0)
    overlap = int(both.sum())
    matched = int(((burned == reference) & both).sum())
    return {
        "overlap_pixels": overlap,
        "agreement": float(matched / overlap) if overlap else float("nan"),
        "burned_positive": int((burned > 0).sum()),
        "reference_positive": int((reference > 0).sum()),
    }


def segment_polygons(cube: dict, rectangle: tuple[float, float, float, float], min_area: int = 25) -> list[dict]:
    """Polygons of the same level-2 components used by the cached segments."""
    from rasterio.features import shapes
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from shapely.ops import unary_union

    from agrihsi.cache import _components, _weighted_means
    from agrihsi.scale import block_mean

    xmin, _ymin, _xmax, ymax = rectangle
    transform = from_origin(xmin, ymax, GRID_M, GRID_M)
    component, class_of = _components(np.asarray(cube["label"][1]))
    area = np.bincount(component.ravel(), minlength=int(component.max()) + 1 if component.max() else 1)
    keep = [index for index, class_id in class_of.items() if area[index] >= min_area]
    pooled = block_mean(np.asarray(cube["enmap"]), 1)
    means, _, _ = _weighted_means(pooled, component, 3)
    keep = [index for index in keep if np.isfinite(means[index]).all()]
    keep_set = set(keep)
    parts: dict[int, list] = {index: [] for index in keep}
    for geometry, value in shapes(np.asarray(component, dtype=np.int32), transform=transform):
        index = int(value)
        if index in keep_set:
            parts[index].append(shape(geometry))
    rows = []
    for local, index in enumerate(keep):
        if not parts[index]:
            raise RuntimeError(f"component {index} has no polygon")
        rows.append({
            "local_index": local,
            "component_id": int(index),
            "level2": int(class_of[index]),
            "area_pixels": int(area[index]),
            "geometry": unary_union(parts[index]) if len(parts[index]) > 1 else parts[index][0],
        })
    return rows


def _as_dates(values) -> list[dt.date]:
    dates = []
    for value in values:
        if isinstance(value, dt.datetime):
            dates.append(value.date())
        elif isinstance(value, dt.date):
            dates.append(value)
        else:
            text = str(value)[:10]
            dates.append(dt.date.fromisoformat(text))
    return dates


def _month_edges(year: int, month: int, n_bins: int = 4) -> list[float]:
    n_days = calendar.monthrange(year, month)[1]
    return [1.0 + index * n_days / n_bins for index in range(n_bins + 1)]


def _in_bin(day: int, low: float, high: float, last: bool) -> bool:
    if last:
        return low <= day <= high + 1e-9
    return low <= day < high


def select_nested(dates, valid: np.ndarray, cutoff: dt.date | None = None) -> dict[str, list[int]]:
    """Label-independent nested selection. T1 is contained in T2, T2 in T3, and T3 in T4.

    Four monthly bins are filled from the valid observations only. An empty bin
    stays empty. The single monthly date is the selected date closest to the
    middle of the month, and the two-date subset keeps that date plus the
    selected date farthest from it.
    """
    parsed = _as_dates(dates)
    valid = np.asarray(valid, dtype=bool)
    if len(parsed) != len(valid):
        raise ValueError("dates and the validity mask have different lengths")
    eligible = []
    for index, day in enumerate(parsed):
        if not valid[index]:
            continue
        if cutoff is not None and day > cutoff:
            continue
        eligible.append(index)
    by_month: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index in eligible:
        day = parsed[index]
        by_month[(day.year, day.month)].append(index)

    t3: list[int] = []
    t2: list[int] = []
    t1: list[int] = []
    for year, month in sorted(by_month):
        edges = _month_edges(year, month)
        chosen = []
        for bin_index in range(4):
            low, high = edges[bin_index], edges[bin_index + 1]
            members = [index for index in by_month[(year, month)] if _in_bin(parsed[index].day, low, high, bin_index == 3)]
            if not members:
                continue
            midpoint = (low + high) / 2.0
            best = min(members, key=lambda index: (abs(parsed[index].day - midpoint), parsed[index].toordinal(), index))
            chosen.append(best)
        if not chosen:
            continue
        monthly = min(chosen, key=lambda index: (abs(parsed[index].day - 15.5), parsed[index].toordinal(), index))
        if len(chosen) <= 2:
            pair = list(chosen)
        else:
            other = max(chosen, key=lambda index: (abs((parsed[index] - parsed[monthly]).days), -parsed[index].toordinal()))
            pair = [monthly, other]
        t3.extend(chosen)
        t2.extend(pair)
        t1.append(monthly)
    order = lambda indexes: sorted(set(indexes), key=lambda index: (parsed[index], index))
    selected = {"T4_all_valid": order(eligible), "T3_four_per_month": order(t3), "T2_two_per_month": order(t2), "T1_one_per_month": order(t1)}
    check_nested(selected)
    if cutoff is not None:
        for indexes in selected.values():
            if any(parsed[index] > cutoff for index in indexes):
                raise RuntimeError("a selected observation falls after the cutoff")
    return selected


def check_nested(selected: dict[str, list[int]]) -> None:
    t1, t2, t3, t4 = (set(selected[name]) for name in ("T1_one_per_month", "T2_two_per_month", "T3_four_per_month", "T4_all_valid"))
    if not t1 <= t2 <= t3 <= t4:
        raise RuntimeError("temporal subsets are not nested")


def segment_mean_composite(spectra: np.ndarray, indexes: list[int]) -> np.ndarray:
    """Mean of scene-level segment spectra. This is not a pixel composite."""
    if not indexes:
        return np.full(spectra.shape[1], np.nan, dtype=np.float64)
    block = np.asarray(spectra, dtype=np.float64)[np.asarray(indexes, dtype=int)]
    return np.nanmean(block, axis=0)


def gap_statistics(dates) -> tuple[float, float, int]:
    """Mean gap, maximum gap and count for a sorted acquisition list."""
    parsed = sorted(_as_dates(dates))
    if len(parsed) < 2:
        return float("nan"), float("nan"), len(parsed)
    delta = np.diff([day.toordinal() for day in parsed])
    return float(delta.mean()), float(delta.max()), len(parsed)


def bin_mean_features(spectra: np.ndarray, dates, valid: np.ndarray, cutoff: dt.date | None = None) -> np.ndarray:
    """Mean reflectance of every valid scene in each of four monthly bins.

    Empty bins stay missing. This is the fixed-length encoding of all valid
    observations; it does not interpolate a new date.
    """
    parsed = _as_dates(dates)
    valid = np.asarray(valid, dtype=bool)
    values = np.full((12, 4, spectra.shape[1]), np.nan, dtype=np.float64)
    counts = np.zeros((12, 4), dtype=np.int32)
    for index, day in enumerate(parsed):
        if not valid[index] or (cutoff is not None and day > cutoff):
            continue
        edges = _month_edges(day.year, day.month)
        slot = 3
        for candidate in range(4):
            if _in_bin(day.day, edges[candidate], edges[candidate + 1], candidate == 3):
                slot = candidate
                break
        month = day.month - 1
        current = values[month, slot]
        if counts[month, slot] == 0:
            values[month, slot] = spectra[index]
        else:
            values[month, slot] = current + (np.asarray(spectra[index], dtype=np.float64) - current) / (counts[month, slot] + 1)
        counts[month, slot] += 1
    return values.reshape(-1)


def fixed_slot_features(spectra: np.ndarray, dates, selected: dict[str, list[int]], protocol: str) -> np.ndarray:
    """Fixed month-by-slot reflectance for histogram gradient boosting, with gaps left as NaN."""
    if protocol not in {"T1_one_per_month", "T2_two_per_month", "T3_four_per_month"}:
        raise ValueError(f"{protocol} is not a fixed-slot protocol")
    capacity = {"T1_one_per_month": 1, "T2_two_per_month": 2, "T3_four_per_month": 4}[protocol]
    parsed = _as_dates(dates)
    values = np.full((12, capacity, spectra.shape[1]), np.nan, dtype=np.float64)
    filled = {(month, slot): False for month in range(1, 13) for slot in range(capacity)}
    for index in selected[protocol]:
        day = parsed[index]
        edges = _month_edges(day.year, day.month, capacity)
        slot = capacity - 1
        for candidate in range(capacity):
            if _in_bin(day.day, edges[candidate], edges[candidate + 1], candidate == capacity - 1):
                slot = candidate
                break
        # A nested lower-density date can fall in a higher bin than the reduced grid has.
        if filled[(day.month, slot)]:
            continue
        values[day.month - 1, slot] = spectra[index]
        filled[(day.month, slot)] = True
    return values.reshape(-1)


def density_interaction(y_true, low_h, low_m, high_h, high_m, tiles, labels, n_boot: int = 1000, seed: int = 20261210) -> dict:
    """Paired tile bootstrap of conditional gain at low density minus gain at high density.

    All four prediction vectors are scored on the same resampled tiles.
    """
    y_true = np.asarray(y_true)
    preds = [np.asarray(item) for item in (low_h, low_m, high_h, high_m)]
    labels = np.asarray(labels)

    def interaction(index):
        low = macro_f1(y_true[index], preds[0][index], labels) - macro_f1(y_true[index], preds[1][index], labels)
        high = macro_f1(y_true[index], preds[2][index], labels) - macro_f1(y_true[index], preds[3][index], labels)
        return low - high

    point = interaction(np.arange(len(y_true)))
    unique = np.unique(tiles)
    groups = [np.flatnonzero(np.asarray(tiles) == tile) for tile in unique]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, len(unique), size=len(unique))
        index = np.concatenate([groups[item] for item in chosen])
        draws[draw] = interaction(index)
    low, high = np.percentile(draws[np.isfinite(draws)], [2.5, 97.5])
    return {"estimate": float(point), "ci95": [float(low), float(high)], "n_boot": int(n_boot), "n_tiles": int(len(unique))}


def compositing_interaction(y_true, composite_h, composite_m, scene_h, scene_m, tiles, labels, n_boot: int = 1000, seed: int = 20261210) -> dict:
    """Paired bootstrap of conditional gain on the composite minus gain on the retained scenes."""
    return density_interaction(y_true, composite_h, composite_m, scene_h, scene_m, tiles, labels, n_boot=n_boot, seed=seed)


def temporal_gain_interval(y_true, pred_dense, pred_sparse, tiles, labels, n_boot: int = 1000, seed: int = 20261210) -> dict:
    return paired_delta_bootstrap(y_true, pred_dense, pred_sparse, tiles, labels, n_boot=n_boot, seed=seed)


def masked_temporal_transformer(n_bands: int = 10, n_classes: int = 22, static_dim: int = 0):
    """Small encoder for irregular acquisition sequences."""
    import torch
    from torch import nn

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.band = nn.Linear(n_bands + 2, 64)
            self.missing = nn.Parameter(torch.zeros(64))
            layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.1, batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=2)
            self.static = nn.Linear(static_dim, 64) if static_dim else None
            self.score = nn.Linear(128 if static_dim else 64, n_classes)

        def forward(self, spectra, doy, missing, static=None):
            angle = doy.float().unsqueeze(-1) / 365.25 * 2.0 * torch.pi
            timing = torch.cat([spectra, torch.sin(angle), torch.cos(angle)], dim=-1)
            token = self.band(timing)
            token = torch.where(missing.unsqueeze(-1), self.missing, token)
            hidden = self.encoder(token, src_key_padding_mask=missing)
            present = (~missing).float().unsqueeze(-1)
            pooled = (hidden * present).sum(dim=1) / present.sum(dim=1).clamp(min=1.0)
            if self.static is not None:
                pooled = torch.cat([pooled, self.static(static)], dim=-1)
            return self.score(pooled)

    return Encoder()
