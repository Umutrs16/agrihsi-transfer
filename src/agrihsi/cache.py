"""Build one record per connected crop region.

A region is a 4-connected component of a single level-2 label on the 10 m
grid. It is a map segment, not a cadastral parcel: the HDF5 windows do not
include an affine transform, so the downloaded boundary archive is not joined.

At every coarser scale the reflectance of a whole coarse pixel is averaged
first, including neighbouring classes, and the segment then receives the
area-weighted mean of the coarse pixels it touches. That is the mixed-pixel
observation, not a pure spectrum recomputed from the fine pixels.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from tqdm import tqdm

from agrihsi.scale import block_mean

CACHE_VERSION = 1
ENMAP_KEYS = ("EnMAP_data", "EnMAP", "enmap")
S2_KEYS = ("S2_data", "S2", "s2")
LABEL_KEYS = ("label", "labels")
PRIOR_KEYS = ("priors", "prior")
STRUCTURE = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
SCALES = ((30, 1), (60, 2), (120, 4), (240, 8))


def discover_h5(root: Path) -> dict[str, Path]:
    found = {}
    for path in Path(root).rglob("*.h5"):
        found[path.stem] = path
    if not found:
        for path in Path(root).rglob("*.hdf5"):
            found[path.stem] = path
    return found


def _first_key(handle: h5py.File, keys: tuple[str, ...]) -> str:
    for key in keys:
        if key in handle:
            return key
    raise KeyError(f"none of {keys} in {list(handle.keys())}")


def _spectral_first(array: np.ndarray, spatial: int) -> np.ndarray:
    shape = array.shape
    odd = [axis for axis, size in enumerate(shape) if size != spatial]
    if shape.count(spatial) < 2 or len(odd) != 1:
        raise ValueError(f"cannot find the spectral axis in shape {shape}")
    return np.moveaxis(array, odd[0], 0)


def _canonicalize_s2(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 4:
        raise ValueError(f"S2 ndim {array.ndim}")
    spatial_axes = [axis for axis, size in enumerate(array.shape) if size == 192]
    if len(spatial_axes) != 2:
        raise ValueError(f"S2 shape {array.shape} does not have a 192 x 192 grid")
    remaining = [axis for axis in range(4) if axis not in spatial_axes]
    band_axis = next(axis for axis in remaining if array.shape[axis] == 10)
    time_axis = next(axis for axis in remaining if axis != band_axis)
    return np.moveaxis(array, [time_axis, band_axis, *spatial_axes], [0, 1, 2, 3])


def _canonicalize_label(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim != 3:
        raise ValueError(f"label ndim {array.ndim}")
    level_axes = [axis for axis, size in enumerate(array.shape) if size == 4]
    if len(level_axes) != 1:
        raise ValueError(f"label shape {array.shape}")
    return np.moveaxis(array, level_axes[0], 0)


def _sample_p99(array: np.ndarray) -> float:
    flat = np.abs(np.asarray(array, dtype=np.float64).ravel())
    step = max(1, flat.size // 4000)
    return float(np.percentile(flat[::step], 99))


def reflectance_divisor(array: np.ndarray) -> float:
    """EnMAP and Sentinel-2 archives store reflectance times 10,000."""
    return 10000.0 if _sample_p99(array) > 2.0 else 1.0


def read_window(path: Path, enmap_divisor: float | None = None, s2_divisor: float | None = None) -> dict:
    with h5py.File(path, "r") as handle:
        enmap = np.asarray(handle[_first_key(handle, ENMAP_KEYS)])
        s2 = np.asarray(handle[_first_key(handle, S2_KEYS)])
        label = np.asarray(handle[_first_key(handle, LABEL_KEYS)])
        if any(key in handle for key in PRIOR_KEYS):
            prior = np.asarray(handle[_first_key(handle, PRIOR_KEYS)])
        else:
            prior = np.zeros_like(label)
    enmap = _spectral_first(enmap, 64).astype(np.float32)
    s2 = _canonicalize_s2(s2).astype(np.float32)
    label = _canonicalize_label(label)
    prior = _canonicalize_label(prior)
    observed_enmap = reflectance_divisor(enmap)
    observed_s2 = reflectance_divisor(s2)
    if enmap_divisor is None:
        enmap_divisor = observed_enmap
    if s2_divisor is None:
        s2_divisor = observed_s2
    return {
        "enmap": enmap / np.float32(enmap_divisor),
        "s2": s2 / np.float32(s2_divisor),
        "label": label.astype(np.int16, copy=False),
        "prior": prior.astype(np.int16, copy=False),
        "enmap_divisor": float(enmap_divisor),
        "s2_divisor": float(s2_divisor),
        "observed_enmap_divisor": float(observed_enmap),
        "observed_s2_divisor": float(observed_s2),
    }


def _components(level2: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    component = np.zeros(level2.shape, dtype=np.int32)
    class_of: dict[int, int] = {}
    next_id = 1
    for class_id in np.unique(level2):
        if int(class_id) == 0:
            continue
        labeled, count = ndimage.label(level2 == class_id, structure=STRUCTURE)
        for local in range(1, count + 1):
            component[labeled == local] = next_id
            class_of[next_id] = int(class_id)
            next_id += 1
    return component, class_of


def _weighted_means(cube: np.ndarray, component: np.ndarray, factor_10m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bands, height, width = cube.shape
    expected = (height * factor_10m, width * factor_10m)
    if component.shape != expected:
        raise ValueError(f"component grid {component.shape} does not match factor {factor_10m} and cube {cube.shape}")
    rows = np.arange(component.shape[0])[:, None] // factor_10m
    cols = np.arange(component.shape[1])[None, :] // factor_10m
    cell = (rows * width + cols).ravel()
    flat_component = component.ravel()
    valid = flat_component > 0
    n_components = int(flat_component.max()) if flat_component.size else 0
    summed = np.zeros((n_components + 1, bands), dtype=np.float64)
    weights = np.zeros(n_components + 1, dtype=np.float64)
    if not np.any(valid):
        return summed, weights, np.zeros(n_components + 1, dtype=np.float64)
    spectra = np.moveaxis(cube, 0, -1).reshape(-1, bands)[cell[valid]]
    np.add.at(summed, flat_component[valid], spectra)
    np.add.at(weights, flat_component[valid], 1.0)
    pair = flat_component[valid].astype(np.int64) * (height * width) + cell[valid].astype(np.int64)
    n_cells = np.zeros(n_components + 1, dtype=np.int32)
    unique_pairs = np.unique(pair)
    np.add.at(n_cells, unique_pairs // (height * width), 1)
    means = np.divide(summed, weights[:, None], out=np.zeros_like(summed), where=weights[:, None] > 0)
    cell_area = float(factor_10m * factor_10m)
    purity = np.divide(weights, n_cells * cell_area, out=np.zeros(n_components + 1, dtype=np.float64), where=n_cells > 0)
    return means, weights, purity


def _majority(values: np.ndarray) -> tuple[int, float]:
    positive = values[values > 0]
    if positive.size == 0:
        return 0, 0.0
    ids, counts = np.unique(positive, return_counts=True)
    winner = int(ids[int(np.argmax(counts))])
    return winner, float(counts.max() / positive.size)


def extract_segments(cube: dict, min_area: int = 25) -> dict[str, np.ndarray]:
    enmap = cube["enmap"]
    s2 = cube["s2"]
    label = cube["label"]
    prior = cube["prior"]
    if enmap.shape[1:] != (64, 64) or label.shape[1:] != (192, 192) or s2.shape[2:] != (192, 192):
        raise ValueError(f"unexpected shapes enmap {enmap.shape} s2 {s2.shape} label {label.shape}")
    if s2.shape[1] != 10 or label.shape[0] != 4:
        raise ValueError("expected 10 Sentinel-2 bands and 4 label levels")
    component, class_of = _components(label[1])
    area = np.bincount(component.ravel(), minlength=int(component.max()) + 1 if component.max() else 1)
    keep = [index for index, class_id in class_of.items() if area[index] >= min_area]
    empty = {
        "level2": np.zeros(0, np.int16),
        "area": np.zeros(0, np.int32),
    }
    if not keep:
        return empty
    hsi = {}
    purity = {}
    s2_means = {}
    for metres, factor in SCALES:
        pooled = block_mean(enmap, factor)
        means, _, pure = _weighted_means(pooled, component, 3 * factor)
        hsi[metres] = means
        purity[metres] = pure
        pooled_s2 = block_mean(s2.reshape(-1, 192, 192), 3 * factor).reshape(s2.shape[0], 10, 64 // factor, 64 // factor)
        # _weighted_means expects (bands, H, W). Stack time into bands, then split.
        stacked = pooled_s2.reshape(-1, pooled_s2.shape[-2], pooled_s2.shape[-1])
        mixed, _, _ = _weighted_means(stacked, component, 3 * factor)
        s2_means[metres] = mixed.reshape(mixed.shape[0], s2.shape[0], 10)

    level_modes = {level: [] for level in (1, 2, 3, 4)}
    prior_modes = {level: [] for level in (1, 2, 3, 4)}
    level4_fraction = []
    kept_area = []
    for index in keep:
        pixels = component == index
        mode = {}
        for level in (1, 2, 3, 4):
            winner, fraction = _majority(label[level - 1][pixels])
            mode[level] = winner
            if level == 4:
                level4_fraction.append(fraction)
        if mode[2] != class_of[index]:
            raise RuntimeError("level-2 component changed class")
        for level in (1, 2, 3, 4):
            level_modes[level].append(mode[level])
            prior_winner, _ = _majority(prior[level - 1][pixels])
            prior_modes[level].append(prior_winner)
        kept_area.append(int(area[index]))
    keep_arr = np.asarray(keep, dtype=int)
    finite = np.isfinite(hsi[30][keep_arr]).all(axis=1)
    if not np.any(finite):
        return empty
    keep_arr = keep_arr[finite]
    selector = np.isin(np.asarray(keep), keep_arr)
    out = {
        "area": np.asarray(kept_area, dtype=np.int32)[selector],
        "level4_fraction": np.asarray(level4_fraction, dtype=np.float32)[selector],
    }
    for level in (1, 2, 3, 4):
        out[f"level{level}"] = np.asarray(level_modes[level], dtype=np.int16)[selector]
        out[f"prior{level}"] = np.asarray(prior_modes[level], dtype=np.int16)[selector]
    for metres, _factor in SCALES:
        out[f"hsi_{metres}"] = hsi[metres][keep_arr].astype(np.float32)
        out[f"purity_{metres}"] = purity[metres][keep_arr].astype(np.float32)
        out[f"s2_{metres}"] = s2_means[metres][keep_arr].astype(np.float32)
    return out


def build_cache(h5_root: Path, windows: list[dict], destination: Path, min_area: int = 25) -> dict:
    files = discover_h5(h5_root)
    missing = [row["window"] for row in windows if row["window"] not in files]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed windows have no HDF5 file, for example {missing[:3]}")
    first = read_window(files[windows[0]["window"]])
    enmap_divisor = first["enmap_divisor"]
    s2_divisor = first["s2_divisor"]
    time_steps = int(first["s2"].shape[0])
    n_bands = int(first["enmap"].shape[0])
    columns: dict[str, list] = {}
    meta_rows: list[dict] = []
    for row in tqdm(windows, desc="segment windows"):
        cube = read_window(files[row["window"]], enmap_divisor, s2_divisor)
        if cube["observed_enmap_divisor"] != enmap_divisor or cube["observed_s2_divisor"] != s2_divisor:
            raise RuntimeError(f"reflectance scale changed at {row['window']}")
        if cube["s2"].shape[0] != time_steps or cube["enmap"].shape[0] != n_bands:
            raise RuntimeError(f"array rank changed at {row['window']}")
        extracted = extract_segments(cube, min_area=min_area)
        count = int(extracted["area"].shape[0]) if "area" in extracted else 0
        if count == 0:
            continue
        for key, value in extracted.items():
            columns.setdefault(key, []).append(value)
        meta_rows.extend([row] * count)
    if not meta_rows:
        raise RuntimeError("no crop segments were extracted")
    stacked = {key: np.concatenate(value, axis=0) for key, value in columns.items()}
    stacked["window"] = np.asarray([row["window"] for row in meta_rows], dtype="U80")
    stacked["tile"] = np.asarray([row["tile"] for row in meta_rows], dtype="U8")
    for field in ("date", "year", "month", "x", "y", "utm_zone"):
        stacked[field] = np.asarray([row[field] for row in meta_rows], dtype=np.int32)
    stacked["official_split"] = np.asarray([row["official_split"] for row in meta_rows], dtype="U8")
    stacked["after_swir_change"] = np.asarray([row["after_swir_change"] for row in meta_rows], dtype=bool)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, **stacked)
    summary = {
        "cache_version": CACHE_VERSION,
        "n_segments": int(stacked["area"].shape[0]),
        "n_windows_with_segments": int(len(set(stacked["window"].tolist()))),
        "n_bands": n_bands,
        "n_time": time_steps,
        "enmap_divisor": enmap_divisor,
        "s2_divisor": s2_divisor,
        "min_area_pixels": min_area,
        "scales_m": [metres for metres, _ in SCALES],
    }
    destination.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
