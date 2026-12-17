"""Histogram gradient boosting on phenological summaries of the real scene dates.

The summaries use only acquisitions on or before the cutoff. Empty statistics
stay missing and are filled from the training fold. This is a representation
check, not a new sampling protocol.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from agrihsi.revision import _fit_matrix
from agrihsi.revision_design import score_set
from agrihsi.temporal_density import S2_BANDS

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs" / "temporal_density"
_spec = importlib.util.spec_from_file_location("train_temporal_density", Path(__file__).with_name("train_temporal_density.py"))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


def _index(spectra: np.ndarray, kind: str) -> np.ndarray:
    blue, red, nir, swir = spectra[:, 0], spectra[:, 2], spectra[:, 6], spectra[:, 8]
    if kind == "ndvi":
        denom = nir + red
        return np.divide(nir - red, denom, out=np.full(len(spectra), np.nan), where=np.abs(denom) > 1e-6)
    if kind == "evi":
        denom = nir + 6.0 * red - 7.5 * blue + 1.0
        return np.divide(2.5 * (nir - red), denom, out=np.full(len(spectra), np.nan), where=np.abs(denom) > 1e-6)
    denom = nir + swir
    return np.divide(nir - swir, denom, out=np.full(len(spectra), np.nan), where=np.abs(denom) > 1e-6)


def _summarize(values: np.ndarray) -> list[float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [float("nan")] * 8
    return [
        float(np.mean(finite)), float(np.median(finite)), float(np.std(finite)),
        float(np.percentile(finite, 25)), float(np.percentile(finite, 75)),
        float(np.min(finite)), float(np.max(finite)), float(np.max(finite) - np.min(finite)),
    ]


def _phenology(values: np.ndarray, ordinal: np.ndarray) -> list[float]:
    finite = np.isfinite(values)
    if int(finite.sum()) == 0:
        return [float("nan")] * 12
    series = values[finite]
    days = ordinal[finite]
    base = _summarize(series)
    peak = int(np.argmax(series))
    peak_doy = float(pd.Timestamp(days[peak], unit="D").dayofyear)
    rise = fall = float("nan")
    if peak > 0 and days[peak] != days[0]:
        rise = float((series[peak] - series[0]) / (days[peak] - days[0]))
    if peak < len(series) - 1 and days[-1] != days[peak]:
        fall = float((series[-1] - series[peak]) / (days[-1] - days[peak]))
    span = max(int(days[-1] - days[0]), 1)
    integral = float(np.trapezoid(series, days) / span)
    return base + [peak_doy, rise, fall, integral]


def _vector(dates: np.ndarray, spectra: np.ndarray) -> np.ndarray:
    if len(dates) == 0:
        return np.full(121, np.nan, dtype=np.float64)
    order = np.argsort(dates)
    dates = dates[order]
    spectra = spectra[order]
    ordinal = dates.astype("datetime64[D]").astype(np.int64)
    parts = []
    for band in range(spectra.shape[1]):
        parts.extend(_summarize(spectra[:, band]))
    indices = {name: _index(spectra, name) for name in ("ndvi", "evi", "lswi")}
    for name in ("ndvi", "evi", "lswi"):
        parts.extend(_phenology(indices[name], ordinal))
    gaps = np.diff(ordinal)
    ndvi = indices["ndvi"]
    successive = np.abs(np.diff(ndvi))
    valid_step = np.isfinite(successive) & (gaps > 0)
    parts.extend([
        float(len(dates)),
        float(np.mean(gaps)) if len(gaps) else float("nan"),
        float(np.max(gaps)) if len(gaps) else float("nan"),
        float(np.mean(successive[valid_step])) if np.any(valid_step) else float("nan"),
        float(np.mean(successive[valid_step] / gaps[valid_step])) if np.any(valid_step) else float("nan"),
    ])
    vector = np.asarray(parts, dtype=np.float64)
    if vector.size != 121:
        raise RuntimeError(f"phenology vector has length {vector.size}")
    return vector


def _matrices(frame: pd.DataFrame, segments: pd.DataFrame) -> dict[str, np.ndarray]:
    order = {segment_id: index for index, segment_id in enumerate(segments["segment_id"].astype(str))}
    frame = frame[frame["segment_id"].isin(order)].copy()
    spectra = frame.loc[:, list(S2_BANDS)].to_numpy(dtype=np.float64)
    valid = (frame["valid_fraction"].to_numpy(dtype=float) >= 0.80) & np.isfinite(spectra).all(axis=1)
    spectra = spectra[valid]
    kept = frame.loc[valid, ["segment_id", "s2_date"]].copy()
    kept["row"] = kept["segment_id"].map(order).astype(int)
    rows = kept["row"].to_numpy()
    dates = pd.to_datetime(kept["s2_date"].astype(str).str.slice(0, 10)).to_numpy()
    sequence = np.argsort(rows, kind="mergesort")
    rows = rows[sequence]
    dates = dates[sequence]
    spectra = spectra[sequence]
    annual = np.full((len(segments), 121), np.nan, dtype=np.float64)
    limited = np.full((len(segments), 121), np.nan, dtype=np.float64)
    enmap = pd.to_datetime(segments["enmap_date"].astype(int).astype(str), format="%Y%m%d").to_numpy()
    bounds = np.append(np.flatnonzero(np.diff(rows, prepend=-1)), len(rows))
    for start, stop in zip(bounds[:-1], bounds[1:]):
        row = int(rows[start])
        block_dates = dates[start:stop]
        block_spectra = spectra[start:stop]
        annual[row] = _vector(block_dates, block_spectra)
        keep = block_dates <= enmap[row]
        limited[row] = _vector(block_dates[keep], block_spectra[keep])
        if row % 10000 == 0:
            print(f"phenology features {row}", flush=True)
    return {"annual": annual, "enmap": limited}


def main() -> None:
    geometries = pd.read_parquet(OUT / "segment_geometries.parquet")
    segments = pd.DataFrame(geometries.drop(columns="geometry")).reset_index(drop=True)
    print("loading scene table", flush=True)
    scenes = _module._scene_frame()
    segments = segments[segments["segment_id"].isin(set(scenes["segment_id"]))].reset_index(drop=True)
    print(f"summarising {len(segments)} segments", flush=True)
    features = _matrices(scenes, segments)
    del scenes
    static = _module._load_static(segments)
    labels = static["published_labels"]
    rows = []
    prediction_dir = OUT / "predictions"
    for mode, matrix in features.items():
        predicted = np.full(len(segments), -1, dtype=np.int16)
        for fold_id in range(5):
            test = np.flatnonzero(static["fold"] == fold_id)
            train = np.flatnonzero(static["fold"] != fold_id)
            predicted[test] = _fit_matrix(matrix[train], static["y"][train], matrix[test], "hgb")
            print(f"phenology {mode} fold {fold_id}", flush=True)
        if np.any(predicted < 0):
            raise RuntimeError(f"{mode} phenology left segments unassigned")
        np.save(prediction_dir / f"phenology_{mode}.npy", predicted)
        score = score_set(static["y"], predicted, labels)
        score.update({
            "cutoff": mode, "protocol": "phenology_all_valid", "representation": "T",
            "model": "histogram_gradient_boosting", "label_set": "published_well_supported",
        })
        rows.append(score)
        print(f"phenology {mode} macro_f1 {score['macro_f1']:.4f}", flush=True)
    existing = pd.read_csv(OUT / "absolute_metrics.csv")
    existing = existing[~((existing["protocol"] == "phenology_all_valid") & (existing["model"] == "histogram_gradient_boosting"))]
    pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).to_csv(OUT / "absolute_metrics.csv", index=False)


if __name__ == "__main__":
    main()
