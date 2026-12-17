"""Fit the temporal-density comparisons on the located segments.

Every protocol is scored on the same segments. Missing scenes stay missing;
they are not interpolated. T6 is the pixel-mean monthly composite. T5 is added
only when that same-scene pixel composite has been exported.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from agrihsi.labels import load_hierarchy
from agrihsi.metrics import class_f1
from agrihsi.revision import SEED, _fit_matrix, _select_map, _weights_for, load_measured_srf
from agrihsi.revision_design import frames_available, masked_series, score_set, supported_labels
from agrihsi.srf import apply_srf, load_enmap_nominal_bands
from agrihsi.temporal_density import (
    S2_BANDS,
    bin_mean_features,
    compositing_interaction,
    density_interaction,
    gap_statistics,
    select_nested,
    temporal_gain_interval,
)

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs" / "temporal_density"
TABLES = OUT / "s2_tables"
N_BOOT = 2000
PROTOCOLS = ("T0_original_monthly", "T1_one_per_month", "T2_two_per_month", "T3_four_per_month", "T4_all_valid", "T6_monthly_pixel_composite")
SCENE_PROTOCOLS = {"T1_one_per_month": "T1_one_per_month", "T2_two_per_month": "T2_two_per_month", "T3_four_per_month": "T3_four_per_month"}


def _date_array(values: pd.Series) -> np.ndarray:
    text = values.astype(str).str.slice(0, 10)
    return text.to_numpy()


def _load_static(segments: pd.DataFrame) -> dict:
    cache_path = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop")) / "cache" / "parcels.npz"
    cache = np.load(cache_path, mmap_mode="r")
    index = segments["cache_row"].to_numpy()
    meta = np.load(PROJECT / "outputs" / "revision" / "window_metadata.npz")
    date_of = {str(window): row for row, window in enumerate(meta["window"])}
    windows = np.asarray(cache["window"][index]).astype(str)
    s2_dates = np.asarray([meta["s2_date"][date_of[window]] for window in windows], dtype=np.int32)
    manifest = pd.read_csv(PROJECT / "outputs" / "revision" / "spatial_fold_manifest.csv")
    fold_of = dict(zip(manifest["tile"], manifest["fold"]))
    tiles = np.asarray(cache["tile"][index]).astype(str)
    for column, values in (("window", windows), ("tile_id", tiles), ("level2", cache["level2"][index]),
                           ("enmap_date", cache["date"][index])):
        np.testing.assert_array_equal(segments[column].to_numpy(), values, err_msg=column)
    missing = sorted(set(tiles) - set(fold_of))
    if missing:
        raise RuntimeError(f"tiles without a published fold: {missing[:5]}")
    stored = json.loads((PROJECT / "outputs" / "revision" / "revision_results.json").read_text(encoding="utf-8"))
    return {
        "y": np.asarray(cache["level2"][index], dtype=np.int32),
        "hsi": np.asarray(cache["hsi_30"][index], dtype=np.float32),
        "s2": np.asarray(cache["s2_30"][index], dtype=np.float32),
        "tiles": tiles,
        "years": np.asarray(cache["year"][index], dtype=np.int32),
        "months": np.asarray(cache["month"][index], dtype=np.int32),
        "enmap_date": np.asarray(cache["date"][index], dtype=np.int32),
        "s2_dates": s2_dates,
        "fold": np.asarray([int(fold_of[tile]) for tile in tiles], dtype=np.int16),
        "published_labels": np.asarray(stored["protocol"]["well_supported"]["ids"], dtype=np.int32),
    }


def _scene_frame() -> pd.DataFrame:
    from prepare_density_audit import batches, segment_index

    files = sorted(TABLES.glob("H2CropS2_full_*.csv"))
    if not files:
        raise FileNotFoundError("no full-sample Sentinel-2 scene tables have been downloaded")
    frames = [block.drop(columns="row") for _, block in batches(files, segment_index())]
    frame = pd.concat(frames, ignore_index=True)
    frame["s2_date"] = _date_array(frame["s2_date"])
    for band in S2_BANDS:
        frame[band] = pd.to_numeric(frame[band], errors="coerce")
    frame["valid_fraction"] = pd.to_numeric(frame["valid_fraction"], errors="coerce")
    frame = frame.drop_duplicates(["segment_id", "image_id", "s2_date"])
    return frame


def _read_composite(pattern: str) -> pd.DataFrame | None:
    files = sorted(TABLES.glob(pattern))
    if not files:
        return None
    frame = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    frame["month"] = pd.to_numeric(frame["month"], errors="coerce").astype("Int64")
    for band in S2_BANDS:
        frame[band] = pd.to_numeric(frame[band], errors="coerce")
    frame["valid_fraction"] = pd.to_numeric(frame["valid_fraction"], errors="coerce")
    return frame


def _cutoff_stamp(mode: str, year: int, enmap_date: int) -> str:
    if mode == "annual":
        return f"{int(year):04d}-12-31"
    text = f"{int(enmap_date):08d}"
    return f"{text[:4]}-{text[4:6]}-{text[6:8]}"


def _ordered_slots(spectra: np.ndarray, dates, indexes: list[int], capacity: int) -> np.ndarray:
    """Place the selected dates of each month in time order. Unused slots stay missing."""
    parsed = [np.datetime64(str(day)[:10]) for day in dates]
    values = np.full((12, capacity, spectra.shape[1]), np.nan, dtype=np.float64)
    by_month: dict[int, list[int]] = {}
    for index in indexes:
        month = int(str(parsed[index])[5:7])
        by_month.setdefault(month, []).append(index)
    for month, members in by_month.items():
        members = sorted(members, key=lambda index: parsed[index])[:capacity]
        for slot, index in enumerate(members):
            values[month - 1, slot] = spectra[index]
    return values.reshape(-1)


def _features_for_segment(dates, spectra, valid, protocol: str) -> np.ndarray:
    keep = np.asarray(valid, dtype=bool)
    if protocol == "T4_all_valid":
        values = bin_mean_features(spectra, dates, keep, cutoff=None)
        used = [day for day, flag in zip(dates, keep) if flag]
    else:
        selected = select_nested(list(dates), keep, cutoff=None)
        capacity = {"T1_one_per_month": 1, "T2_two_per_month": 2, "T3_four_per_month": 4}[protocol]
        values = _ordered_slots(spectra, dates, selected[protocol], capacity)
        used = [dates[index] for index in selected[protocol]]
    gaps = gap_statistics(used)
    flags = np.isfinite(np.asarray(values, dtype=np.float64).reshape(-1, len(S2_BANDS))[:, 0]).astype(np.float64)
    return np.concatenate([values, flags, np.asarray(gaps, dtype=np.float64)])


def build_scene_features(segments: pd.DataFrame, scenes: pd.DataFrame) -> dict[str, np.ndarray]:
    order = {segment_id: index for index, segment_id in enumerate(segments["segment_id"])}
    present = scenes["segment_id"].isin(order)
    scenes = scenes.loc[present].copy()
    scenes["row"] = scenes["segment_id"].map(order).astype(int)
    scenes = scenes.sort_values(["row", "s2_date"])
    width = None
    outputs = {}
    for mode in ("annual", "enmap"):
        for protocol in ("T1_one_per_month", "T2_two_per_month", "T3_four_per_month", "T4_all_valid"):
            outputs[(mode, protocol)] = None
    rows = scenes["row"].to_numpy()
    dates = scenes["s2_date"].to_numpy()
    valid = (scenes["valid_fraction"].to_numpy(dtype=float) >= 0.80) & np.isfinite(scenes.loc[:, S2_BANDS].to_numpy(dtype=float)).all(axis=1)
    spectra = scenes.loc[:, S2_BANDS].to_numpy(dtype=np.float64)
    annual = {
        position: _cutoff_stamp("annual", int(year), int(stamp))
        for position, (year, stamp) in enumerate(zip(segments["year"], segments["enmap_date"]))
    }
    enmap = {
        position: _cutoff_stamp("enmap", int(year), int(stamp))
        for position, (year, stamp) in enumerate(zip(segments["year"], segments["enmap_date"]))
    }
    bounds = np.flatnonzero(np.diff(rows, prepend=-1))
    bounds = np.append(bounds, len(rows))
    cursor = {key: 0 for key in outputs}
    arrays = {}
    density_rows = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        row = int(rows[start])
        block_dates = dates[start:stop]
        block_spectra = spectra[start:stop]
        block_valid = valid[start:stop]
        observed = [day for day, flag in zip(block_dates, block_valid) if flag and str(day) <= annual[row]]
        mean_gap, max_gap, count = gap_statistics(observed)
        density_rows.append({"segment_id": segments["segment_id"].iloc[row], "n_valid": count, "mean_gap": mean_gap, "max_gap": max_gap})
        for mode, limit in (("annual", annual[row]), ("enmap", enmap[row])):
            usable_dates = block_dates
            usable_valid = np.asarray([bool(flag) and str(day) <= limit for day, flag in zip(block_dates, block_valid)])
            for protocol in ("T1_one_per_month", "T2_two_per_month", "T3_four_per_month", "T4_all_valid"):
                vector = _features_for_segment(usable_dates, block_spectra, usable_valid, protocol)
                key = (mode, protocol)
                if arrays.get(key) is None:
                    arrays[key] = np.full((len(segments), vector.size), np.nan, dtype=np.float32)
                arrays[key][row] = vector
                cursor[key] += 1
    pd.DataFrame(density_rows).to_csv(OUT / "observation_density.csv", index=False)
    return arrays


def _t0_features(static: dict, mode: str) -> np.ndarray:
    if mode == "annual":
        available = np.ones(static["s2"].shape[:2], dtype=bool)
    else:
        available = frames_available(static["s2_dates"], static["enmap_date"])
    return masked_series(static["s2"], available)


def _t6_features(segments: pd.DataFrame, monthly: pd.DataFrame, static: dict, mode: str) -> np.ndarray:
    if mode != "annual":
        raise ValueError("Full-month pixel products are annual only; filter individual scenes first.")
    values = np.full((len(segments), 12, len(S2_BANDS)), np.nan, dtype=np.float32)
    order = {segment_id: index for index, segment_id in enumerate(segments["segment_id"])}
    for record in monthly.itertuples(index=False):
        row = order.get(record.segment_id)
        if row is None or pd.isna(record.month):
            continue
        month = int(record.month)
        spectrum = [getattr(record, band) for band in S2_BANDS]
        if np.isfinite(spectrum).all():
            values[row, month - 1] = spectrum
    available = np.isfinite(values[:, :, 0])
    return masked_series(values, available)


def _simulated(static: dict, train: np.ndarray, centres: np.ndarray, measured: dict) -> tuple[np.ndarray, str]:
    month = np.clip(static["months"] - 1, 0, static["s2"].shape[1] - 1)
    observed = static["s2"][train, month[train], :]
    selection = _select_map(static["hsi"][train], observed, centres, measured)
    weights = _weights_for(np.asarray(selection["wavelengths"]), "s2a", measured)
    return apply_srf(static["hsi"], weights).astype(np.float32), selection["chosen_map"]


def _fit_all(static: dict, features: dict[tuple, np.ndarray], monthly_features: dict[str, np.ndarray] | None, four_scene_features: dict[str, np.ndarray] | None) -> None:
    labels = static["published_labels"]
    located = supported_labels(static["y"], static["tiles"], 100, 3)
    prediction_dir = OUT / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    centres, _fwhm = load_enmap_nominal_bands(PROJECT / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(PROJECT / "resources" / "S2_SRF_v4.xlsx")
    simulated = {}
    components = {}
    rows = []
    stored_pred = {}
    for mode in ("annual", "enmap"):
        # T0 has archive reference dates; the reconstructed T5/T6 products
        # average whole months and cannot be truncated using those dates.
        protocols = [name for name in PROTOCOLS if name != "T6_monthly_pixel_composite"
                     or (monthly_features is not None and mode == "annual")]
        if four_scene_features is not None and mode == "annual":
            protocols = [*protocols, "T5_four_scene_pixel_composite"]
        if mode == "annual" and (mode, "T3_shared_scenes") in features:
            protocols = [*protocols, "T3_shared_scenes"]
        for protocol in protocols:
            if protocol == "T0_original_monthly":
                matrix = _t0_features(static, mode)
            elif protocol == "T6_monthly_pixel_composite":
                matrix = monthly_features[mode]
            elif protocol == "T5_four_scene_pixel_composite":
                matrix = four_scene_features[mode]
            else:
                matrix = features[(mode, protocol)]
            for representation in ("T", "T+M", "T+H", "T+PCA"):
                predictions = np.full(len(static["y"]), -1, dtype=np.int16)
                for fold_id in range(5):
                    test = static["fold"] == fold_id
                    train = ~test
                    safe_name = representation.replace("+", "")
                    destination = prediction_dir / f"{mode}_{protocol}_{safe_name}_fold{fold_id}.npy"
                    if destination.exists():
                        predictions[test] = np.load(destination)
                        continue
                    if representation == "T+M":
                        if fold_id not in simulated:
                            simulated[fold_id] = _simulated(static, train, centres, measured)[0]
                        block = np.concatenate([matrix, simulated[fold_id]], axis=1)
                    elif representation == "T+H":
                        block = np.concatenate([matrix, static["hsi"]], axis=1)
                    elif representation == "T+PCA":
                        if fold_id not in components:
                            model = PCA(n_components=40, random_state=SEED)
                            model.fit(static["hsi"][train])
                            components[fold_id] = model.transform(static["hsi"]).astype(np.float32)
                        block = np.concatenate([matrix, components[fold_id]], axis=1)
                    else:
                        block = matrix
                    predicted = _fit_matrix(block[train], static["y"][train], block[test], "hgb")
                    np.save(destination, predicted)
                    predictions[test] = predicted
                    print(f"fit {mode} {protocol} {representation} fold {fold_id}", flush=True)
                stored_pred[(mode, protocol, representation)] = predictions
                score = score_set(static["y"], predictions, labels)
                score.update({"cutoff": mode, "protocol": protocol, "representation": representation, "model": "histogram_gradient_boosting", "label_set": "published_well_supported"})
                rows.append(score)
                located_score = score_set(static["y"], predictions, located)
                located_score.update({"cutoff": mode, "protocol": protocol, "representation": representation, "model": "histogram_gradient_boosting", "label_set": "located_well_supported"})
                rows.append(located_score)
    pd.DataFrame(rows).to_csv(OUT / "absolute_metrics.csv", index=False)
    _endpoints(static, stored_pred, labels)


def _endpoints(static: dict, predictions: dict, labels: np.ndarray) -> None:
    results = []
    y = static["y"]
    tiles = static["tiles"]
    for mode in ("annual", "enmap"):
        needed = [("T1_one_per_month", "T"), ("T4_all_valid", "T"), ("T1_one_per_month", "T+H"), ("T1_one_per_month", "T+M"), ("T4_all_valid", "T+H"), ("T4_all_valid", "T+M")]
        if any((mode, protocol, representation) not in predictions for protocol, representation in needed):
            continue
        temporal = temporal_gain_interval(
            y, predictions[(mode, "T4_all_valid", "T")], predictions[(mode, "T1_one_per_month", "T")], tiles, labels, n_boot=N_BOOT, seed=SEED,
        )
        temporal.update({"cutoff": mode, "contrast": "temporal_gain_all_valid_minus_one_per_month"})
        interaction = density_interaction(
            y,
            predictions[(mode, "T1_one_per_month", "T+H")],
            predictions[(mode, "T1_one_per_month", "T+M")],
            predictions[(mode, "T4_all_valid", "T+H")],
            predictions[(mode, "T4_all_valid", "T+M")],
            tiles,
            labels,
            n_boot=N_BOOT,
            seed=SEED,
        )
        interaction.update({"cutoff": mode, "contrast": "conditional_gain_low_density_minus_high_density"})
        results.extend([temporal, interaction])
        if (mode, "T0_original_monthly", "T") in predictions and (mode, "T6_monthly_pixel_composite", "T") in predictions:
            archive = temporal_gain_interval(
                y, predictions[(mode, "T0_original_monthly", "T")], predictions[(mode, "T6_monthly_pixel_composite", "T")], tiles, labels, n_boot=N_BOOT, seed=SEED,
            )
            archive.update({"cutoff": mode, "contrast": "archive_monthly_minus_reconstructed_monthly"})
            results.append(archive)
        if (mode, "T6_monthly_pixel_composite", "T") in predictions and (mode, "T4_all_valid", "T") in predictions:
            # T6 is not the same-scene control for T3. It is reported separately.
            composite = temporal_gain_interval(
                y, predictions[(mode, "T4_all_valid", "T")], predictions[(mode, "T6_monthly_pixel_composite", "T")], tiles, labels, n_boot=N_BOOT, seed=SEED,
            )
            composite.update({"cutoff": mode, "contrast": "all_valid_bins_minus_monthly_pixel_composite"})
            results.append(composite)
        if (mode, "T5_four_scene_pixel_composite", "T+H") in predictions and (mode, "T3_shared_scenes", "T+H") in predictions:
            loss = temporal_gain_interval(
                y, predictions[(mode, "T3_shared_scenes", "T")], predictions[(mode, "T5_four_scene_pixel_composite", "T")], tiles, labels, n_boot=N_BOOT, seed=SEED,
            )
            loss.update({"cutoff": mode, "contrast": "shared_scenes_minus_pixel_composite"})
            changed = compositing_interaction(
                y,
                predictions[(mode, "T5_four_scene_pixel_composite", "T+H")],
                predictions[(mode, "T5_four_scene_pixel_composite", "T+M")],
                predictions[(mode, "T3_shared_scenes", "T+H")],
                predictions[(mode, "T3_shared_scenes", "T+M")],
                tiles, labels, n_boot=N_BOOT, seed=SEED,
            )
            changed.update({"cutoff": mode, "contrast": "conditional_gain_composite_minus_shared_scenes"})
            results.extend([loss, changed])
    (OUT / "endpoints.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _crop_gains(static, predictions, labels)
    print(json.dumps(results, indent=2), flush=True)


def _crop_gains(static: dict, predictions: dict, labels: np.ndarray) -> None:
    rows = []
    hierarchy = load_hierarchy(PROJECT / "resources" / "cascade_labels.csv")
    for mode in ("annual", "enmap"):
        for protocol in ("T1_one_per_month", "T4_all_valid"):
            high = predictions.get((mode, protocol, "T+H"))
            multi = predictions.get((mode, protocol, "T+M"))
            if high is None or multi is None:
                continue
            for label in labels:
                rows.append({
                    "cutoff": mode,
                    "protocol": protocol,
                    "level2": int(label),
                    "crop": hierarchy.name(2, int(label)),
                    "f1_hsi": class_f1(static["y"], high, int(label)),
                    "f1_simulated_msi": class_f1(static["y"], multi, int(label)),
                    "conditional_gain": class_f1(static["y"], high, int(label)) - class_f1(static["y"], multi, int(label)),
                    "n": int(np.sum(static["y"] == label)),
                })
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "crop_specific_gains.csv", index=False)


def main() -> None:
    geometries = pd.read_parquet(OUT / "segment_geometries.parquet")
    segments = pd.DataFrame(geometries.drop(columns="geometry")).reset_index(drop=True)
    scenes = _scene_frame()
    monthly = _read_composite("H2CropS2m_full_*.csv")
    four_scene = _read_composite("H2CropS2t5_full_*.csv")
    covered = set(scenes["segment_id"])
    if monthly is not None:
        covered &= set(monthly["segment_id"])
    if four_scene is not None:
        covered &= set(four_scene["segment_id"])
    segments = segments[segments["segment_id"].isin(covered)].reset_index(drop=True)
    if segments.empty or len(segments) != len(geometries):
        raise RuntimeError("not all segments appear in every input product; check the exported batches")
    coverage = {
        "n_segments": int(len(segments)),
        "n_tiles": int(segments["tile_id"].nunique()),
        "n_windows": int(segments["window"].nunique()),
        "n_scene_rows": int(len(scenes)),
        "monthly_available": monthly is not None,
        "four_scene_available": four_scene is not None,
    }
    (OUT / "sample_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    print(f"common segments {coverage['n_segments']} tiles {coverage['n_tiles']}", flush=True)
    static = _load_static(segments)
    feature_path = OUT / "scene_features.npz"
    features = None
    if feature_path.exists():
        stored = np.load(feature_path)
        features = {tuple(key.split("|")): stored[key] for key in stored.files}
        if any(value.shape[0] != len(segments) for value in features.values()):
            features = None
    if features is None:
        features = build_scene_features(segments, scenes)
        np.savez_compressed(feature_path, **{"|".join(key): value for key, value in features.items()})
    monthly_features = None
    four_scene_features = None
    if monthly is not None:
        monthly_features = {"annual": _t6_features(segments, monthly, static, "annual")}
    if four_scene is not None:
        four_scene_features = {"annual": _t6_features(segments, four_scene, static, "annual")}
    manifest_path = OUT / "t5_scene_manifest.parquet"
    if manifest_path.exists():
        features[("annual", "T3_shared_scenes")] = _shared_scene_features(segments, scenes, pd.read_parquet(manifest_path))
    _fit_all(static, features, monthly_features, four_scene_features)


def _clean_image_id(value: str) -> str:
    text = str(value)
    if len(text) % 2 == 1:
        middle = len(text) // 2
        if text[middle] == "_" and text[:middle] == text[middle + 1:]:
            return text[:middle]
    return text


def _shared_scene_features(segments: pd.DataFrame, scenes: pd.DataFrame, manifest: pd.DataFrame) -> np.ndarray:
    """Scene means for the same tile-level dates that enter the four-scene pixel composite."""
    manifest = manifest.copy()
    manifest["image_id"] = manifest["image_id"].map(_clean_image_id)
    chosen = {}
    for record in manifest.itertuples(index=False):
        chosen.setdefault((record.tile_id, int(record.year)), []).append((str(record.s2_date), record.image_id))
    table = scenes.copy()
    table["clean_id"] = table["image_id"].map(_clean_image_id)
    table = table[table["clean_id"].isin(set(manifest["image_id"]))]
    table = table.sort_values("valid_fraction").drop_duplicates(["segment_id", "clean_id"], keep="last")
    lookup = {
        (row.segment_id, row.clean_id): row
        for row in table.itertuples(index=False)
    }
    width = 12 * 4 * len(S2_BANDS)
    values = np.full((len(segments), width + 12 * 4 + 3), np.nan, dtype=np.float32)
    for position, segment in enumerate(segments.itertuples(index=False)):
        dates = []
        spectra = []
        valid = []
        for date, image_id in chosen.get((segment.tile_id, int(segment.year)), []):
            row = lookup.get((segment.segment_id, image_id))
            if row is None:
                continue
            dates.append(date)
            spectra.append([getattr(row, band) for band in S2_BANDS])
            valid.append(float(row.valid_fraction) >= 0.80 and np.isfinite(spectra[-1]).all())
        if not dates:
            continue
        vector = _features_for_segment(dates, np.asarray(spectra, dtype=np.float64), np.asarray(valid), "T3_four_per_month")
        values[position, :vector.size] = vector
    return values


if __name__ == "__main__":
    main()
