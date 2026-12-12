"""Primary EnMAP–Sentinel-2 comparisons.

The sample, folds, wavelength rule, and class tiers are fixed before fitting.
Results are written only from models fit in this run.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression

from agrihsi.labels import load_hierarchy
from agrihsi.metrics import class_f1, paired_delta_bootstrap, tile_wilcoxon
from agrihsi.models import cap_per_class, fit_forest, fit_hgb, prepare_features
from agrihsi.revision_design import (
    SRF_COLUMNS,
    blocked_folds,
    end_of_month,
    frames_available,
    gaussian_response,
    keep_nonoverlapping,
    masked_series,
    mgrs_sort_key,
    neighbor_pairs,
    normalize_response,
    score_set,
    spectral_agreement,
    supported_labels,
    uniform_aggregate,
    water_band_index,
    wavelength_delta,
)
from agrihsi.splits import WINDOW_SIZE, load_split_list, parse_window
from agrihsi.srf import S2A_CHARACTERISATION, S2A_NOMINAL_HANDBOOK, apply_srf, candidate_index_maps, load_enmap_nominal_bands

REVISION = 2
MIN_TRAIN = 50
MAX_PER_CLASS = 2500
N_FOLDS = 5
SEED = 20261210
N_BOOT = 1000
WELL_MIN_SEGMENTS = 100
WELL_MIN_TILES = 3
CLAIM_LABELS = "well_supported"


def _log(path: Path, message: str) -> None:
    line = time.strftime("%H:%M:%S") + " " + message
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _parents(path: Path) -> dict[int, str]:
    import csv

    mapping = {}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            mapping[int(row["level2_id"])] = row["level1_name"].strip()
    return mapping


def scan_window_metadata(h5_root: Path, destination: Path, log: Path) -> dict:
    if destination.exists():
        stored = np.load(destination, allow_pickle=False)
        if int(stored["revision"]) == REVISION:
            _log(log, f"reusing metadata scan ({len(stored['window'])} windows)")
            return stored
    import h5py

    files = sorted(h5_root.rglob("*.h5"))
    if not files:
        raise FileNotFoundError(f"no HDF5 files under {h5_root}")
    windows = []
    dates = []
    cloud_mean = []
    cloud_max = []
    mismatches = 0
    for index, path in enumerate(files):
        if index % 2000 == 0:
            _log(log, f"metadata {index}/{len(files)}")
        with h5py.File(path, "r") as handle:
            raw_dates = handle["S2_date"][:]
            cloud = np.asarray(handle["EnMAP_cloud"])
        parsed = []
        for frame, value in enumerate(raw_dates):
            text = value.decode() if isinstance(value, bytes) else str(value)
            parsed.append(int(text[:8]))
            if int(text[4:6]) != frame + 1:
                mismatches += 1
        windows.append(path.stem)
        dates.append(parsed)
        cloud_mean.append(float(cloud.mean()))
        cloud_max.append(int(cloud.max()))
    payload = {
        "revision": np.int32(REVISION),
        "window": np.asarray(windows, dtype="U80"),
        "s2_date": np.asarray(dates, dtype=np.int32),
        "cloud_mean": np.asarray(cloud_mean, dtype=np.float32),
        "cloud_max": np.asarray(cloud_max, dtype=np.int16),
        "n_month_mismatches": np.int32(mismatches),
    }
    np.savez(destination, **payload)
    _log(log, f"metadata scan stored {len(windows)} windows, month mismatches {mismatches}")
    return np.load(destination, allow_pickle=False)


def load_measured_srf(path: Path) -> dict[str, dict]:
    import openpyxl

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = {
        "s2a": "Spectral Responses (S2A)",
        "s2b": "Spectral Responses (S2B)",
        "s2c": "Spectral Responses (S2C)",
    }
    loaded = {}
    for sensor, sheet in sheets.items():
        rows = workbook[sheet].iter_rows(values_only=True)
        header = [str(value) if value is not None else "" for value in next(rows)]
        columns = []
        for _band, suffix in SRF_COLUMNS:
            name = f"{sensor.upper()}_SR_AV_{suffix}"
            if name not in header:
                raise RuntimeError(f"{name} is not in {sheet}")
            columns.append(header.index(name))
        wavelengths = []
        response = []
        for row in rows:
            if row[0] is None:
                continue
            wavelengths.append(float(row[0]))
            response.append([float(row[column] or 0.0) for column in columns])
        grid = np.asarray(wavelengths, dtype=np.float64)
        table = np.asarray(response, dtype=np.float64).T
        peak = grid[int(np.argmax(table[2]))]
        if not 640.0 <= peak <= 690.0:
            raise RuntimeError(f"{sensor} red-band peak at {peak:.1f} nm is outside 640–690 nm")
        loaded[sensor] = {"wavelength": grid, "response": table}
    workbook.close()
    return loaded


def _interpolate(table: dict, wavelengths: np.ndarray) -> np.ndarray:
    grid = table["wavelength"]
    return np.vstack([np.interp(wavelengths, grid, row, left=0.0, right=0.0) for row in table["response"]])


def _weights_for(wavelengths: np.ndarray, kind: str, measured: dict) -> np.ndarray:
    delta = wavelength_delta(wavelengths)
    if kind == "gaussian":
        response = gaussian_response(wavelengths, S2A_CHARACTERISATION)
    elif kind == "handbook":
        response = gaussian_response(wavelengths, S2A_NOMINAL_HANDBOOK)
    else:
        response = _interpolate(measured[kind], wavelengths)
    return normalize_response(response, delta)


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    scores = []
    for band in range(left.shape[1]):
        if np.std(left[:, band]) < 1e-8 or np.std(right[:, band]) < 1e-8:
            continue
        scores.append(float(np.corrcoef(left[:, band], right[:, band])[0, 1]))
    return float(np.mean(scores)) if scores else float("nan")


def _select_map(hsi: np.ndarray, observed: np.ndarray, centres: np.ndarray, measured: dict) -> dict:
    maps = candidate_index_maps(centres, hsi.shape[1])
    scores = {}
    for name, index in maps.items():
        weights = _weights_for(centres[index], "s2a", measured)
        scores[name] = _pearson(apply_srf(hsi, weights), observed)
    finite = {name: score for name, score in scores.items() if np.isfinite(score)}
    best = max(finite.values())
    priority = (
        "drop_water_both",
        "drop_water_1400",
        "drop_water_1900",
        "drop_overlap_alternate",
        "drop_ends",
        "drop_last",
        "drop_first",
    )
    contenders = sorted(
        [name for name, score in finite.items() if score >= best - 0.005],
        key=lambda name: priority.index(name) if name in priority else len(priority),
    )
    chosen = contenders[0]
    return {
        "chosen_map": chosen,
        "tied_maps": contenders,
        "train_pearson_s2a": scores,
        "wavelengths": centres[maps[chosen]],
    }


def _fit_matrix(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, kind: str) -> np.ndarray:
    classes, counts = np.unique(y_train, return_counts=True)
    eligible = classes[counts >= MIN_TRAIN]
    keep = np.isin(y_train, eligible)
    if eligible.size < 2 or int(keep.sum()) < 20:
        return np.full(len(x_test), -1, dtype=np.int16)
    x_keep = x_train[keep]
    y_keep = y_train[keep]
    chosen = cap_per_class(y_keep, MAX_PER_CLASS, SEED)
    x_fit, (x_out,), _scaler = prepare_features(x_keep[chosen], [x_test])
    y_fit = y_keep[chosen]
    if kind == "hgb":
        model = fit_hgb(x_fit, y_fit, SEED)
    elif kind == "rf":
        model = fit_forest(x_fit, y_fit, SEED)
    elif kind == "logistic":
        model = LogisticRegression(max_iter=120, class_weight="balanced", solver="lbfgs", random_state=SEED)
        model.fit(x_fit, y_fit)
    else:
        raise ValueError(kind)
    return model.predict(x_out).astype(np.int16)


def _fit_projected(x_train, y_train, x_test, projector: str, width: int) -> np.ndarray:
    classes, counts = np.unique(y_train, return_counts=True)
    eligible = classes[counts >= MIN_TRAIN]
    keep = np.isin(y_train, eligible)
    if eligible.size < 2:
        return np.full(len(x_test), -1, dtype=np.int16)
    x_keep = np.asarray(x_train[keep], dtype=np.float64)
    y_keep = y_train[keep]
    if projector == "select":
        scores, _ignored = f_classif(np.nan_to_num(x_keep, nan=0.0), y_keep)
        order = np.argsort(np.nan_to_num(scores, nan=-np.inf))[::-1][:width]
        x_keep = x_keep[:, order]
        x_test = np.asarray(x_test, dtype=np.float64)[:, order]
    chosen = cap_per_class(y_keep, MAX_PER_CLASS, SEED)
    x_fit, (x_out,), _scaler = prepare_features(x_keep[chosen], [x_test])
    y_fit = y_keep[chosen]
    if projector == "pca":
        components = min(width, x_fit.shape[1], x_fit.shape[0] - 1)
        pca = PCA(n_components=components, random_state=SEED)
        x_fit = pca.fit_transform(x_fit)
        x_out = pca.transform(x_out)
    return fit_hgb(x_fit, y_fit, SEED).predict(x_out).astype(np.int16)


def _box_overlap(rows: list[dict], split_a: str, split_b: str, same_acquisition: bool) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        key = (row["tile"], row["date"], row["scene"], row.get("clock")) if same_acquisition else (row["tile"],)
        grouped[key].append(row)
    flagged = 0
    considered = 0
    for group in grouped.values():
        left = [row for row in group if row["official_split"] == split_a]
        right = [row for row in group if row["official_split"] == split_b]
        considered += len(right)
        for candidate in right:
            for other in left:
                if candidate["window"] == other["window"]:
                    continue
                if abs(candidate["x"] - other["x"]) < WINDOW_SIZE and abs(candidate["y"] - other["y"]) < WINDOW_SIZE:
                    flagged += 1
                    break
    return {"n": considered, "n_overlap": flagged, "fraction": float(flagged / considered) if considered else None}


def _nearest_gap(rows: list[dict]) -> dict:
    train_by = defaultdict(list)
    for row in rows:
        if row["official_split"] == "train":
            train_by[row["tile"]].append((row["x"], row["y"]))
    gaps = []
    no_train_tile = 0
    for row in rows:
        if row["official_split"] != "test":
            continue
        pool = train_by.get(row["tile"], [])
        if not pool:
            no_train_tile += 1
            continue
        gaps.append(min(max(abs(row["x"] - xx), abs(row["y"] - yy)) for xx, yy in pool))
    gaps_arr = np.asarray(gaps, dtype=np.float64)
    intersecting = int(np.sum(gaps_arr < WINDOW_SIZE)) if gaps_arr.size else 0
    return {
        "n_test_with_a_train_window_in_tile": int(gaps_arr.size),
        "n_test_in_tiles_without_train": no_train_tile,
        "n_box_intersection": intersecting,
        "min_chebyshev_p50": float(np.percentile(gaps_arr, 50)) if gaps_arr.size else None,
        "min_chebyshev_p10": float(np.percentile(gaps_arr, 10)) if gaps_arr.size else None,
        "note": "Distances compare window boxes inside one MGRS tile. They are not counts of identical labeled pixels.",
    }


def _acquisition_links(window_names: np.ndarray) -> list[tuple[str, str]]:
    tiles_of = defaultdict(set)
    for name in window_names:
        parsed = parse_window(str(name))
        if parsed is None:
            continue
        tiles_of[(parsed["date"], parsed.get("clock"), parsed["scene"])].add(parsed["tile"])
    pairs = []
    for tiles in tiles_of.values():
        ordered = sorted(tiles)
        for other in ordered[1:]:
            pairs.append((ordered[0], other))
    return pairs


def _valid(left: np.ndarray, right: np.ndarray | None = None) -> np.ndarray:
    mask = left >= 0
    if right is not None:
        mask &= right >= 0
    return mask


def _contrast(y, pred_a, pred_b, tiles, labels) -> dict:
    mask = _valid(pred_a, pred_b)
    if int(mask.sum()) < 50 or len(np.unique(tiles[mask])) < 2:
        return {"estimate": None, "ci95": None, "excludes_zero": None, "n": int(mask.sum())}
    result = paired_delta_bootstrap(y[mask], pred_a[mask], pred_b[mask], tiles[mask], labels, N_BOOT, SEED)
    result["wilcoxon"] = tile_wilcoxon(y[mask], pred_a[mask], pred_b[mask], tiles[mask], labels)
    result["n"] = int(mask.sum())
    result["label_set"] = CLAIM_LABELS
    return result


def run_revision(project: Path, data_root: Path) -> dict:
    output = project / "outputs" / "revision"
    output.mkdir(parents=True, exist_ok=True)
    log = output / "STATUS.txt"
    _log(log, "revision started")
    cache = np.load(data_root / "cache" / "parcels.npz", mmap_mode="r")
    meta = scan_window_metadata(data_root / "h5", output / "window_metadata.npz", log)
    date_of = {str(window): index for index, window in enumerate(meta["window"])}
    centres, _fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(project / "resources" / "S2_SRF_v4.xlsx")
    hierarchy = load_hierarchy(project / "resources" / "cascade_labels.csv")
    parent = _parents(project / "resources" / "cascade_labels.csv")
    names = {class_id: hierarchy.name(2, class_id) for class_id in hierarchy.ids(2)}
    arable_ids = {
        class_id
        for class_id, level1_name in parent.items()
        if level1_name in {"arable_crops", "permanent_crops_perennial"}
    }

    window = np.asarray(cache["window"]).astype(str)
    tile = np.asarray(cache["tile"]).astype(str)
    _unique, first = np.unique(window, return_index=True)
    first = np.sort(first)
    unique_window = window[first]
    parsed = [parse_window(name) for name in unique_window]
    if any(row is None for row in parsed):
        raise RuntimeError("a cached window id could not be parsed")
    group = np.asarray(
        [f"{row['tile']}|{row['date']}|{row['clock']}|{row['scene']}" for row in parsed]
    )
    _groups, group_codes = np.unique(group, return_inverse=True)
    keep_window = keep_nonoverlapping(
        group_codes,
        np.asarray([row["x"] for row in parsed], dtype=np.int32),
        np.asarray([row["y"] for row in parsed], dtype=np.int32),
    )
    kept_names = unique_window[keep_window]
    primary = np.isin(window, kept_names)

    rows = []
    for split in ("train", "val", "test"):
        rows.extend(load_split_list(data_root / "data_list" / f"{split}.txt", split))
    overlap = {
        "train_test_any_date": _box_overlap(rows, "train", "test", False),
        "train_test_same_acquisition": _box_overlap(rows, "train", "test", True),
        "test_test_any_date": _box_overlap(rows, "test", "test", False),
        "nearest_train_gap": _nearest_gap(rows),
        "wording": (
            "These figures count intersecting 192-pixel window boxes. "
            "They do not establish that the same labeled pixels were used for training and testing, "
            "and they are not a finding about the published H2Crop split."
        ),
    }

    y = np.asarray(cache["level2"][primary], dtype=np.int32)
    level1 = np.asarray(cache["level1"][primary], dtype=np.int32)
    level3 = np.asarray(cache["level3"][primary], dtype=np.int32)
    prior = np.asarray(cache["prior2"][primary], dtype=np.int32)
    tiles = np.asarray(tile[primary])
    years = np.asarray(cache["year"][primary], dtype=np.int32)
    months = np.asarray(cache["month"][primary], dtype=np.int32)
    enmap_date = np.asarray(cache["date"][primary], dtype=np.int32)
    area = np.asarray(cache["area"][primary], dtype=np.int32)
    purity30 = np.asarray(cache["purity_30"][primary], dtype=np.float32)
    windows_primary = window[primary]
    hsi = np.asarray(cache["hsi_30"][primary], dtype=np.float32)
    s2 = np.asarray(cache["s2_30"][primary], dtype=np.float32)
    coarse = {
        metres: np.asarray(cache[f"hsi_{metres}"][primary], dtype=np.float32) for metres in (60, 120, 240)
    }
    purity = {metres: np.asarray(cache[f"purity_{metres}"][primary], dtype=np.float32) for metres in (30, 60, 120, 240)}

    date_index = np.asarray([date_of[name] for name in windows_primary], dtype=np.int32)
    s2_dates = np.asarray(meta["s2_date"][date_index], dtype=np.int32)
    cloud = np.asarray(meta["cloud_mean"][date_index], dtype=np.float32)
    frame = np.clip(months - 1, 0, 11)
    late_same_month = s2_dates[np.arange(len(s2_dates)), frame] > enmap_date

    counts = {name: int(np.sum(tiles == name)) for name in sorted(set(tiles.tolist()))}
    links = _acquisition_links(unique_window)
    assignment = blocked_folds(list(counts), counts, links, N_FOLDS)
    fold_of = assignment["fold_of"]
    fold = np.asarray([fold_of[name] for name in tiles], dtype=np.int16)
    neighbors = neighbor_pairs(list(counts))
    cross_boundary = [(left, right) for left, right in neighbors if fold_of[left] != fold_of[right]]
    manifest = []
    for name in sorted(counts, key=mgrs_sort_key):
        chosen = tiles == name
        manifest.append(
            {
                "tile": name,
                "fold": int(fold_of[name]),
                "n_segments": int(chosen.sum()),
                "n_2022": int(np.sum(chosen & (years == 2022))),
                "n_2023": int(np.sum(chosen & (years == 2023))),
                "n_may": int(np.sum(chosen & (months == 5))),
                "n_june": int(np.sum(chosen & (months == 6))),
            }
        )
    supported = supported_labels(y, tiles, WELL_MIN_SEGMENTS, WELL_MIN_TILES)
    observed = supported_labels(y, tiles, 1, 1)
    arable = np.asarray(sorted(set(int(label) for label in supported) & arable_ids), dtype=np.int32)
    area_edges = np.quantile(area, [1 / 3, 2 / 3]).tolist()

    _log(log, f"primary segments {len(y)} from {len(kept_names)} non-overlapping windows; folds {assignment['merged_acquisitions']}")
    if os.environ.get("REVISION_DRY") == "1":
        dry = {
            "n_segments": int(len(y)),
            "n_windows": int(len(kept_names)),
            "merged_acquisitions": assignment["merged_acquisitions"],
            "reason": assignment["reason"],
            "n_cross_fold_neighbor_pairs": len(cross_boundary),
            "n_neighbor_pairs": len(neighbors),
            "n_well_supported": int(len(supported)),
            "n_observed": int(len(observed)),
            "fraction_same_month_s2_after_enmap": float(np.mean(late_same_month)),
            "month_mismatches": int(meta["n_month_mismatches"]),
            "manifest": manifest,
        }
        (output / "dry_run.json").write_text(json.dumps(_jsonable(dry), indent=2), encoding="utf-8")
        _log(log, "dry run stored")
        return dry
    model_names = _model_names()
    predictions = {name: np.full(len(y), -1, dtype=np.int16) for name in model_names}
    fold_dir = output / "folds"
    fold_dir.mkdir(exist_ok=True)
    srf_reports = []
    for fold_id in range(N_FOLDS):
        destination = fold_dir / f"fold_{fold_id}.npz"
        test = fold == fold_id
        train = ~test
        if destination.exists():
            stored = np.load(destination, allow_pickle=False)
            if int(stored["revision"]) == REVISION and stored["index"].shape[0] == int(test.sum()):
                for name in model_names:
                    predictions[name][test] = stored[name]
                raw_report = stored["srf_json"].item() if isinstance(stored["srf_json"], np.ndarray) else stored["srf_json"]
                if isinstance(raw_report, bytes):
                    raw_report = raw_report.decode("utf-8")
                srf_reports.append(json.loads(str(raw_report)))
                _log(log, f"fold {fold_id} resumed")
                continue
        _log(log, f"fold {fold_id} fitting {int(train.sum())} train / {int(test.sum())} test")
        fold_pred, report = _fit_fold(
            hsi, s2, coarse, y, level3, prior, years, months, enmap_date, s2_dates, tiles,
            train, test, centres, measured, log, fold_id,
        )
        payload = {"revision": np.int32(REVISION), "index": np.flatnonzero(test).astype(np.int32), "srf_json": np.str_(json.dumps(_jsonable(report)))}
        payload.update({name: fold_pred[name] for name in model_names})
        np.savez_compressed(destination, **payload)
        for name in model_names:
            predictions[name][test] = fold_pred[name]
        srf_reports.append(report)

    summary = _summarize(
        y, level3, prior, tiles, years, months, area, purity30, purity, cloud, late_same_month, fold,
        predictions, supported, observed, arable, names, hierarchy, area_edges, parent,
    )
    reflect = _reflectance_qc(hsi, srf_reports[0]["wavelengths"])
    result = {
        "revision": REVISION,
        "protocol": {
            "sample": "non-overlapping map segments",
            "window_packing": "greedy, same tile and acquisition, 192-pixel separation",
            "n_windows_before": int(len(unique_window)),
            "n_windows_after": int(len(kept_names)),
            "n_segments": int(len(y)),
            "folds": assignment,
            "n_cross_fold_neighbor_pairs": len(cross_boundary),
            "n_neighbor_pairs": len(neighbors),
            "class_rule_train": MIN_TRAIN,
            "cap_per_class": MAX_PER_CLASS,
            "well_supported": {"min_segments": WELL_MIN_SEGMENTS, "min_tiles": WELL_MIN_TILES, "ids": supported.tolist()},
            "claim_label_set": CLAIM_LABELS,
            "srf": "measured Sentinel-2A response, interval weighted; version 4.0 of COPE-GSEG-EOPG-TN-15-0007",
            "wavelength_map": "chosen inside each training fold by train-only correlation; ties within 0.005 use a fixed priority",
            "time": "Sentinel-2 frames are eligible only when the stored composite date is on or before the cutoff",
            "seed": SEED,
            "n_boot": N_BOOT,
            "not_done": [
                "Cadastral parcel identifiers were not joined because the HDF5 files have no affine transform.",
                "The origin of the window offsets inside each MGRS tile is not documented, so offsets were not converted to map coordinates.",
            ],
        },
        "audit": {
            "official_window_boxes": overlap,
            "month_mismatches": int(meta["n_month_mismatches"]),
            "enmap_month_counts": {str(int(month)): int(np.sum(months == month)) for month in np.unique(months)},
            "fraction_same_month_s2_after_enmap": float(np.mean(late_same_month)),
            "cloud_mean_p50": float(np.median(cloud)),
            "cloud_value_max_in_archive": int(np.max(meta["cloud_max"])),
            "reflectance": reflect,
            "srf_by_fold": srf_reports,
            "manifest": manifest,
        },
        "summary": summary,
    }
    (output / "revision_results.json").write_text(json.dumps(_jsonable(result), indent=2), encoding="utf-8")
    _write_tables(output, manifest, summary, y, tiles, predictions, supported)
    np.savez_compressed(
        output / "oof_predictions.npz",
        y=y,
        tile=tiles.astype("U8"),
        fold=fold,
        year=years,
        month=months,
        prior_label=prior,
        area=area,
        purity30=purity30,
        **predictions,
    )
    _log(log, "revision results stored")
    return result


def _model_names() -> list[str]:
    names = [
        "hsi",
        "sim_s2a",
        "sim_s2b",
        "sim_gaussian",
        "hsi_no_water",
        "s2_year",
        "hsi_s2",
        "s2_sim",
        "s2_known",
        "hsi_known",
        "sim_known",
        "prior",
        "prior_s2",
        "prior_hsi",
        "prior_all",
        "rf_hsi",
        "rf_sim",
        "logistic_hsi",
        "logistic_sim",
        "level3_hsi",
        "level3_sim",
    ]
    names += [f"bins_{width}" for width in (10, 20, 40, 80, 120)]
    names += [f"pca_{width}" for width in (10, 20, 40)]
    names += [f"select_{width}" for width in (10, 20, 40)]
    for month in (3, 6, 8, 10, 12):
        names.append(f"s2_m{month}")
        names.append(f"hsi_m{month}")
    for metres in (60, 120, 240):
        names.append(f"hsi_{metres}")
        names.append(f"sim_{metres}")
    return names


def _fit_fold(hsi, s2, coarse, y, level3, prior, years, months, enmap_date, s2_dates, tiles, train, test, centres, measured, log, fold_id):
    month_frame = np.clip(months - 1, 0, s2.shape[1] - 1)
    observed = s2[train, month_frame[train], :]
    selection = _select_map(hsi[train], observed, centres, measured)
    wavelengths = selection["wavelengths"]
    weights = {kind: _weights_for(wavelengths, kind, measured) for kind in ("s2a", "s2b", "gaussian", "handbook")}
    sim = {kind: apply_srf(hsi, weights[kind]).astype(np.float32) for kind in ("s2a", "s2b", "gaussian")}
    agreement = {
        kind: spectral_agreement(sim[kind][test], s2[test, month_frame[test], :]) for kind in sim
    }
    full = masked_series(s2, np.ones((len(y), s2.shape[1]), dtype=bool))
    known = masked_series(s2, frames_available(s2_dates, enmap_date))
    out = {}

    def put(name: str, pred: np.ndarray) -> None:
        out[name] = pred
        _log(log, f"fold {fold_id} {name}")

    def fit(name, matrix, kind="hgb", labels=None, row_train=None, row_test=None):
        labels = y if labels is None else labels
        row_train = train if row_train is None else row_train
        row_test = test if row_test is None else row_test
        put(name, _fit_matrix(matrix[row_train], labels[row_train], matrix[row_test], kind))

    fit("hsi", hsi)
    fit("sim_s2a", sim["s2a"])
    fit("sim_s2b", sim["s2b"])
    fit("sim_gaussian", sim["gaussian"])
    keep_band = ~water_band_index(wavelengths)
    fit("hsi_no_water", hsi[:, keep_band])
    fit("s2_year", full)
    fit("hsi_s2", np.concatenate([full, hsi], axis=1))
    fit("s2_sim", np.concatenate([full, sim["s2a"]], axis=1))
    fit("s2_known", known)
    fit("hsi_known", np.concatenate([known, hsi], axis=1))
    fit("sim_known", np.concatenate([known, sim["s2a"]], axis=1))

    prior_columns, prior_ids = _prior_columns(prior, prior[train])
    fit("prior", prior_columns)
    fit("prior_s2", np.concatenate([prior_columns, full], axis=1))
    fit("prior_hsi", np.concatenate([prior_columns, hsi], axis=1))
    fit("prior_all", np.concatenate([prior_columns, full, hsi], axis=1))

    for width in (10, 20, 40, 80, 120):
        put(f"bins_{width}", _fit_matrix(uniform_aggregate(hsi, width)[train], y[train], uniform_aggregate(hsi, width)[test], "hgb"))
    for width in (10, 20, 40):
        put(f"pca_{width}", _fit_projected(hsi[train], y[train], hsi[test], "pca", width))
        put(f"select_{width}", _fit_projected(hsi[train], y[train], hsi[test], "select", width))
    for month in (3, 6, 8, 10, 12):
        series = masked_series(s2, frames_available(s2_dates, end_of_month(years, month)))
        fit(f"s2_m{month}", series)
        fit(f"hsi_m{month}", np.concatenate([series, hsi], axis=1))
    for metres, cube in coarse.items():
        fit(f"hsi_{metres}", cube)
        fit(f"sim_{metres}", apply_srf(cube, weights["s2a"]).astype(np.float32))
    fit("rf_hsi", hsi, "rf")
    fit("rf_sim", sim["s2a"], "rf")
    fit("logistic_hsi", hsi, "logistic")
    fit("logistic_sim", sim["s2a"], "logistic")
    fit("level3_hsi", hsi, labels=level3)
    fit("level3_sim", sim["s2a"], labels=level3)

    # Year transfer is scored inside the fold and returned in the report, not as an OOF column.
    year_report = {}
    for source, target in ((2022, 2023), (2023, 2022)):
        row_train = train & (years == source)
        row_test = test & (years == target)
        entry = {"n_train": int(row_train.sum()), "n_test": int(row_test.sum())}
        if entry["n_train"] < 500 or entry["n_test"] < 100 or len(np.unique(y[row_train])) < 5:
            entry["status"] = "insufficient"
        else:
            entry["status"] = "fit"
            entry["hsi"] = score_set(
                y[row_test],
                _fit_matrix(hsi[row_train], y[row_train], hsi[row_test], "hgb"),
                supported_labels(y[row_train], tiles[row_train], MIN_TRAIN, 1),
            )
            entry["sim_s2a"] = score_set(
                y[row_test],
                _fit_matrix(sim["s2a"][row_train], y[row_train], sim["s2a"][row_test], "hgb"),
                supported_labels(y[row_train], tiles[row_train], MIN_TRAIN, 1),
            )
        year_report[f"{source}_to_{target}"] = entry

    report = {
        "fold": fold_id,
        "chosen_map": selection["chosen_map"],
        "tied_maps": selection["tied_maps"],
        "train_pearson_s2a": selection["train_pearson_s2a"],
        "wavelengths": wavelengths.tolist(),
        "test_agreement": agreement,
        "prior_ids": prior_ids,
        "year_transfer": year_report,
        "n_train": int(train.sum()),
        "n_test": int(test.sum()),
    }
    missing = [name for name in _model_names() if name not in out]
    if missing:
        raise RuntimeError(f"fold {fold_id} did not fit {missing}")
    return out, report


def _prior_columns(prior: np.ndarray, train_prior: np.ndarray) -> tuple[np.ndarray, list[int]]:
    values, counts = np.unique(train_prior, return_counts=True)
    keep = [int(value) for value, count in zip(values, counts) if int(value) > 0 and int(count) >= MIN_TRAIN]
    columns = [(prior == value).astype(np.float32) for value in keep]
    columns.append((~np.isin(prior, keep)).astype(np.float32))
    return np.column_stack(columns), keep


def _reflectance_qc(hsi: np.ndarray, wavelengths: list[float]) -> dict:
    rng = np.random.default_rng(SEED)
    take = rng.choice(len(hsi), size=min(20000, len(hsi)), replace=False)
    sample = hsi[take]
    median = np.median(sample, axis=0)
    wavelengths = np.asarray(wavelengths, dtype=np.float64)
    water = water_band_index(wavelengths)

    def roughness(mask: np.ndarray) -> float | None:
        if int(mask.sum()) < 3:
            return None
        return float(np.median(np.abs(np.diff(median[mask]))))

    return {
        "fraction_outside_0_1": float(np.mean((sample < 0) | (sample > 1))),
        "median_min": float(median.min()),
        "median_max": float(median.max()),
        "water_window_median": float(np.median(median[water])) if np.any(water) else None,
        "roughness_1800_2000": roughness((wavelengths >= 1800) & (wavelengths <= 2000)),
        "roughness_800_900": roughness((wavelengths >= 800) & (wavelengths <= 900)),
        "wavelengths": wavelengths.tolist(),
        "median_spectrum": median.tolist(),
    }


def _summarize(y, level3, prior, tiles, years, months, area, purity30, purity, cloud, late, fold, predictions, supported, observed, arable, names, hierarchy, area_edges, parent) -> dict:
    def scores(name: str, labels: np.ndarray, mask: np.ndarray | None = None) -> dict:
        pred = predictions[name]
        chosen = _valid(pred) if mask is None else (_valid(pred) & mask)
        return score_set(y[chosen], pred[chosen], labels)

    claim = supported
    contrasts = {
        "controlled_s2a": _contrast(y, predictions["hsi"], predictions["sim_s2a"], tiles, claim),
        "controlled_s2b": _contrast(y, predictions["hsi"], predictions["sim_s2b"], tiles, claim),
        "controlled_gaussian": _contrast(y, predictions["hsi"], predictions["sim_gaussian"], tiles, claim),
        "operational": _contrast(y, predictions["hsi_s2"], predictions["s2_year"], tiles, claim),
        "additional_view": _contrast(y, predictions["s2_sim"], predictions["s2_year"], tiles, claim),
        "conditional": _contrast(y, predictions["hsi_s2"], predictions["s2_sim"], tiles, claim),
        "strict_operational": _contrast(y, predictions["hsi_known"], predictions["s2_known"], tiles, claim),
        "strict_additional_view": _contrast(y, predictions["sim_known"], predictions["s2_known"], tiles, claim),
        "strict_conditional": _contrast(y, predictions["hsi_known"], predictions["sim_known"], tiles, claim),
        "history_conditional": _contrast(y, predictions["prior_all"], predictions["prior_s2"], tiles, claim),
        "no_water_vs_s2a": _contrast(y, predictions["hsi_no_water"], predictions["sim_s2a"], tiles, claim),
        "controlled_on_observed_labels": _contrast(y, predictions["hsi"], predictions["sim_s2a"], tiles, observed),
        "controlled_on_arable_labels": _contrast(y, predictions["hsi"], predictions["sim_s2a"], tiles, arable),
    }
    for month in (3, 6, 8, 10, 12):
        contrasts[f"retrospective_m{month}"] = _contrast(
            y, predictions[f"hsi_m{month}"], predictions[f"s2_m{month}"], tiles, claim
        )
    absolute = {
        name: {
            "well_supported": scores(name, claim),
            "observed": scores(name, observed),
            "arable": scores(name, arable),
        }
        for name in (
            "hsi",
            "sim_s2a",
            "sim_s2b",
            "sim_gaussian",
            "hsi_no_water",
            "s2_year",
            "hsi_s2",
            "s2_sim",
            "s2_known",
            "hsi_known",
            "sim_known",
            "prior",
            "prior_s2",
            "prior_hsi",
            "prior_all",
            "rf_hsi",
            "rf_sim",
            "logistic_hsi",
            "logistic_sim",
        )
    }
    dimension = []
    for name in [f"bins_{width}" for width in (10, 20, 40, 80, 120)] + [f"pca_{width}" for width in (10, 20, 40)] + [f"select_{width}" for width in (10, 20, 40)] + ["sim_s2a", "hsi"]:
        dimension.append({"model": name, **scores(name, claim)})
    scale = []
    for metres, name_h, name_s in ((30, "hsi", "sim_s2a"), (60, "hsi_60", "sim_60"), (120, "hsi_120", "sim_120"), (240, "hsi_240", "sim_240")):
        scale.append(
            {
                "metres": metres,
                "mean_purity": float(np.mean(purity[metres])),
                "hsi": scores(name_h, claim),
                "sim": scores(name_s, claim),
                "controlled": _contrast(y, predictions[name_h], predictions[name_s], tiles, claim),
            }
        )
    stable = (prior > 0) & (prior == y)
    rotated = (prior > 0) & (prior != y)
    rotation = {
        "n_stable": int(stable.sum()),
        "n_rotated": int(rotated.sum()),
        "n_prior_missing": int(np.sum(prior <= 0)),
        "stable": _contrast(y, predictions["hsi"], predictions["sim_s2a"], tiles, claim),
        "rotated_controlled": None,
    }
    rotation["stable"] = _contrast_masked(y, predictions["hsi"], predictions["sim_s2a"], tiles, claim, stable)
    rotation["rotated_controlled"] = _contrast_masked(y, predictions["hsi"], predictions["sim_s2a"], tiles, claim, rotated)
    per_class = []
    for label in claim:
        per_class.append(
            {
                "id": int(label),
                "name": names.get(int(label), str(int(label))),
                "level1": parent.get(int(label), ""),
                "support": int(np.sum(y == label)),
                "n_tiles": int(len(np.unique(tiles[y == label]))),
                "f1_hsi": class_f1(y, predictions["hsi"], int(label)),
                "f1_sim": class_f1(y, predictions["sim_s2a"], int(label)),
                "f1_s2_year": class_f1(y, predictions["s2_year"], int(label)),
                "f1_hsi_s2": class_f1(y, predictions["hsi_s2"], int(label)),
            }
        )
    level3_labels = supported_labels(level3, tiles, WELL_MIN_SEGMENTS, WELL_MIN_TILES)
    level3_rows = []
    for label in level3_labels:
        level3_rows.append(
            {
                "id": int(label),
                "name": hierarchy.name(3, int(label)),
                "support": int(np.sum(level3 == label)),
                "f1_hsi": class_f1(level3, predictions["level3_hsi"], int(label)),
                "f1_sim": class_f1(level3, predictions["level3_sim"], int(label)),
            }
        )
    influence = _influence(y, predictions["hsi"], predictions["sim_s2a"], tiles, claim)
    time = {
        "interpretation": (
            "Prefix models that add the EnMAP spectrum to a Sentinel-2 series ending before the EnMAP date "
            "are retrospective complementarity tests. No March model is an early-season hyperspectral gain: "
            "the archive has no EnMAP acquisition in March. The strict models use only Sentinel-2 composites "
            "dated on or before the EnMAP acquisition."
        ),
        "fraction_same_month_composite_after_enmap": float(np.mean(late)),
        "prefixes": {
            f"m{month}": {
                "s2": scores(f"s2_m{month}", claim),
                "with_hsi": scores(f"hsi_m{month}", claim),
                "gain": contrasts[f"retrospective_m{month}"],
                "enmap_acquired_by_cutoff": bool(np.all(months <= month)),
            }
            for month in (3, 6, 8, 10, 12)
        },
    }
    bins = {
        "area_edges": area_edges,
        "area": _slices(y, predictions, tiles, claim, _tertile_masks(area, area_edges)),
        "purity": _slices(
            y,
            predictions,
            tiles,
            claim,
            {
                "below_0.5": purity30 < 0.5,
                "0.5_to_0.7": (purity30 >= 0.5) & (purity30 < 0.7),
                "0.7_to_0.9": (purity30 >= 0.7) & (purity30 < 0.9),
                "at_least_0.9": purity30 >= 0.9,
            },
        ),
    }
    return {
        "absolute": absolute,
        "contrasts": contrasts,
        "dimension": dimension,
        "scale": scale,
        "rotation": rotation,
        "per_class": per_class,
        "level3": level3_rows,
        "influence": influence,
        "time": time,
        "slices": bins,
        "n_may": int(np.sum(months == 5)),
        "n_june": int(np.sum(months == 6)),
        "n_2022": int(np.sum(years == 2022)),
        "n_2023": int(np.sum(years == 2023)),
        "cloud_p50": float(np.median(cloud)),
        "folds": _fold_points(y, predictions, tiles, fold, claim),
        "identity_residual_operational": _identity(contrasts["operational"], contrasts["conditional"], contrasts["additional_view"]),
        "identity_residual_strict": _identity(
            contrasts["strict_operational"], contrasts["strict_conditional"], contrasts["strict_additional_view"]
        ),
    }


def _fold_points(y, predictions, tiles, fold, labels) -> list[dict]:
    from agrihsi.metrics import macro_f1

    rows = []
    pairs = (
        ("controlled_s2a", "hsi", "sim_s2a"),
        ("operational", "hsi_s2", "s2_year"),
        ("conditional", "hsi_s2", "s2_sim"),
        ("strict_conditional", "hsi_known", "sim_known"),
    )
    for fold_id in range(N_FOLDS):
        chosen = fold == fold_id
        entry = {"fold": fold_id, "n": int(chosen.sum()), "n_tiles": int(len(np.unique(tiles[chosen])))}
        for name, left, right in pairs:
            mask = chosen & _valid(predictions[left], predictions[right])
            if int(mask.sum()) < 30:
                entry[name] = None
                continue
            entry[name] = float(
                macro_f1(y[mask], predictions[left][mask], labels) - macro_f1(y[mask], predictions[right][mask], labels)
            )
        rows.append(entry)
    return rows


def _identity(total, first, second) -> float | None:
    if total.get("estimate") is None or first.get("estimate") is None or second.get("estimate") is None:
        return None
    return float(total["estimate"] - (first["estimate"] + second["estimate"]))


def _contrast_masked(y, pred_a, pred_b, tiles, labels, mask) -> dict:
    return _contrast(y[mask], pred_a[mask], pred_b[mask], tiles[mask], labels)


def _tertile_masks(area: np.ndarray, edges: list[float]) -> dict[str, np.ndarray]:
    low, high = edges
    return {"small": area <= low, "medium": (area > low) & (area <= high), "large": area > high}


def _slices(y, predictions, tiles, labels, masks: dict[str, np.ndarray]) -> dict:
    output = {}
    for name, mask in masks.items():
        output[name] = {
            "n": int(mask.sum()),
            "controlled": _contrast_masked(y, predictions["hsi"], predictions["sim_s2a"], tiles, labels, mask),
        }
    return output


def _influence(y, pred_a, pred_b, tiles, labels) -> list[dict]:
    from agrihsi.metrics import macro_f1

    mask = _valid(pred_a, pred_b)
    full = macro_f1(y[mask], pred_a[mask], labels) - macro_f1(y[mask], pred_b[mask], labels)
    rows = []
    for tile in np.unique(tiles):
        chosen = mask & (tiles != tile)
        if len(np.unique(tiles[chosen])) < 2:
            continue
        delta = macro_f1(y[chosen], pred_a[chosen], labels) - macro_f1(y[chosen], pred_b[chosen], labels)
        rows.append({"tile": str(tile), "delta_without_tile": float(delta), "change": float(delta - full)})
    return rows


def _write_tables(output: Path, manifest: list[dict], summary: dict, y, tiles, predictions, supported) -> None:
    def write(path: Path, header: list[str], rows: list[list]) -> None:
        lines = [",".join(header)]
        for row in rows:
            lines.append(",".join("" if value is None else str(value) for value in row))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write(
        output / "spatial_fold_manifest.csv",
        ["tile", "fold", "n_segments", "n_2022", "n_2023", "n_may", "n_june"],
        [[row["tile"], row["fold"], row["n_segments"], row["n_2022"], row["n_2023"], row["n_may"], row["n_june"]] for row in manifest],
    )
    contrast_rows = []
    for name, payload in summary["contrasts"].items():
        ci = payload.get("ci95") or [None, None]
        contrast_rows.append([name, payload.get("estimate"), ci[0], ci[1], payload.get("excludes_zero"), payload.get("n")])
    write(output / "paired_contrasts.csv", ["contrast", "estimate", "ci_low", "ci_high", "excludes_zero", "n"], contrast_rows)
    write(
        output / "leave_group_out_sensitivity.csv",
        ["tile", "delta_without_tile", "change_from_full"],
        [[row["tile"], row["delta_without_tile"], row["change"]] for row in summary["influence"]],
    )
    tile_rows = []
    from agrihsi.metrics import macro_f1

    for tile in np.unique(tiles):
        chosen = tiles == tile
        if int(chosen.sum()) < 10:
            continue
        tile_rows.append(
            [
                tile,
                int(chosen.sum()),
                macro_f1(y[chosen], predictions["hsi"][chosen], supported),
                macro_f1(y[chosen], predictions["sim_s2a"][chosen], supported),
                macro_f1(y[chosen], predictions["s2_year"][chosen], supported),
                macro_f1(y[chosen], predictions["hsi_s2"][chosen], supported),
            ]
        )
    write(
        output / "tile_level_metrics.csv",
        ["tile", "n", "f1_hsi", "f1_sim_s2a", "f1_s2_year", "f1_hsi_s2"],
        tile_rows,
    )
