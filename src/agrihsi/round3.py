"""Additional checks: wavelength assignments, classifiers, the cloud mask and evaluation protocols.

New predictions are written under outputs/revision3. Earlier fold files are not
replaced. Radiometric shifts are diagnostic scenarios, not a correction applied
to the reported spectra.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from agrihsi.cache import _components, _weighted_means, discover_h5, extract_segments, read_window
from agrihsi.metrics import class_f1, macro_f1, overall_accuracy, paired_delta_bootstrap, tile_wilcoxon
from agrihsi.models import balanced_sample_weight, fit_hgb
from agrihsi.revision import (
    MIN_TRAIN,
    N_BOOT,
    SEED,
    _fit_matrix,
    _jsonable,
    _prior_columns,
    _select_map,
    _weights_for,
    load_measured_srf,
)
from agrihsi.revision_design import (
    end_of_month,
    frames_available,
    keep_nonoverlapping,
    masked_series,
    spectral_agreement,
    supported_labels,
    weighted_f1,
)
from agrihsi.splits import parse_window
from agrihsi.srf import apply_srf, candidate_index_maps, gaussian_srf, load_enmap_nominal_bands

MAP_NAMES = (
    "drop_water_both",
    "drop_water_1400",
    "drop_water_1900",
    "drop_overlap_alternate",
    "drop_ends",
    "drop_last",
    "drop_first",
)
MONTHS = (3, 6, 8, 10, 12)
CORE_NAMES = ("hsi", "sim", "s2", "s2_sim", "s2_hsi", "known_sim", "known_hsi")


def _log(path: Path, message: str) -> None:
    line = time.strftime("%H:%M:%S") + " " + message
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")


def _groups(tiles: np.ndarray):
    unique = np.unique(tiles)
    groups = [np.flatnonzero(tiles == tile) for tile in unique]
    return unique, groups


def bootstrap_stat(tiles: np.ndarray, stat, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    point = stat(np.arange(len(tiles)))
    unique, groups = _groups(tiles)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw in range(n_boot):
        chosen = rng.integers(0, len(unique), size=len(unique))
        index = np.concatenate([groups[i] for i in chosen])
        draws[draw] = stat(index)
    finite = draws[np.isfinite(draws)]
    if finite.size == 0 or not np.isfinite(point):
        return {"estimate": None, "ci95": None, "excludes_zero": None, "n_boot": int(n_boot), "n_tiles": int(len(unique))}
    low, high = np.percentile(finite, [2.5, 97.5])
    return {
        "estimate": float(point),
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
        "n_boot": int(n_boot),
        "n_tiles": int(len(unique)),
        "n_finite": int(finite.size),
    }


def _metric_delta(y, pred_a, pred_b, tiles, labels, metric) -> dict:
    def stat(index: np.ndarray) -> float:
        return float(metric(y[index], pred_a[index], labels) - metric(y[index], pred_b[index], labels))

    if metric is overall_accuracy:
        def stat(index: np.ndarray) -> float:
            return float(overall_accuracy(y[index], pred_a[index]) - overall_accuracy(y[index], pred_b[index]))

    return bootstrap_stat(tiles, stat)


def _class_delta(y, pred_a, pred_b, tiles, label: int) -> dict:
    def stat(index: np.ndarray) -> float:
        left = class_f1(y[index], pred_a[index], label)
        right = class_f1(y[index], pred_b[index], label)
        if not np.isfinite(left) or not np.isfinite(right):
            return float("nan")
        return float(left - right)

    out = bootstrap_stat(tiles, stat)
    out["support"] = int(np.sum(y == label))
    out["f1_a"] = class_f1(y, pred_a, label)
    out["f1_b"] = class_f1(y, pred_b, label)
    return out


def _prf(y, pred, label: int) -> dict:
    truth = y == label
    predicted = pred == label
    tp = int(np.count_nonzero(predicted & truth))
    fp = int(np.count_nonzero(predicted & ~truth))
    fn = int(np.count_nonzero(~predicted & truth))
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    return {"precision": precision, "recall": recall, "support": int(truth.sum())}


def primary_mask(window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _unique, first = np.unique(window, return_index=True)
    first = np.sort(first)
    unique_window = window[first]
    parsed = [parse_window(name) for name in unique_window]
    if any(row is None for row in parsed):
        raise RuntimeError("a cached window id could not be parsed")
    group = np.asarray([f"{row['tile']}|{row['date']}|{row['clock']}|{row['scene']}" for row in parsed])
    _groups_id, group_codes = np.unique(group, return_inverse=True)
    keep_window = keep_nonoverlapping(
        group_codes,
        np.asarray([row["x"] for row in parsed], dtype=np.int32),
        np.asarray([row["y"] for row in parsed], dtype=np.int32),
    )
    return np.isin(window, unique_window[keep_window]), unique_window[keep_window]


def _load_oof(project: Path):
    stored = np.load(project / "outputs" / "revision" / "oof_predictions.npz")
    result = json.loads((project / "outputs" / "revision" / "revision_results.json").read_text(encoding="utf-8"))
    labels = np.asarray(result["protocol"]["well_supported"]["ids"], dtype=np.int32)
    return stored, result, labels


def analyze_existing(project: Path, data_root: Path) -> dict:
    """Contrasts that reuse the saved out-of-fold predictions."""
    out = project / "outputs" / "revision3"
    log = out / "STATUS.txt"
    _log(log, "existing-prediction analysis started")
    oof, result, labels = _load_oof(project)
    y = np.asarray(oof["y"], dtype=np.int32)
    tiles = np.asarray(oof["tile"]).astype(str)
    years = np.asarray(oof["year"], dtype=np.int32)
    purity = np.asarray(oof["purity30"], dtype=np.float64)
    fold = np.asarray(oof["fold"], dtype=np.int16)

    cache = np.load(data_root / "cache" / "parcels.npz", mmap_mode="r")
    window = np.asarray(cache["window"]).astype(str)
    mask, _kept = primary_mask(window)
    level2 = np.asarray(cache["level2"][mask], dtype=np.int32)
    if level2.shape != y.shape or not np.array_equal(level2, y):
        raise RuntimeError("primary index does not match the saved predictions")
    level3 = np.asarray(cache["level3"][mask], dtype=np.int32)
    from agrihsi.labels import load_hierarchy

    hierarchy = load_hierarchy(project / "resources" / "cascade_labels.csv")

    def pair(name: str, left: str, right: str) -> dict:
        valid = (oof[left] >= 0) & (oof[right] >= 0)
        row = {
            "macro_f1": _metric_delta(y[valid], oof[left][valid], oof[right][valid], tiles[valid], labels, macro_f1),
            "weighted_f1": _metric_delta(y[valid], oof[left][valid], oof[right][valid], tiles[valid], labels, weighted_f1),
            "overall_accuracy": _metric_delta(y[valid], oof[left][valid], oof[right][valid], tiles[valid], labels, overall_accuracy),
            "n": int(valid.sum()),
        }
        row["macro_f1"]["wilcoxon"] = tile_wilcoxon(y[valid], oof[left][valid], oof[right][valid], tiles[valid], labels)
        _log(log, f"metrics {name} macro {row['macro_f1']['estimate']}")
        return row

    metrics = {
        "controlled_s2a": pair("controlled", "hsi", "sim_s2a"),
        "conditional": pair("conditional", "hsi_s2", "s2_sim"),
        "operational": pair("operational", "hsi_s2", "s2_year"),
        "strict_conditional": pair("strict_conditional", "hsi_known", "sim_known"),
        "strict_operational": pair("strict_operational", "hsi_known", "s2_known"),
        "history_given_year": pair("history", "prior_all", "prior_s2"),
        "pca40_minus_hsi": pair("pca40", "pca_40", "hsi"),
        "pca10_minus_hsi": pair("pca10", "pca_10", "hsi"),
    }

    valid_time = (oof["hsi_known"] >= 0) & (oof["sim_known"] >= 0) & (oof["hsi_s2"] >= 0) & (oof["s2_sim"] >= 0)

    def temporal(index: np.ndarray) -> float:
        limited = macro_f1(y[valid_time][index], oof["hsi_known"][valid_time][index], labels) - macro_f1(
            y[valid_time][index], oof["sim_known"][valid_time][index], labels
        )
        annual = macro_f1(y[valid_time][index], oof["hsi_s2"][valid_time][index], labels) - macro_f1(
            y[valid_time][index], oof["s2_sim"][valid_time][index], labels
        )
        return float(limited - annual)

    temporal_block = bootstrap_stat(tiles[valid_time], temporal)
    differences = []
    for tile in np.unique(tiles[valid_time]):
        index = np.flatnonzero(tiles[valid_time] == tile)
        if index.size < 10:
            continue
        differences.append(temporal(index))
    temporal_block["wilcoxon_n"] = len(differences)
    temporal_block["wilcoxon_median"] = float(np.median(differences)) if differences else None
    if len(differences) >= 10 and not np.allclose(differences, 0):
        from scipy.stats import wilcoxon

        temporal_block["wilcoxon_p"] = float(wilcoxon(differences, alternative="two-sided", method="auto").pvalue)
    _log(log, f"temporal interaction {temporal_block['estimate']}")

    high = purity >= 0.9

    def purity_interaction(index: np.ndarray) -> float:
        hi = index[high[index]]
        lo = index[~high[index]]
        if hi.size < 30 or lo.size < 30:
            return float("nan")
        gain_hi = macro_f1(y[hi], oof["hsi"][hi], labels) - macro_f1(y[hi], oof["sim_s2a"][hi], labels)
        gain_lo = macro_f1(y[lo], oof["hsi"][lo], labels) - macro_f1(y[lo], oof["sim_s2a"][lo], labels)
        return float(gain_hi - gain_lo)

    purity_block = bootstrap_stat(tiles, purity_interaction)
    purity_block["n_high"] = int(high.sum())
    purity_block["n_other"] = int((~high).sum())
    _log(log, f"purity interaction {purity_block['estimate']}")

    support = {int(label): int(np.sum(y == label)) for label in labels}
    median_support = float(np.median(list(support.values())))
    major = np.asarray([label for label in labels if support[int(label)] >= median_support], dtype=np.int32)
    tail = np.asarray([label for label in labels if support[int(label)] < median_support], dtype=np.int32)

    def frequency_interaction(index: np.ndarray) -> float:
        gain_major = macro_f1(y[index], oof["hsi"][index], major) - macro_f1(y[index], oof["sim_s2a"][index], major)
        gain_tail = macro_f1(y[index], oof["hsi"][index], tail) - macro_f1(y[index], oof["sim_s2a"][index], tail)
        return float(gain_major - gain_tail)

    frequency = bootstrap_stat(tiles, frequency_interaction)
    frequency["median_support"] = median_support
    frequency["n_major_classes"] = int(len(major))
    frequency["n_tail_classes"] = int(len(tail))
    from scipy.stats import spearmanr

    class_gain = np.asarray([class_f1(y, oof["hsi"], int(label)) - class_f1(y, oof["sim_s2a"], int(label)) for label in labels])
    class_n = np.asarray([support[int(label)] for label in labels], dtype=float)
    rho, p_value = spearmanr(class_n, class_gain)
    frequency["spearman_support_vs_gain"] = float(rho)
    frequency["spearman_p"] = float(p_value)

    per_class = []
    for label in labels:
        left = _prf(y, oof["hsi"], int(label))
        right = _prf(y, oof["sim_s2a"], int(label))
        per_class.append(
            {
                "id": int(label),
                "support": support[int(label)],
                "precision_hsi": left["precision"],
                "precision_sim": right["precision"],
                "recall_hsi": left["recall"],
                "recall_sim": right["recall"],
                "f1_hsi": class_f1(y, oof["hsi"], int(label)),
                "f1_sim": class_f1(y, oof["sim_s2a"], int(label)),
            }
        )

    focus_keys = (
        ("grain maize corn popcorn", "Grain maize"),
        ("green silo maize", "Silage maize"),
        ("rapeseed rape", "Rapeseed"),
        ("beetroot beets", "Beet"),
        ("common soft wheat", "Soft wheat"),
        ("barley", "Barley"),
        ("sunflower", "Sunflower"),
        ("flax linseed", "Flax"),
        ("vineyards wine vine rebland grapes", "Grapevine"),
        ("potatoes", "Potato"),
    )
    level3_rows = []
    names = {int(label): hierarchy.name(3, int(label)) for label in np.unique(level3) if int(label) > 0}
    for key, display in focus_keys:
        matches = [label for label, name in names.items() if name == key]
        if not matches:
            level3_rows.append({"display": display, "name": key, "status": "name_not_found"})
            continue
        label = matches[0]
        level3_rows.append(
            {
                "display": display,
                "name": key,
                "id": int(label),
                "inclusion": "pre-specified focus list used in Figure 6",
                **_class_delta(level3, oof["level3_hsi"], oof["level3_sim"], tiles, int(label)),
            }
        )
        _log(log, f"level3 {display} {level3_rows[-1].get('estimate')}")

    def year_block(year: int) -> dict:
        chosen = years == year
        block = paired_delta_bootstrap(y[chosen], oof["hsi"][chosen], oof["sim_s2a"][chosen], tiles[chosen], labels, N_BOOT, SEED)
        block["n"] = int(chosen.sum())
        block["folds"] = {str(int(item)): int(np.sum(chosen & (fold == item))) for item in np.unique(fold)}
        block["wilcoxon"] = tile_wilcoxon(y[chosen], oof["hsi"][chosen], oof["sim_s2a"][chosen], tiles[chosen], labels)
        return block

    payload = {
        "note": (
            "These intervals resample tiles with the out-of-fold predictions held fixed. "
            "They do not refit the models. Overall accuracy counts segments, not field area. "
            "The temporal statistic is the date-limited conditional gain minus the full-year conditional gain."
        ),
        "metrics": metrics,
        "temporal_interaction": temporal_block,
        "purity_interaction": purity_block,
        "frequency": frequency,
        "per_class_precision_recall": per_class,
        "level3_focus": level3_rows,
        "by_year": {"2022": year_block(2022), "2023": year_block(2023)},
    }
    _write(out / "existing.json", payload)
    _log(log, "existing-prediction analysis stored")
    return payload


def _sample_raw(path: Path) -> dict:
    import h5py

    with h5py.File(path, "r") as handle:
        enmap = np.asarray(handle["EnMAP_data"], dtype=np.float64)
        s2 = np.asarray(handle["S2_data"], dtype=np.float64)
        cloud = np.asarray(handle["EnMAP_cloud"])
        attrs = {
            "EnMAP_data": sorted(handle["EnMAP_data"].attrs.keys()),
            "S2_data": sorted(handle["S2_data"].attrs.keys()),
            "EnMAP_cloud": sorted(handle["EnMAP_cloud"].attrs.keys()),
        }
    def stats(array: np.ndarray) -> dict:
        flat = array.ravel()[:: max(1, array.size // 8000)]
        return {
            "min": float(flat.min()),
            "p50": float(np.median(flat)),
            "p99": float(np.percentile(flat, 99)),
            "max": float(flat.max()),
            "fraction_negative": float(np.mean(array < 0)),
            "fraction_above_10000": float(np.mean(array > 10000)),
        }
    cloud = np.squeeze(cloud)
    return {
        "window": path.stem,
        "attrs": attrs,
        "enmap": stats(enmap),
        "s2": stats(s2),
        "cloud_unique_head": [int(value) for value in np.unique(cloud)[:8]],
        "cloud_fraction_positive": float(np.mean(cloud > 0)),
    }


def audit_raw_files(project: Path, data_root: Path) -> dict:
    out = project / "outputs" / "revision3"
    log = out / "STATUS.txt"
    files = discover_h5(data_root / "h5")
    names = sorted(files)
    pick = [names[int(i)] for i in np.linspace(0, len(names) - 1, 24).astype(int)]
    rows = [_sample_raw(files[name]) for name in pick]
    enmap_p50 = [row["enmap"]["p50"] for row in rows]
    s2_p50 = [row["s2"]["p50"] for row in rows]
    payload = {
        "n_files_sampled": len(rows),
        "attribute_keys_union": {
            key: sorted({item for row in rows for item in row["attrs"][key]})
            for key in ("EnMAP_data", "S2_data", "EnMAP_cloud")
        },
        "enmap_p50_across_files": {"min": float(min(enmap_p50)), "median": float(np.median(enmap_p50)), "max": float(max(enmap_p50))},
        "s2_p50_across_files": {"min": float(min(s2_p50)), "median": float(np.median(s2_p50)), "max": float(max(s2_p50))},
        "files_with_positive_cloud": int(sum(row["cloud_fraction_positive"] > 0 for row in rows)),
        "interpretation": (
            "The sampled files store int16 values in the thousands and the datasets have no scale or offset attributes. "
            "Dividing by 10000 is the scale used to build the cache. A further offset of -1000 is not recorded in the files. "
            "Scenarios that add or subtract 0.1 reflectance are diagnostic only."
        ),
        "files": rows,
    }
    _write(out / "radiometry_raw.json", payload)
    _log(log, f"raw audit stored; S2 median of file medians {payload['s2_p50_across_files']['median']:.1f}")
    return payload


def assemble(project: Path, data_root: Path) -> dict:
    cache = np.load(data_root / "cache" / "parcels.npz", mmap_mode="r")
    window = np.asarray(cache["window"]).astype(str)
    mask, kept = primary_mask(window)
    meta = np.load(project / "outputs" / "revision" / "window_metadata.npz")
    date_of = {str(name): index for index, name in enumerate(meta["window"])}
    windows = window[mask]
    date_index = np.asarray([date_of[name] for name in windows], dtype=np.int32)
    centres, _fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(project / "resources" / "S2_SRF_v4.xlsx")
    return {
        "y": np.asarray(cache["level2"][mask], dtype=np.int32),
        "level3": np.asarray(cache["level3"][mask], dtype=np.int32),
        "prior": np.asarray(cache["prior2"][mask], dtype=np.int32),
        "tiles": np.asarray(cache["tile"][mask]).astype(str),
        "years": np.asarray(cache["year"][mask], dtype=np.int32),
        "months": np.asarray(cache["month"][mask], dtype=np.int32),
        "enmap_date": np.asarray(cache["date"][mask], dtype=np.int32),
        "area": np.asarray(cache["area"][mask], dtype=np.int32),
        "hsi": np.asarray(cache["hsi_30"][mask], dtype=np.float32),
        "s2": np.asarray(cache["s2_30"][mask], dtype=np.float32),
        "s2_dates": np.asarray(meta["s2_date"][date_index], dtype=np.int32),
        "windows": windows,
        "fold": np.asarray(np.load(project / "outputs" / "revision" / "oof_predictions.npz")["fold"], dtype=np.int16),
        "centres": centres,
        "measured": measured,
        "kept_windows": kept,
        "cache_path": data_root / "cache" / "parcels.npz",
    }


def _observed_s2(data: dict) -> np.ndarray:
    frame = np.clip(data["months"] - 1, 0, data["s2"].shape[1] - 1)
    return data["s2"][np.arange(len(frame)), frame, :]


def agreement_scenarios(data: dict, log: Path) -> dict:
    observed = _observed_s2(data)
    maps = candidate_index_maps(data["centres"], data["hsi"].shape[1])
    per_map = {}
    for name, index in maps.items():
        weights = _weights_for(data["centres"][index], "s2a", data["measured"])
        simulated = apply_srf(data["hsi"], weights)
        per_map[name] = {
            "stored": spectral_agreement(simulated, observed),
            "s2_minus_0p1": spectral_agreement(simulated, observed - 0.1),
            "enmap_plus_0p1": spectral_agreement(apply_srf(data["hsi"] + 0.1, weights), observed),
        }
        _log(log, f"agreement {name} bias {per_map[name]['stored']['bias_mean']:.4f}")
    by_fold = []
    for fold_id in range(5):
        train = data["fold"] != fold_id
        test = data["fold"] == fold_id
        selection = _select_map(data["hsi"][train], observed[train], data["centres"], data["measured"])
        weights = _weights_for(selection["wavelengths"], "s2a", data["measured"])
        simulated = apply_srf(data["hsi"], weights)
        bias = simulated[train] - observed[train]
        offset = bias.mean(axis=0)
        corrected = simulated - offset
        by_fold.append(
            {
                "fold": fold_id,
                "chosen_map": selection["chosen_map"],
                "tied_maps": selection["tied_maps"],
                "train_pearson": selection["train_pearson_s2a"],
                "test_stored": spectral_agreement(simulated[test], observed[test]),
                "test_after_train_band_offset": spectral_agreement(corrected[test], observed[test]),
                "train_band_offset": offset.tolist(),
            }
        )
    return {"per_map_all_segments": per_map, "train_fold_offset": by_fold}


def _predict_kind(x_train, y_train, x_test, kind: str, seed: int = SEED) -> np.ndarray:
    if kind == "hgb":
        return _fit_matrix(x_train, y_train, x_test, "hgb")
    from agrihsi.revision import MAX_PER_CLASS, cap_per_class
    from agrihsi.models import prepare_features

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
    if kind == "tuned":
        model, _n_iter = _tuned_hgb(x_fit, y_fit, seed)
        return model.predict(x_out).astype(np.int16)
    if kind == "cat":
        model = _catboost(x_fit, y_fit, seed)
        return np.asarray(model.predict(x_out)).astype(np.int16).ravel()
    raise ValueError(kind)


def _tuned_hgb(x_fit, y_fit, seed: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    try:
        probe = HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=0.1,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=seed,
        )
        probe.fit(x_fit, y_fit, sample_weight=balanced_sample_weight(y_fit))
        n_iter = max(int(probe.n_iter_), 1)
    except Exception:
        n_iter = 200
    return fit_hgb(x_fit, y_fit, seed, max_iter=n_iter), n_iter


def _inner_split(y: np.ndarray, seed: int, fraction: float = 0.15):
    rng = np.random.default_rng(seed)
    val = np.zeros(len(y), dtype=bool)
    for label in np.unique(y):
        index = np.flatnonzero(y == label)
        if index.size < 2:
            continue
        n_val = min(index.size - 1, max(1, int(round(index.size * fraction))))
        val[rng.choice(index, size=n_val, replace=False)] = True
    if not np.any(val) or np.all(val):
        cut = max(1, int(len(y) * fraction))
        val[:cut] = True
        val[cut:] = False
    return ~val, val


def _cat_task() -> str:
    if getattr(_cat_task, "value", None):
        return _cat_task.value
    from catboost import CatBoostClassifier

    try:
        probe = CatBoostClassifier(iterations=2, depth=2, task_type="GPU", verbose=False, allow_writing_files=False, loss_function="MultiClass")
        probe.fit(np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.2], [0.8, 0.8]]), np.array([0, 1, 0, 1]))
        _cat_task.value = "GPU"
    except Exception:
        _cat_task.value = "CPU"
    return _cat_task.value


def _catboost(x_fit, y_fit, seed: int):
    from catboost import CatBoostClassifier

    train, val = _inner_split(y_fit, seed)
    task = _cat_task()
    common = dict(
        loss_function="MultiClass",
        learning_rate=0.08,
        depth=6,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        task_type=task,
    )
    probe = CatBoostClassifier(iterations=400, **common)
    probe.fit(
        x_fit[train],
        y_fit[train],
        sample_weight=balanced_sample_weight(y_fit[train]),
        eval_set=(x_fit[val], y_fit[val]),
        early_stopping_rounds=30,
    )
    iterations = max(int(probe.get_best_iteration() or 200), 1)
    final = CatBoostClassifier(iterations=iterations, **common)
    final.fit(x_fit, y_fit, sample_weight=balanced_sample_weight(y_fit))
    return final


def _core_matrices(data: dict, sim: np.ndarray) -> dict[str, np.ndarray]:
    full = masked_series(data["s2"], np.ones((len(data["y"]), data["s2"].shape[1]), dtype=bool))
    known = masked_series(data["s2"], frames_available(data["s2_dates"], data["enmap_date"]))
    hsi = data["hsi"]
    return {
        "hsi": hsi,
        "sim": sim,
        "s2": full,
        "s2_sim": np.concatenate([full, sim], axis=1),
        "s2_hsi": np.concatenate([full, hsi], axis=1),
        "known_sim": np.concatenate([known, sim], axis=1),
        "known_hsi": np.concatenate([known, hsi], axis=1),
        "full": full,
        "known": known,
    }


def _fit_fold_round3(data: dict, fold_id: int, log: Path) -> dict:
    train = data["fold"] != fold_id
    test = data["fold"] == fold_id
    y = data["y"]
    observed = _observed_s2(data)
    selection = _select_map(data["hsi"][train], observed[train], data["centres"], data["measured"])
    weights = _weights_for(selection["wavelengths"], "s2a", data["measured"])
    sim = apply_srf(data["hsi"], weights).astype(np.float32)
    matrices = _core_matrices(data, sim)
    out = {}
    n_iter = {}

    def fit(name: str, matrix: np.ndarray, kind: str = "hgb") -> None:
        started = time.time()
        try:
            out[name] = _predict_kind(matrix[train], y[train], matrix[test], kind)
        except Exception as exc:
            out[name] = np.full(int(test.sum()), -1, dtype=np.int16)
            _log(log, f"fold {fold_id} {name} {kind} failed: {exc}")
            return
        _log(log, f"fold {fold_id} {name} {kind} {time.time() - started:.0f}s")

    # Sanity against the published fold, then the models the review asked for.
    fit("check_hsi", data["hsi"])
    fit("check_sim", sim)
    fit("check_s2", matrices["full"])

    maps = candidate_index_maps(data["centres"], data["hsi"].shape[1])
    for map_name, index in maps.items():
        if map_name == selection["chosen_map"]:
            continue
        alt_weights = _weights_for(data["centres"][index], "s2a", data["measured"])
        alt = apply_srf(data["hsi"], alt_weights).astype(np.float32)
        alt_full = matrices["full"]
        alt_known = matrices["known"]
        fit(f"map_{map_name}_sim", alt)
        fit(f"map_{map_name}_s2sim", np.concatenate([alt_full, alt], axis=1))
        fit(f"map_{map_name}_known", np.concatenate([alt_known, alt], axis=1))

    prior_columns, prior_ids = _prior_columns(data["prior"], data["prior"][train])
    fit("prior_tm", np.concatenate([prior_columns, matrices["full"], sim], axis=1))
    fit("prior_known_m", np.concatenate([prior_columns, matrices["known"], sim], axis=1))
    fit("prior_known_h", np.concatenate([prior_columns, matrices["known"], data["hsi"]], axis=1))

    frame_month = np.arange(data["s2"].shape[1])[None, :] + 1
    previous = masked_series(data["s2"], frame_month < data["months"][:, None])
    fit("s2_prev", previous)
    fit("sim_prev", np.concatenate([previous, sim], axis=1))
    fit("hsi_prev", np.concatenate([previous, data["hsi"]], axis=1))

    for month in MONTHS:
        series = masked_series(data["s2"], frames_available(data["s2_dates"], end_of_month(data["years"], month)))
        fit(f"sim_m{month}", np.concatenate([series, sim], axis=1))

    for name in CORE_NAMES:
        fit(f"tuned_{name}", matrices[name], "tuned")
        fit(f"cat_{name}", matrices[name], "cat")

    out["chosen_map"] = selection["chosen_map"]
    out["prior_ids"] = prior_ids
    out["n_iter"] = n_iter
    return out


def _stack_checks(data: dict, stored_oof, fold_id: int, pred: dict, log: Path) -> dict:
    test = np.flatnonzero(data["fold"] == fold_id)
    report = {}
    for name, key in (("hsi", "hsi"), ("sim", "sim_s2a"), ("s2", "s2_year")):
        match = np.array_equal(pred[f"check_{name}"], stored_oof[key][test])
        report[name] = {"exact_match": bool(match)}
        _log(log, f"sanity fold {fold_id} {name} match {match}")
    return report


def fit_models(project: Path, data_root: Path) -> dict:
    out = project / "outputs" / "revision3"
    log = out / "STATUS.txt"
    _log(log, "loading primary arrays")
    data = assemble(project, data_root)
    oof = np.load(project / "outputs" / "revision" / "oof_predictions.npz")
    if not np.array_equal(data["y"], np.asarray(oof["y"])):
        raise RuntimeError("assembled labels do not match the saved predictions")
    agreement = agreement_scenarios(data, log)
    _write(out / "agreement.json", agreement)

    # One-fold invariance. A uniform shift of a fully observed feature is removed
    # by the within-fold scaler. A shift of a zero-filled series is not.
    fold0 = data["fold"] != 0
    test0 = data["fold"] == 0
    y = data["y"]
    observed0 = _observed_s2(data)
    selection0 = _select_map(data["hsi"][fold0], observed0[fold0], data["centres"], data["measured"])
    weights0 = _weights_for(np.asarray(selection0["wavelengths"]), "s2a", data["measured"])
    sim0 = apply_srf(data["hsi"], weights0).astype(np.float32)
    full0 = masked_series(data["s2"], np.ones((len(y), data["s2"].shape[1]), dtype=bool))
    sanity = _stack_checks(
        data,
        oof,
        0,
        {
            "check_hsi": _fit_matrix(data["hsi"][fold0], y[fold0], data["hsi"][test0], "hgb"),
            "check_sim": _fit_matrix(sim0[fold0], y[fold0], sim0[test0], "hgb"),
            "check_s2": _fit_matrix(full0[fold0], y[fold0], full0[test0], "hgb"),
        },
        log,
    )
    _write(out / "sanity.json", sanity)
    if not all(item["exact_match"] for item in sanity.values()):
        raise RuntimeError("round-3 features do not reproduce the published fold-0 predictions")
    shifted_s2 = np.array(data["s2"], copy=True)
    shifted_s2 -= np.float32(0.1)
    present = np.ones((len(y), data["s2"].shape[1]), dtype=bool)
    full_shift = masked_series(shifted_s2, present)
    known_shift = masked_series(shifted_s2, frames_available(data["s2_dates"], data["enmap_date"]))
    hsi_shift = data["hsi"] + np.float32(0.1)
    invariance = {
        "hsi_plus_0p1_exact": bool(np.array_equal(_fit_matrix(hsi_shift[fold0], y[fold0], hsi_shift[test0], "hgb"), oof["hsi"][test0])),
        "s2_year_minus_0p1_exact": bool(np.array_equal(_fit_matrix(full_shift[fold0], y[fold0], full_shift[test0], "hgb"), oof["s2_year"][test0])),
        "s2_known_minus_0p1_exact": bool(np.array_equal(_fit_matrix(known_shift[fold0], y[fold0], known_shift[test0], "hgb"), oof["s2_known"][test0])),
    }
    _write(out / "invariance.json", invariance)
    _log(log, f"invariance {invariance}")

    fold_dir = out / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    for fold_id in range(5):
        destination = fold_dir / f"fold_{fold_id}.npz"
        if destination.exists():
            _log(log, f"fold {fold_id} checkpoint present")
            continue
        pred = _fit_fold_round3(data, fold_id, log)
        if fold_id == 0:
            sanity = _stack_checks(data, oof, fold_id, pred, log)
            _write(out / "sanity.json", sanity)
            if not all(item["exact_match"] for item in sanity.values()):
                raise RuntimeError("round-3 features do not reproduce the published fold-0 predictions")
        arrays = {key: value for key, value in pred.items() if isinstance(value, np.ndarray)}
        meta = {key: value for key, value in pred.items() if not isinstance(value, np.ndarray)}
        arrays["meta_json"] = np.str_(json.dumps(meta))
        np.savez_compressed(destination, **arrays)
        _log(log, f"fold {fold_id} checkpoint stored")
    return {"agreement": agreement, "invariance": invariance, "sanity": sanity}


def score_models(project: Path) -> dict:
    out = project / "outputs" / "revision3"
    log = out / "STATUS.txt"
    oof, _result, labels = _load_oof(project)
    y = np.asarray(oof["y"], dtype=np.int32)
    tiles = np.asarray(oof["tile"]).astype(str)
    fold = np.asarray(oof["fold"], dtype=np.int16)
    collected: dict[str, np.ndarray] = {}
    for fold_id in range(5):
        stored = np.load(out / "folds" / f"fold_{fold_id}.npz")
        test = fold == fold_id
        for key in stored.files:
            if key in {"meta_json"} or key.startswith("check_"):
                continue
            if key not in collected:
                collected[key] = np.full(len(y), -1, dtype=np.int16)
            collected[key][test] = stored[key]
    np.savez_compressed(out / "round3_predictions.npz", **collected)

    def contrast(left: np.ndarray, right: np.ndarray) -> dict:
        valid = (left >= 0) & (right >= 0)
        block = paired_delta_bootstrap(y[valid], left[valid], right[valid], tiles[valid], labels, N_BOOT, SEED)
        block["n"] = int(valid.sum())
        block["wilcoxon"] = tile_wilcoxon(y[valid], left[valid], right[valid], tiles[valid], labels)
        block["macro_f1_left"] = macro_f1(y[valid], left[valid], labels)
        block["macro_f1_right"] = macro_f1(y[valid], right[valid], labels)
        return block

    chosen = json.loads(str(np.load(out / "folds" / "fold_0.npz")["meta_json"]))["chosen_map"]
    maps = {}
    for name in MAP_NAMES:
        if name == chosen:
            maps[name] = {
                "controlled": contrast(oof["hsi"], oof["sim_s2a"]),
                "conditional": contrast(oof["hsi_s2"], oof["s2_sim"]),
                "date_limited_conditional": contrast(oof["hsi_known"], oof["sim_known"]),
                "source": "published revision predictions",
            }
            continue
        maps[name] = {
            "controlled": contrast(oof["hsi"], collected[f"map_{name}_sim"]),
            "conditional": contrast(oof["hsi_s2"], collected[f"map_{name}_s2sim"]),
            "date_limited_conditional": contrast(oof["hsi_known"], collected[f"map_{name}_known"]),
            "source": "refit simulated multispectral arm only",
        }
        _log(log, f"map {name} controlled {maps[name]['controlled']['estimate']}")

    payload = {
        "chosen_map": chosen,
        "wavelength_maps": maps,
        "history_conditional_same_simulated_bands": contrast(oof["prior_all"], collected["prior_tm"]),
        "history_date_limited_conditional": contrast(collected["prior_known_h"], collected["prior_known_m"]),
        "previous_complete_month": {
            "definition": "Sentinel-2 frames whose nominal month is strictly before the EnMAP month. May uses January-April and June uses January-May.",
            "conditional": contrast(collected["hsi_prev"], collected["sim_prev"]),
            "operational": contrast(collected["hsi_prev"], collected["s2_prev"]),
            "additional_view": contrast(collected["sim_prev"], collected["s2_prev"]),
        },
        "tuned_hgb": {
            "controlled": contrast(collected["tuned_hsi"], collected["tuned_sim"]),
            "conditional": contrast(collected["tuned_s2_hsi"], collected["tuned_s2_sim"]),
            "operational": contrast(collected["tuned_s2_hsi"], collected["tuned_s2"]),
            "date_limited_conditional": contrast(collected["tuned_known_hsi"], collected["tuned_known_sim"]),
        },
        "catboost": {
            "controlled": contrast(collected["cat_hsi"], collected["cat_sim"]),
            "conditional": contrast(collected["cat_s2_hsi"], collected["cat_s2_sim"]),
            "operational": contrast(collected["cat_s2_hsi"], collected["cat_s2"]),
            "date_limited_conditional": contrast(collected["cat_known_hsi"], collected["cat_known_sim"]),
        },
        "month_simulated": {
            f"m{month}": contrast(oof[f"hsi_m{month}"], collected[f"sim_m{month}"]) for month in MONTHS
        },
    }
    _write(out / "models.json", payload)
    _log(log, "model contrasts stored")
    return payload


def _fit_seed(x_train, y_train, x_test, model_seed: int, cap_seed: int = SEED) -> np.ndarray:
    from agrihsi.models import cap_per_class, prepare_features
    from agrihsi.revision import MAX_PER_CLASS

    classes, counts = np.unique(y_train, return_counts=True)
    eligible = classes[counts >= MIN_TRAIN]
    keep = np.isin(y_train, eligible)
    if eligible.size < 2 or int(keep.sum()) < 20:
        return np.full(len(x_test), -1, dtype=np.int16)
    chosen = cap_per_class(y_train[keep], MAX_PER_CLASS, cap_seed)
    x_fit, (x_out,), _scaler = prepare_features(x_train[keep][chosen], [x_test])
    return fit_hgb(x_fit, y_train[keep][chosen], model_seed).predict(x_out).astype(np.int16)


def _clear_spectra(cube: dict, cloud: np.ndarray):
    label = cube["label"]
    component, class_of = _components(label[1])
    if int(component.max()) == 0:
        return None
    area = np.bincount(component.ravel())
    keep = [index for index, class_id in class_of.items() if area[index] >= 25]
    if not keep:
        return None
    means, weights, _purity = _weighted_means(cube["enmap"], component, 3)
    cloudy = np.squeeze(cloud) > 0
    if cloudy.shape != (64, 64):
        raise ValueError(f"cloud shape {cloudy.shape}")
    rows = np.arange(component.shape[0])[:, None] // 3
    cols = np.arange(component.shape[1])[None, :] // 3
    masked = component.copy()
    masked[cloudy[rows, cols]] = 0
    means_clear, weights_clear, _purity_clear = _weighted_means(cube["enmap"], masked, 3)
    keep_arr = np.asarray(keep, dtype=int)
    finite = np.isfinite(means[keep_arr]).all(axis=1)
    keep_arr = keep_arr[finite]
    quality = np.divide(
        weights_clear[keep_arr],
        weights[keep_arr],
        out=np.zeros(keep_arr.shape[0], dtype=np.float64),
        where=weights[keep_arr] > 0,
    )
    spectra = means_clear[keep_arr].astype(np.float32)
    spectra[weights_clear[keep_arr] <= 0] = np.nan
    return {
        "spectra": spectra,
        "quality": quality.astype(np.float32),
        "level2": np.asarray([class_of[int(index)] for index in keep_arr], dtype=np.int32),
        "area": area[keep_arr].astype(np.int32),
    }


def _cloud_worker(path_str: str) -> dict:
    path = Path(path_str)
    try:
        import h5py

        cube = read_window(path)
        with h5py.File(path, "r") as handle:
            cloud = np.asarray(handle["EnMAP_cloud"])
        extracted = extract_segments(cube, min_area=25)
        cleared = _clear_spectra(cube, cloud)
        if cleared is None or "level2" not in extracted:
            return {"window": path.stem, "ok": True, "empty": True}
        if not np.array_equal(cleared["level2"], extracted["level2"]) or not np.array_equal(cleared["area"], extracted["area"]):
            return {"window": path.stem, "ok": False, "error": "segment order did not match the cache extraction"}
        return {"window": path.stem, "ok": True, "empty": False, **cleared}
    except Exception as exc:
        return {"window": path.stem, "ok": False, "error": str(exc)}


def cloud_spectra(project: Path, data_root: Path) -> dict:
    out = project / "outputs" / "revision3"
    log = out / "STATUS.txt"
    destination = out / "cloud_spectra.npz"
    cache = np.load(data_root / "cache" / "parcels.npz", mmap_mode="r")
    window = np.asarray(cache["window"]).astype(str)
    mask, _kept = primary_mask(window)
    windows = window[mask]
    level2 = np.asarray(cache["level2"][mask], dtype=np.int32)
    area = np.asarray(cache["area"][mask], dtype=np.int32)
    files = discover_h5(data_root / "h5")
    names = list(dict.fromkeys(windows.tolist()))
    spectra = np.full((len(windows), 218), np.nan, dtype=np.float32)
    quality = np.full(len(windows), np.nan, dtype=np.float32)
    done: set[str] = set()
    if destination.exists():
        stored = np.load(destination)
        spectra = stored["spectra"]
        quality = stored["quality"]
        done = set(stored["done"].astype(str).tolist())
        _log(log, f"cloud resume {len(done)} windows")
    pending = [name for name in names if name not in done]
    rows: dict[str, list[int]] = {}
    for index, name in enumerate(windows.tolist()):
        rows.setdefault(name, []).append(index)
    _log(log, f"cloud masking {len(pending)} windows")
    from multiprocessing import Pool

    failures = []
    processed = 0
    with Pool(4) as pool:
        for result in pool.imap_unordered(_cloud_worker, [str(files[name]) for name in pending], chunksize=2):
            processed += 1
            if not result.get("ok"):
                failures.append(result)
                _log(log, f"cloud failed {result.get('window')} {result.get('error')}")
                if len(failures) >= 5:
                    pool.terminate()
                    break
                continue
            name = result["window"]
            target = rows.get(name, [])
            aligned = (
                not result.get("empty")
                and len(target) == len(result["level2"])
                and np.array_equal(np.asarray(level2[target], dtype=np.int64), np.asarray(result["level2"], dtype=np.int64))
                and np.array_equal(np.asarray(area[target], dtype=np.int64), np.asarray(result["area"], dtype=np.int64))
            )
            if not aligned:
                failures.append({"window": name, "error": "cache alignment failed", "cache_rows": len(target), "extracted": 0 if result.get("empty") else int(len(result["level2"]))})
                _log(log, f"cloud alignment failed {name}")
                if len(failures) >= 5:
                    pool.terminate()
                    break
                continue
            spectra[target] = result["spectra"]
            quality[target] = result["quality"]
            done.add(name)
            if processed % 100 == 0:
                np.savez_compressed(destination, spectra=spectra, quality=quality, done=np.asarray(sorted(done)))
                _log(log, f"cloud stored {len(done)}/{len(names)}")
    np.savez_compressed(destination, spectra=spectra, quality=quality, done=np.asarray(sorted(done)))
    summary = {
        "n_windows": len(names),
        "n_done": len(done),
        "n_failures": len(failures),
        "failures": failures[:10],
        "quality_quantiles": {
            str(q): float(np.nanquantile(quality, q)) for q in (0.0, 0.5, 0.9, 1.0)
        },
        "fraction_quality_at_least": {
            "0.80": float(np.mean(quality >= 0.80)),
            "0.90": float(np.mean(quality >= 0.90)),
            "0.95": float(np.mean(quality >= 0.95)),
            "1.00": float(np.mean(quality >= 1.0 - 1e-6)),
        },
    }
    _write(out / "cloud_coverage.json", summary)
    _log(log, f"cloud coverage {summary['fraction_quality_at_least']}")
    return summary


def cloud_refit(project: Path, data_root: Path) -> dict:
    out = project / "outputs" / "revision3"
    log = out / "STATUS.txt"
    stored = np.load(out / "cloud_spectra.npz")
    data = assemble(project, data_root)
    if stored["spectra"].shape[0] != len(data["y"]):
        raise RuntimeError("cloud spectra are not aligned with the primary sample")
    oof, _result, labels = _load_oof(project)
    quality = np.asarray(stored["quality"], dtype=np.float64)
    spectra = np.asarray(stored["spectra"], dtype=np.float32)
    y = data["y"]
    tiles = data["tiles"]
    blocks = {}
    for threshold in (0.80, 0.90, 0.95, 1.0):
        keep = np.isfinite(quality) & (quality >= threshold - 1e-8) & np.isfinite(spectra).all(axis=1)
        pred_h = np.full(len(y), -1, dtype=np.int16)
        pred_m = np.full(len(y), -1, dtype=np.int16)
        for fold_id in range(5):
            train = keep & (data["fold"] != fold_id)
            test = keep & (data["fold"] == fold_id)
            observed = _observed_s2(data)
            selection = _select_map(spectra[train], observed[train], data["centres"], data["measured"])
            weights = _weights_for(np.asarray(selection["wavelengths"]), "s2a", data["measured"])
            simulated = apply_srf(np.nan_to_num(spectra, nan=0.0), weights).astype(np.float32)
            pred_h[test] = _fit_matrix(spectra[train], y[train], spectra[test], "hgb")
            pred_m[test] = _fit_matrix(simulated[train], y[train], simulated[test], "hgb")
            _log(log, f"cloud threshold {threshold:.2f} fold {fold_id}")
        valid = keep & (pred_h >= 0) & (pred_m >= 0)
        published = (oof["hsi"] >= 0) & (oof["sim_s2a"] >= 0) & keep
        refit = paired_delta_bootstrap(y[valid], pred_h[valid], pred_m[valid], tiles[valid], labels, N_BOOT, SEED)
        refit["n"] = int(valid.sum())
        refit["wilcoxon"] = tile_wilcoxon(y[valid], pred_h[valid], pred_m[valid], tiles[valid], labels)
        same_sample = paired_delta_bootstrap(
            y[published], oof["hsi"][published], oof["sim_s2a"][published], tiles[published], labels, N_BOOT, SEED
        )
        same_sample["n"] = int(published.sum())
        counts = {str(int(label)): int(np.sum(y[valid] == label)) for label in labels}
        blocks[f"{threshold:.2f}"] = {
            "refit_clear_pixels": refit,
            "published_predictions_on_same_segments": same_sample,
            "class_counts": counts,
            "n_segments": int(keep.sum()),
        }
    payload = {
        "rule": "A coarse pixel is clear when EnMAP_cloud is 0. H and M are means of the same clear pixels. Thresholds are diagnostic, and 0.90 is the recommended candidate.",
        "thresholds": blocks,
    }
    _write(out / "cloud_refit.json", payload)
    _log(log, "cloud refit stored")
    return payload


def fit_without_largest(project: Path, data_root: Path) -> dict:
    out = project / "outputs" / "revision3"
    log = out / "STATUS.txt"
    destination = out / "nofold3_predictions.npz"
    data = assemble(project, data_root)
    counts = {fold_id: int(np.sum(data["fold"] == fold_id)) for fold_id in range(5)}
    largest = max(counts, key=counts.get)
    _log(log, f"retraining without fold {largest} ({counts[largest]} segments)")
    keys = ("hsi", "sim", "s2", "s2_sim", "s2_hsi")
    if destination.exists():
        stored = np.load(destination)
        collected = {key: np.asarray(stored[key]) for key in keys}
    else:
        collected = {key: np.full(len(data["y"]), -1, dtype=np.int16) for key in keys}
        y = data["y"]
        for fold_id in range(5):
            if fold_id == largest:
                continue
            train = (data["fold"] != fold_id) & (data["fold"] != largest)
            test = data["fold"] == fold_id
            observed = _observed_s2(data)
            selection = _select_map(data["hsi"][train], observed[train], data["centres"], data["measured"])
            weights = _weights_for(np.asarray(selection["wavelengths"]), "s2a", data["measured"])
            sim = apply_srf(data["hsi"], weights).astype(np.float32)
            matrices = _core_matrices(data, sim)
            for key in keys:
                collected[key][test] = _fit_matrix(matrices[key][train], y[train], matrices[key][test], "hgb")
                _log(log, f"without largest fold {fold_id} {key}")
        np.savez_compressed(destination, **collected)
    _oof, _result, labels = _load_oof(project)
    valid = np.all([collected[key] >= 0 for key in keys], axis=0)
    y = data["y"]
    tiles = data["tiles"]
    payload = {
        "excluded_fold": int(largest),
        "excluded_segments": counts[largest],
        "n_scored": int(valid.sum()),
        "note": "Models for the remaining folds were trained without the largest acquisition block. This is not the evaluation-only drop.",
        "controlled": paired_delta_bootstrap(y[valid], collected["hsi"][valid], collected["sim"][valid], tiles[valid], labels, N_BOOT, SEED),
        "conditional": paired_delta_bootstrap(y[valid], collected["s2_hsi"][valid], collected["s2_sim"][valid], tiles[valid], labels, N_BOOT, SEED),
        "operational": paired_delta_bootstrap(y[valid], collected["s2_hsi"][valid], collected["s2"][valid], tiles[valid], labels, N_BOOT, SEED),
    }
    for key in ("controlled", "conditional", "operational"):
        payload[key]["n"] = int(valid.sum())
    _write(out / "without_largest.json", payload)
    _log(log, f"without largest controlled {payload['controlled']['estimate']}")
    return payload


def _holdout_gain(y, tiles, train, test, hsi, sim, labels, model_seed: int) -> dict:
    pred_h = _fit_seed(hsi[train], y[train], hsi[test], model_seed)
    pred_m = _fit_seed(sim[train], y[train], sim[test], model_seed)
    scored = np.flatnonzero(test)
    block = paired_delta_bootstrap(y[scored], pred_h, pred_m, tiles[scored], labels, N_BOOT, SEED)
    block["n"] = int(test.sum())
    block["n_tiles"] = int(len(np.unique(tiles[scored])))
    block["macro_f1_hsi"] = macro_f1(y[scored], pred_h, labels)
    block["macro_f1_sim"] = macro_f1(y[scored], pred_m, labels)
    return block


def invariance_rates(project: Path, data_root: Path) -> dict:
    """How many test labels move when a uniform 0.1 reflectance shift is applied."""
    out = project / "outputs" / "revision3"
    log = out / "STATUS.txt"
    path = out / "invariance.json"
    stored = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if stored.get("hsi_plus_0p1_changed_fraction") is not None:
        return stored
    data = assemble(project, data_root)
    oof = np.load(project / "outputs" / "revision" / "oof_predictions.npz")
    train = data["fold"] != 0
    test = data["fold"] == 0
    y = data["y"]
    observed = _observed_s2(data)
    selection = _select_map(data["hsi"][train], observed[train], data["centres"], data["measured"])
    weights = _weights_for(np.asarray(selection["wavelengths"]), "s2a", data["measured"])
    cases = {
        "hsi_plus_0p1": (data["hsi"] + np.float32(0.1), oof["hsi"][test], data["hsi"]),
    }
    shifted_s2 = np.array(data["s2"], copy=True)
    shifted_s2 -= np.float32(0.1)
    present = np.ones((len(y), data["s2"].shape[1]), dtype=bool)
    cases["s2_year_minus_0p1"] = (
        masked_series(shifted_s2, present),
        oof["s2_year"][test],
        masked_series(data["s2"], present),
    )
    known_shift = frames_available(data["s2_dates"], data["enmap_date"])
    cases["s2_known_minus_0p1"] = (
        masked_series(shifted_s2, known_shift),
        oof["s2_known"][test],
        masked_series(data["s2"], known_shift),
    )
    for name, (shifted, reference, _base) in cases.items():
        pred = _fit_matrix(shifted[train], y[train], shifted[test], "hgb")
        stored[name + "_changed_fraction"] = float(np.mean(pred != reference))
        stored[name + "_n_changed"] = int(np.sum(pred != reference))
        _log(log, f"invariance {name} changed {stored[name + '_changed_fraction']:.4f}")
    _write(path, stored)
    return stored


def protocol_ladder(project: Path, data_root: Path) -> dict:
    out = project / "outputs" / "revision3"
    log = out / "STATUS.txt"
    invariance_rates(project, data_root)
    _log(log, "protocol ladder loading the full segment cache")
    cache = np.load(data_root / "cache" / "parcels.npz", mmap_mode="r")
    window = np.asarray(cache["window"]).astype(str)
    primary, _kept = primary_mask(window)
    y = np.asarray(cache["level2"], dtype=np.int32)
    tiles = np.asarray(cache["tile"]).astype(str)
    hsi = np.asarray(cache["hsi_30"], dtype=np.float32)
    design = json.loads((project / "outputs" / "design_audit.json").read_text(encoding="utf-8"))
    assignment = design["tile_assignment"]
    train = np.isin(tiles, assignment["train"]) & (y > 0)
    test = np.isin(tiles, assignment["test"]) & (y > 0)
    centres, _fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(project / "resources" / "S2_SRF_v4.xlsx")
    maps = candidate_index_maps(centres, hsi.shape[1])
    wavelengths = centres[maps["drop_water_both"]]
    gaussian = _weights_for(wavelengths, "gaussian", measured)
    sim = apply_srf(hsi, gaussian).astype(np.float32)
    revision = json.loads((project / "outputs" / "revision" / "revision_results.json").read_text(encoding="utf-8"))
    labels = np.asarray(revision["protocol"]["well_supported"]["ids"], dtype=np.int32)
    common_test = test & primary
    ladder = {
        "A_overlap_tile_holdout_gaussian": _holdout_gain(y, tiles, train, test, hsi, sim, labels, SEED),
        "A_scored_on_nonoverlapping_test_segments": _holdout_gain(y, tiles, train, common_test, hsi, sim, labels, SEED),
        "B_nonoverlap_tile_holdout_gaussian": _holdout_gain(y, tiles, train & primary, common_test, hsi, sim, labels, SEED),
    }
    _log(log, f"ladder A {ladder['A_overlap_tile_holdout_gaussian']['estimate']} B {ladder['B_nonoverlap_tile_holdout_gaussian']['estimate']}")
    # The published first protocol used seed 0, sum-normalised Gaussians, and its own class list.
    v1_weights, _coverage = gaussian_srf(wavelengths)
    v1_sim = apply_srf(hsi, v1_weights).astype(np.float32)
    counts = {int(label): int(np.sum(y[train] == label)) for label in np.unique(y[train])}
    v1_labels = np.asarray(sorted(label for label, count in counts.items() if count >= MIN_TRAIN), dtype=np.int32)
    reproduction = _holdout_gain(y, tiles, train, test, hsi, v1_sim, v1_labels, model_seed=0)
    published = revision["summary"]["contrasts"]
    payload = {
        "fixed_rules": "A–D use the revision claim model, the 22 well-supported classes, and the interval-weighted Gaussian on the water-window map. A and B use the frozen five-tile holdout. C and D are the published acquisition-fold results.",
        "ladder": {
            "A": ladder["A_overlap_tile_holdout_gaussian"],
            "A_on_common_test_segments": ladder["A_scored_on_nonoverlapping_test_segments"],
            "B": ladder["B_nonoverlap_tile_holdout_gaussian"],
            "C_gaussian_acquisition_folds": published["controlled_gaussian"],
            "D_measured_s2a_acquisition_folds": published["controlled_s2a"],
        },
        "v1_reproduction_not_a_ladder_step": {
            "estimate": reproduction,
            "published_v1_estimate": 0.038945212129703644,
            "note": "Seed 0, sum-normalised Gaussian, and classes with at least 50 training segments. It is a recovery check, not a paired step of A–D.",
        },
    }
    _write(out / "protocol.json", payload)
    _log(log, f"v1 reproduction {reproduction['estimate']}")
    return payload
