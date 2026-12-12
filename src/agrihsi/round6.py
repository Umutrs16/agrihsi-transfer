"""Audits that need no refit.

The Czech grouping key is the LPIS land-user identifier (ID_UZ), not a parcel.
French class support is counted inside each outer training fold with the same
50-segment rule that the models used. The Sentinel-2A weight matrices are
written for both readings of the published band deletion.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from agrihsi.external_validation import EXCLUDED, MIN_PARCELS, _drop_exact_duplicates, _load_enmap
from agrihsi.metrics import macro_f1
from agrihsi.revision import MIN_TRAIN, _jsonable, _weights_for, load_measured_srf
from agrihsi.revision_design import SRF_COLUMNS
from agrihsi.round3 import bootstrap_stat
from agrihsi.round4 import _contrast, _load_oof
from agrihsi.round5 import ENGLISH, ONE_BASED, ZERO_BASED
from agrihsi.srf import load_enmap_nominal_bands

SHARED_CZECH = ("ozimé obiloviny", "trávy a pícniny", "kukuřice", "jarní obiloviny", "luskoviny", "brambory")


def _log(path: Path, message: str) -> None:
    line = time.strftime("%H:%M:%S") + " " + message
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def czech_identifiers() -> dict:
    spectra, users, labels, names, doy, area = _load_enmap()
    spectra = spectra / 10000.0
    keep = np.isfinite(spectra).all(axis=1) & (np.nanmax(spectra, axis=1) > 0) & (np.mean(spectra == 0, axis=1) < 0.8)
    spectra, users, labels, doy, area = spectra[keep], users[keep], labels[keep], doy[keep], area[keep]
    spectra, users, labels, names, doy, area = _drop_exact_duplicates(spectra, users, labels, names, doy, area)
    counts = {code: len(set(users[labels == code].tolist())) for code in names}
    eligible = [code for code, name in names.items() if name not in EXCLUDED and counts[code] >= MIN_PARCELS]
    mask = np.isin(labels, eligible)
    users, labels, doy, area = users[mask], labels[mask], doy[mask], area[mask]

    classes_of = defaultdict(set)
    dates_of = defaultdict(set)
    records = Counter()
    for user, label, day in zip(users.tolist(), labels.tolist(), doy.tolist()):
        classes_of[user].add(int(label))
        dates_of[user].add(int(day))
        records[user] += 1
    both = sorted(user for user, days in dates_of.items() if len(days) > 1)
    shared_codes = [code for code, name in names.items() if name in SHARED_CZECH]
    by_day = {}
    for day in (169, 211):
        chosen = np.isin(labels, shared_codes) & (doy == day)
        removed = chosen & np.isin(users, both)
        by_day[str(day)] = {
            "six_group_records": int(chosen.sum()),
            "records_of_users_on_both_dates": int(removed.sum()),
            "used_in_date_withheld_fit": int(chosen.sum() - removed.sum()),
        }
    per_class = []
    for code in sorted(eligible):
        chosen = labels == code
        per_class.append({
            "czech": names[code],
            "english": ENGLISH.get(names[code], names[code]),
            "records": int(chosen.sum()),
            "land_users": int(len(set(users[chosen].tolist()))),
        })
    distribution = Counter(len(value) for value in classes_of.values())
    values = np.asarray(list(records.values()), dtype=np.int64)
    return {
        "grouping_key": "ID_UZ, the LPIS land-user identifier; every record of one identifier is assigned to the same fold",
        "row_unit": "one crop record of a land-parcel part (DPB) with its area DPB_VYMERA; the release has no parcel identifier and no coordinates",
        "n_records": int(len(labels)),
        "n_land_users": int(len(classes_of)),
        "n_user_group_pairs": int(sum(len(value) for value in classes_of.values())),
        "n_users_with_several_groups": int(sum(1 for value in classes_of.values() if len(value) > 1)),
        "groups_per_user": {str(key): int(distribution[key]) for key in sorted(distribution)},
        "records_per_user": {
            "min": int(values.min()),
            "median": float(np.median(values)),
            "max": int(values.max()),
        },
        "users_on_both_dates": len(both),
        "date_withheld_reconciliation": by_day,
        "classes": per_class,
    }


def _support_tables(y: np.ndarray, folds: np.ndarray, labels: np.ndarray) -> tuple[list[dict], np.ndarray, np.ndarray]:
    claim = set(int(label) for label in labels)
    supported = np.zeros((5, int(y.max()) + 1), dtype=bool)
    rows = []
    for fold_id in range(5):
        train = folds != fold_id
        test = folds == fold_id
        values, counts = np.unique(y[train], return_counts=True)
        train_count = dict(zip(values.tolist(), counts.tolist()))
        for label in claim:
            supported[fold_id, label] = train_count.get(label, 0) >= MIN_TRAIN
        test_claim = test & np.isin(y, labels)
        present = sorted(set(int(value) for value in y[test_claim].tolist()))
        missing = [label for label in present if not supported[fold_id, label]]
        rows.append({
            "fold": fold_id,
            "n_train": int(train.sum()),
            "n_test": int(test.sum()),
            "n_test_claim": int(test_claim.sum()),
            "classes_below_rule_in_training": int(sum(1 for label in claim if not supported[fold_id, label])),
            "classes_present_in_test": len(present),
            "test_classes_absent_from_training": len(missing),
            "test_segments_in_absent_classes": int(np.isin(y[test_claim], missing).sum()),
        })
    kept = np.ones(len(y), dtype=bool)
    for index in np.flatnonzero(np.isin(y, labels)):
        if not supported[folds[index], y[index]]:
            kept[index] = False
    common = np.asarray(sorted(label for label in claim if supported[:, label].all()), dtype=np.int32)
    return rows, kept, common


def _interaction(y, h_a, m_a, h_b, m_b, tiles, labels) -> dict:
    def stat(index: np.ndarray) -> float:
        gain_a = macro_f1(y[index], h_a[index], labels) - macro_f1(y[index], m_a[index], labels)
        gain_b = macro_f1(y[index], h_b[index], labels) - macro_f1(y[index], m_b[index], labels)
        return float(gain_a - gain_b)

    block = bootstrap_stat(tiles, stat)
    block["n"] = int(len(y))
    return block


def french_support(project: Path, log: Path) -> dict:
    oof, _result, labels = _load_oof(project)
    y = np.asarray(oof["y"], dtype=np.int32)
    tiles = np.asarray(oof["tile"]).astype(str)
    folds = np.asarray(oof["fold"], dtype=np.int16)
    pca = np.load(project / "outputs" / "revision4" / "pca_predictions.npz")
    rows, kept, common = _support_tables(y, folds, labels)
    pairs = {
        "controlled": ("hsi", "sim_s2a"),
        "full_year_conditional": ("hsi_s2", "s2_sim"),
        "date_limited_conditional": ("hsi_known", "sim_known"),
        "full_year_total": ("hsi_s2", "s2_year"),
        "date_limited_total": ("hsi_known", "s2_known"),
        "full_year_pca40": ("pca:s2_pca40", "s2_sim"),
        "date_limited_pca40": ("pca:known_pca40", "sim_known"),
        "date_limited_pca40_minus_full_spectrum": ("pca:known_pca40", "hsi_known"),
    }

    def get(name: str) -> np.ndarray:
        if name.startswith("pca:"):
            return np.asarray(pca[name[4:]])
        return np.asarray(oof[name])

    common_mask = ~(np.isin(y, labels) & ~np.isin(y, common))
    variants = {
        "fold_supported": {"mask": kept, "labels": labels},
        "common_classes": {"mask": common_mask, "labels": common},
    }
    out = {}
    for variant, spec in variants.items():
        mask = spec["mask"]
        scored = spec["labels"]
        block = {"n_segments": int(mask.sum()), "n_classes": int(len(scored)), "contrasts": {}}
        for name, (left, right) in pairs.items():
            block["contrasts"][name] = _contrast(y[mask], get(left)[mask], get(right)[mask], tiles[mask], scored)
            _log(log, f"{variant} {name} {block['contrasts'][name]['estimate']:.5f}")
        block["contrasts"]["temporal_interaction"] = _interaction(
            y[mask], get("hsi_known")[mask], get("sim_known")[mask], get("hsi_s2")[mask], get("s2_sim")[mask], tiles[mask], scored,
        )
        block["contrasts"]["pca40_interaction"] = _interaction(
            y[mask], get("pca:known_pca40")[mask], get("sim_known")[mask], get("pca:s2_pca40")[mask], get("s2_sim")[mask], tiles[mask], scored,
        )
        out[variant] = block
    claim_test = np.isin(y, labels)
    coverage = [
        1.0 - row["test_classes_absent_from_training"] / row["classes_present_in_test"]
        for row in rows if row["classes_present_in_test"]
    ]
    return {
        "rule": f"A class enters a fold's model only with at least {MIN_TRAIN} training segments in that fold.",
        "folds": rows,
        "mean_class_coverage": float(np.mean(coverage)),
        "share_claim_segments_supported": float(kept[claim_test].mean()),
        "n_removed_fold_supported": int((~kept).sum()),
        "common_class_ids": common.tolist(),
        "n_common_classes": int(len(common)),
        "variants": out,
    }


def srf_matrices(project: Path, out: Path) -> dict:
    centres, fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(project / "resources" / "S2_SRF_v4.xlsx")
    readings = {
        "primary_zero_based_130_135": np.array([index for index in range(224) if index not in ZERO_BASED], dtype=int),
        "alternative_one_based_130_135": np.array([index for index in range(224) if index not in ONE_BASED], dtype=int),
    }
    weights = {}
    for name, kept in readings.items():
        matrix = _weights_for(centres[kept], "s2a", measured)
        weights[name] = matrix
        path = out / f"srf_weights_{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["stored_position", "mission_index_zero_based", "mission_band_one_based", "centre_nm"] + [band for band, _suffix in SRF_COLUMNS])
            for position, index in enumerate(kept.tolist()):
                writer.writerow([position, index, index + 1, f"{centres[index]:.3f}"] + [f"{value:.10g}" for value in matrix[:, position]])
    left, right = weights["primary_zero_based_130_135"], weights["alternative_one_based_130_135"]
    differing = [
        position for position in range(218)
        if readings["primary_zero_based_130_135"][position] != readings["alternative_one_based_130_135"][position]
    ]
    assignment = out / "enmap_wavelength_assignments.csv"
    with assignment.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mission_index_zero_based", "mission_band_one_based", "centre_nm", "fwhm_nm", "kept_primary", "kept_alternative"])
        for index in range(224):
            writer.writerow([
                index, index + 1, f"{centres[index]:.3f}", f"{fwhm[index]:.3f}",
                int(index in set(readings["primary_zero_based_130_135"].tolist())),
                int(index in set(readings["alternative_one_based_130_135"].tolist())),
            ])
    return {
        "shape": list(left.shape),
        "max_abs_difference": float(np.max(np.abs(left - right))),
        "differing_stored_positions": differing,
        "differing_centres_nm": {
            "primary": [float(centres[readings["primary_zero_based_130_135"][p]]) for p in differing],
            "alternative": [float(centres[readings["alternative_one_based_130_135"][p]]) for p in differing],
        },
        "weight_at_differing_positions": {
            "primary": float(np.abs(left[:, differing]).max()) if differing else 0.0,
            "alternative": float(np.abs(right[:, differing]).max()) if differing else 0.0,
        },
        "files": [f"srf_weights_{name}.csv" for name in readings] + ["enmap_wavelength_assignments.csv"],
    }


def figure_data(project: Path, data_root: Path, out: Path) -> dict:
    """Timing of Sentinel-2 frames relative to EnMAP, and one example window at several pixel sizes."""
    from agrihsi.cache import read_window
    from agrihsi.revision_design import frames_available
    from agrihsi.round3 import primary_mask
    from agrihsi.scale import block_mean

    cache = np.load(data_root / "cache" / "parcels.npz", mmap_mode="r")
    window = np.asarray(cache["window"]).astype(str)
    mask, _kept = primary_mask(window)
    meta = np.load(project / "outputs" / "revision" / "window_metadata.npz")
    date_of = {str(name): index for index, name in enumerate(meta["window"])}
    windows = window[mask]
    s2_dates = np.asarray(meta["s2_date"][[date_of[name] for name in windows]], dtype=np.int32)
    enmap_date = np.asarray(cache["date"][mask], dtype=np.int32)
    level2 = np.asarray(cache["level2"][mask], dtype=np.int32)
    oof = np.load(project / "outputs" / "revision" / "oof_predictions.npz")
    if not np.array_equal(level2, np.asarray(oof["y"])):
        raise RuntimeError("segment order differs from the saved predictions")
    enmap_month = (enmap_date // 100) % 100
    available = frames_available(s2_dates, enmap_date)
    completed = np.arange(1, 13)[None, :] < enmap_month[:, None]
    timing = {"months": list(range(1, 13)), "by_enmap_month": {}}
    for month in sorted(set(enmap_month.tolist())):
        chosen = enmap_month == month
        timing["by_enmap_month"][str(month)] = {
            "n_segments": int(chosen.sum()),
            "date_limited_share": available[chosen].mean(axis=0).tolist(),
            "completed_month_share": completed[chosen].mean(axis=0).tolist(),
        }
    same_month = available[np.arange(len(enmap_month)), enmap_month - 1]
    timing["same_month_after_enmap"] = float(1.0 - same_month.mean())
    timing["frames_date_limited"] = {str(k): int(v) for k, v in zip(*np.unique(available.sum(axis=1), return_counts=True))}
    timing["frames_completed"] = {str(k): int(v) for k, v in zip(*np.unique(completed.sum(axis=1), return_counts=True))}
    dates, counts = np.unique(enmap_date, return_counts=True)
    timing["enmap_dates"] = [{"date": int(d), "n_segments": int(c)} for d, c in zip(dates, counts)]

    unique_windows, inverse = np.unique(windows, return_inverse=True)
    n_classes = np.zeros(len(unique_windows), dtype=np.int32)
    n_segments = np.bincount(inverse)
    for index in range(len(unique_windows)):
        n_classes[index] = len(np.unique(level2[inverse == index]))
    order = np.lexsort((-n_segments, -n_classes))
    chosen_window = str(unique_windows[order[0]])
    cube = read_window(data_root / "h5" / "h5_data" / f"{chosen_window}.h5")
    centres, _fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    kept = np.array([index for index in range(224) if index not in ZERO_BASED], dtype=int)
    wavelengths = centres[kept]
    bands = [int(np.argmin(np.abs(wavelengths - target))) for target in (860.0, 650.0, 560.0)]
    payload = {"label2": np.asarray(cube["label"][1], dtype=np.int16)}
    for metres, factor in ((30, 1), (60, 2), (120, 4), (240, 8)):
        pooled = block_mean(cube["enmap"][bands], factor)
        payload[f"false_colour_{metres}"] = np.moveaxis(pooled, 0, -1).astype(np.float32)
    np.savez_compressed(out / "figure_window.npz", **payload)
    return {
        "timing": timing,
        "window": {
            "name": chosen_window,
            "n_segments": int(n_segments[order[0]]),
            "n_level2_classes": int(n_classes[order[0]]),
            "bands_nm": [float(wavelengths[index]) for index in bands],
        },
    }


def run(project: Path, data_root: Path | None = None) -> dict:
    out = project / "outputs" / "revision6"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "STATUS.txt"
    payload = {"czech_identifiers": czech_identifiers()}
    _log(log, f"czech users {payload['czech_identifiers']['n_land_users']}")
    payload["srf"] = srf_matrices(project, out)
    _log(log, f"srf max difference {payload['srf']['max_abs_difference']}")
    payload["french_support"] = french_support(project, log)
    if data_root is not None:
        payload["figure_data"] = figure_data(project, data_root, out)
        _log(log, f"figure window {payload['figure_data']['window']['name']}")
    _write(out / "round6.json", payload)
    _log(log, "round 6 audits stored")
    return payload


if __name__ == "__main__":
    from agrihsi.round5 import DATA

    run(Path(__file__).resolve().parents[2], DATA)
