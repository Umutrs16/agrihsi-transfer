"""Checks that reuse saved predictions wherever the features do not change.

The published H2Crop deletion is bands 130–135 on the 224-band mission grid.
Read as 1-based mission numbers, those are zero-based indices 129–134.
Read as zero-based indices, they are 130–135, which is compared with the maps
already fit. Full spectra and principal components are not refit.
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from agrihsi.external_validation import _drop_exact_duplicates, _load_enmap
from agrihsi.metrics import macro_f1
from agrihsi.revision import _fit_matrix, _jsonable, _select_map, _weights_for
from agrihsi.revision_design import frames_available, masked_series, spectral_agreement
from agrihsi.round3 import assemble, bootstrap_stat
from agrihsi.round4 import _contrast, _gain_difference, _load_oof
from agrihsi.srf import apply_srf, candidate_index_maps, load_enmap_nominal_bands

DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))
ONE_BASED = (129, 130, 131, 132, 133, 134)
ZERO_BASED = (130, 131, 132, 133, 134, 135)
ENGLISH = {
    "ozimé obiloviny": "Winter cereals",
    "trávy a pícniny": "Grasses and forage",
    "slunečnice (vč. topinamburu)": "Sunflower, including Jerusalem artichoke",
    "kukuřice": "Maize",
    "jarní obiloviny": "Spring cereals",
    "ozimá řepka (vč. řepice)": "Winter rapeseed, including turnip rape",
    "luskoviny": "Legumes",
    "zelenina": "Vegetables",
    "brambory": "Potatoes",
    "řepa": "Beet",
    "nevyhodnoceno": "Not evaluated",
}


def _log(path: Path, message: str) -> None:
    line = time.strftime("%H:%M:%S") + " " + message
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")


def _dropped(kept: np.ndarray) -> tuple[int, ...]:
    present = set(int(value) for value in np.asarray(kept).tolist())
    return tuple(index for index in range(224) if index not in present)


def wavelength_audit(project: Path) -> dict:
    centres, _fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    maps = candidate_index_maps(centres, 218)
    described = {}
    by_drop: dict[tuple[int, ...], list[str]] = defaultdict(list)
    for name, kept in maps.items():
        drop = _dropped(kept)
        by_drop[drop].append(name)
        described[name] = {
            "zero_based_indices": list(drop),
            "one_based_band_numbers": [index + 1 for index in drop],
            "centre_nm": [float(centres[index]) for index in drop],
        }
    def describe(drop: tuple[int, ...]) -> dict:
        match = by_drop.get(drop, [])
        return {
            "zero_based_indices": list(drop),
            "one_based_band_numbers": [index + 1 for index in drop],
            "centre_nm": [float(centres[index]) for index in drop],
            "matches_existing_map": match,
        }
    distinct = [{"indices": list(drop), "names": names} for drop, names in by_drop.items()]
    payload = {
        "nominal_file": "resources/enmap_l2a_nominal_bands.csv",
        "n_named_maps": len(maps),
        "n_distinct_deletions": len(by_drop),
        "identical_names": [names for names in by_drop.values() if len(names) > 1],
        "maps": described,
        "published_one_based_130_135": describe(ONE_BASED),
        "published_read_as_zero_based_130_135": describe(ZERO_BASED),
        "printed_lower_bound_nm": 1130.86,
        "band_130_centre_nm": float(centres[129]),
        "note": (
            "Li et al. name bands 130–135 and print 1130.86–1390.48 nm. "
            "On this nominal table, 1-based band 130 is centred at 1330.86 nm and 1-based band 135 at 1390.48 nm. "
            "The printed lower bound does not match band 130. The upper bound matches 1-based band 135."
        ),
    }
    return payload


def _leave_one_group(y, left, right, tiles, folds, labels) -> list[dict]:
    rows = []
    for fold_id in range(5):
        keep = folds != fold_id
        block = bootstrap_stat(tiles[keep], lambda index, mask=keep: (
            macro_f1(y[mask][index], left[mask][index], labels) - macro_f1(y[mask][index], right[mask][index], labels)
        ))
        block["excluded_fold"] = int(fold_id)
        block["n"] = int(keep.sum())
        rows.append(block)
    return rows


def prediction_only(project: Path) -> dict:
    oof, _result, labels = _load_oof(project)
    y = np.asarray(oof["y"], dtype=np.int32)
    tiles = np.asarray(oof["tile"]).astype(str)
    folds = np.asarray(oof["fold"], dtype=np.int16)
    pca = np.load(project / "outputs" / "revision4" / "pca_predictions.npz")
    round3 = np.load(project / "outputs" / "revision3" / "round3_predictions.npz")
    limited_vs_full = _gain_difference(
        y, pca["known_pca40"], oof["sim_known"], pca["s2_pca40"], oof["s2_sim"], tiles, labels,
    )
    representation_limited = _contrast(y, pca["known_pca40"], oof["hsi_known"], tiles, labels)
    contrasts = {
        "controlled": (oof["hsi"], oof["sim_s2a"]),
        "full_year_conditional": (oof["hsi_s2"], oof["s2_sim"]),
        "date_limited_conditional": (oof["hsi_known"], oof["sim_known"]),
        "full_year_pca40": (pca["s2_pca40"], oof["s2_sim"]),
        "temporal_interaction": None,
    }
    influence = {}
    for name, pair in contrasts.items():
        if pair is None:
            continue
        influence[name] = _leave_one_group(y, np.asarray(pair[0]), np.asarray(pair[1]), tiles, folds, labels)
    influence["pca40_limited_minus_annual"] = _leave_one_group_gain(
        y, pca["known_pca40"], oof["sim_known"], pca["s2_pca40"], oof["s2_sim"], tiles, folds, labels,
    )
    zero_name = None
    audit = wavelength_audit(project)
    matches = audit["published_read_as_zero_based_130_135"]["matches_existing_map"]
    zero_based = {}
    if matches:
        zero_name = matches[0]
        zero_based = {
            "map_name": zero_name,
            "controlled": _from_models(project, zero_name, "controlled"),
            "conditional": _from_models(project, zero_name, "conditional"),
            "date_limited_conditional": _from_models(project, zero_name, "date_limited_conditional"),
            "full_year_pca40": _contrast(y, pca["s2_pca40"], round3[f"map_{zero_name}_s2sim"], tiles, labels),
            "date_limited_pca40": _contrast(y, pca["known_pca40"], round3[f"map_{zero_name}_known"], tiles, labels),
        }
    return {
        "pca40_limited_minus_annual": limited_vs_full,
        "date_limited_pca40_minus_full_spectrum": representation_limited,
        "leave_one_acquisition_group": influence,
        "zero_based_published_reading": zero_based,
    }


def _leave_one_group_gain(y, h_a, m_a, h_b, m_b, tiles, folds, labels) -> list[dict]:
    rows = []
    h_a, m_a, h_b, m_b = map(np.asarray, (h_a, m_a, h_b, m_b))
    for fold_id in range(5):
        keep = folds != fold_id

        def stat(index, mask=keep):
            gain_a = macro_f1(y[mask][index], h_a[mask][index], labels) - macro_f1(y[mask][index], m_a[mask][index], labels)
            gain_b = macro_f1(y[mask][index], h_b[mask][index], labels) - macro_f1(y[mask][index], m_b[mask][index], labels)
            return float(gain_a - gain_b)

        block = bootstrap_stat(tiles[keep], stat)
        block["excluded_fold"] = int(fold_id)
        block["n"] = int(keep.sum())
        rows.append(block)
    return rows


def _from_models(project: Path, map_name: str, key: str) -> dict:
    payload = json.loads((project / "outputs" / "revision3" / "models.json").read_text(encoding="utf-8"))
    return payload["wavelength_maps"][map_name][key]


def _stack(project: Path, key: str) -> np.ndarray:
    oof = np.load(project / "outputs" / "revision" / "oof_predictions.npz")
    folds = np.asarray(oof["fold"], dtype=np.int16)
    out = np.full(len(folds), -1, dtype=np.int16)
    for fold_id in range(5):
        stored = np.load(project / "outputs" / "revision5" / "folds" / f"fold_{fold_id}.npz")
        out[folds == fold_id] = stored[key]
    return out


def refit(project: Path, data_root: Path, log: Path) -> dict:
    destination = project / "outputs" / "revision5" / "folds"
    destination.mkdir(parents=True, exist_ok=True)
    if not all((destination / f"fold_{fold_id}.npz").is_file() for fold_id in range(5)):
        _log(log, "loading primary arrays for the published deletion and the five-fold shift")
        data = assemble(project, data_root)
        oof = np.load(project / "outputs" / "revision" / "oof_predictions.npz")
        if not np.array_equal(data["y"], np.asarray(oof["y"])):
            raise RuntimeError("assembled labels do not match the saved predictions")
        centres = data["centres"]
        kept = np.array([index for index in range(224) if index not in ONE_BASED], dtype=int)
        if kept.size != data["hsi"].shape[1]:
            raise RuntimeError("published deletion does not leave 218 bands")
        published_weights = _weights_for(centres[kept], "s2a", data["measured"])
        published_sim = apply_srf(data["hsi"], published_weights).astype(np.float32)
        observed = _observed_s2_local(data)
        agreement = spectral_agreement(published_sim, observed)
        full = masked_series(data["s2"], np.ones((len(data["y"]), data["s2"].shape[1]), dtype=bool))
        known = masked_series(data["s2"], frames_available(data["s2_dates"], data["enmap_date"]))
        hsi_shift = data["hsi"] + np.float32(0.1)
        for fold_id in range(5):
            path = destination / f"fold_{fold_id}.npz"
            if path.is_file():
                _log(log, f"fold {fold_id} checkpoint present")
                continue
            train = data["fold"] != fold_id
            test = data["fold"] == fold_id
            y = data["y"]
            started = time.time()
            selection = _select_map(data["hsi"][train], observed[train], centres, data["measured"])
            shift_weights = _weights_for(np.asarray(selection["wavelengths"]), "s2a", data["measured"])
            sim_shift = apply_srf(hsi_shift, shift_weights).astype(np.float32)
            arrays = {
                "pub_sim": _fit_matrix(published_sim[train], y[train], published_sim[test], "hgb"),
                "pub_s2sim": _fit_matrix(_join(full, published_sim)[train], y[train], _join(full, published_sim)[test], "hgb"),
                "pub_known": _fit_matrix(_join(known, published_sim)[train], y[train], _join(known, published_sim)[test], "hgb"),
                "shift_h": _fit_matrix(hsi_shift[train], y[train], hsi_shift[test], "hgb"),
                "shift_m": _fit_matrix(sim_shift[train], y[train], sim_shift[test], "hgb"),
                "shift_th": _fit_matrix(_join(full, hsi_shift)[train], y[train], _join(full, hsi_shift)[test], "hgb"),
                "shift_tm": _fit_matrix(_join(full, sim_shift)[train], y[train], _join(full, sim_shift)[test], "hgb"),
                "shift_lh": _fit_matrix(_join(known, hsi_shift)[train], y[train], _join(known, hsi_shift)[test], "hgb"),
                "shift_lm": _fit_matrix(_join(known, sim_shift)[train], y[train], _join(known, sim_shift)[test], "hgb"),
            }
            np.savez_compressed(path, **arrays)
            _log(log, f"fold {fold_id} stored {time.time() - started:.0f}s map {selection['chosen_map']}")
        _write(project / "outputs" / "revision5" / "published_agreement.json", {"stored": agreement, "n_bands_kept": int(kept.size)})
    oof, _result, labels = _load_oof(project)
    y = np.asarray(oof["y"], dtype=np.int32)
    tiles = np.asarray(oof["tile"]).astype(str)
    pca = np.load(project / "outputs" / "revision4" / "pca_predictions.npz")
    published = {
        "definition": (
            "1-based mission bands 130–135, zero-based indices 129–134, centres 1330.86–1390.48 nm. "
            "Only the simulated Sentinel-2A arm was refit. Full EnMAP and principal-component predictions are the saved ones."
        ),
        "controlled": _contrast(y, oof["hsi"], _stack(project, "pub_sim"), tiles, labels),
        "conditional": _contrast(y, oof["hsi_s2"], _stack(project, "pub_s2sim"), tiles, labels),
        "date_limited_conditional": _contrast(y, oof["hsi_known"], _stack(project, "pub_known"), tiles, labels),
        "full_year_pca40": _contrast(y, pca["s2_pca40"], _stack(project, "pub_s2sim"), tiles, labels),
        "date_limited_pca40": _contrast(y, pca["known_pca40"], _stack(project, "pub_known"), tiles, labels),
    }
    shifted = {
        "definition": (
            "EnMAP reflectance increased by 0.1 and the Sentinel-2A simulation rebuilt from that cube. "
            "The Sentinel-2 time series is not shifted. The primary wavelength map is reselected inside each training fold, as in the main fit. "
            "This shift is not adopted."
        ),
        "controlled": _contrast(y, _stack(project, "shift_h"), _stack(project, "shift_m"), tiles, labels),
        "conditional": _contrast(y, _stack(project, "shift_th"), _stack(project, "shift_tm"), tiles, labels),
        "date_limited_conditional": _contrast(y, _stack(project, "shift_lh"), _stack(project, "shift_lm"), tiles, labels),
    }
    shifted["controlled_minus_unshifted"] = _gain_difference(
        y, _stack(project, "shift_h"), _stack(project, "shift_m"), oof["hsi"], oof["sim_s2a"], tiles, labels,
    )
    shifted["conditional_minus_unshifted"] = _gain_difference(
        y, _stack(project, "shift_th"), _stack(project, "shift_tm"), oof["hsi_s2"], oof["s2_sim"], tiles, labels,
    )
    shifted["date_limited_minus_unshifted"] = _gain_difference(
        y, _stack(project, "shift_lh"), _stack(project, "shift_lm"), oof["hsi_known"], oof["sim_known"], tiles, labels,
    )
    return {"published_one_based": published, "shift_five_fold": shifted}


def _observed_s2_local(data: dict) -> np.ndarray:
    frame = np.clip(data["months"] - 1, 0, data["s2"].shape[1] - 1)
    return data["s2"][np.arange(len(frame)), frame, :]


def _join(series: np.ndarray, spectra: np.ndarray) -> np.ndarray:
    return np.concatenate([series, spectra], axis=1)


def czech_table(project: Path) -> dict:
    spectra, parcels, labels, names, doy, _area = _load_enmap()
    spectra = spectra / 10000.0
    keep = np.isfinite(spectra).all(axis=1) & (np.nanmax(spectra, axis=1) > 0) & (np.mean(spectra == 0, axis=1) < 0.8)
    spectra, parcels, labels, names, doy, _area = (
        spectra[keep], parcels[keep], labels[keep], names, doy[keep], _area[keep],
    )
    spectra, parcels, labels, names, doy, _area = _drop_exact_duplicates(spectra, parcels, labels, names, doy, _area)
    parcel_counts = {code: len(set(parcels[labels == code].tolist())) for code in names}
    eligible = sorted(code for code, name in names.items() if name not in {"nevyhodnoceno"} and parcel_counts[code] >= 50)
    rows = []
    for position, code in enumerate(eligible):
        mask = labels == code
        day_169 = mask & (doy == 169)
        day_211 = mask & (doy == 211)
        rows.append({
            "position": position,
            "czech": names[code],
            "english": ENGLISH.get(names[code], names[code]),
            "n_spectra": int(mask.sum()),
            "n_blocks": int(parcel_counts[code]),
            "n_spectra_doy169": int(day_169.sum()),
            "n_blocks_doy169": len(set(parcels[day_169].tolist())),
            "n_spectra_doy211": int(day_211.sum()),
            "n_blocks_doy211": len(set(parcels[day_211].tolist())),
        })
    shared = [row for row in rows if row["n_blocks_doy169"] >= 20 and row["n_blocks_doy211"] >= 20]
    external = json.loads((project / "outputs" / "external" / "external_validation.json").read_text(encoding="utf-8"))
    directions = external["enmap"]["date_transfer"]["directions"]
    return {
        "doi": "10.5281/zenodo.14160887",
        "file": "03_Plodiny2023_2024_EnMAP.csv",
        "version": "v1",
        "year": 2024,
        "doy": {"169": "2024-06-17", "211": "2024-07-29"},
        "n_bands": 224,
        "wavelength_match": "nominal EnMAP L2A centres, maximum absolute difference 0 nm",
        "classes": rows,
        "shared_date_classes": shared,
        "shared_rule": "A SAMAS group is shared when both acquisition days contain at least 20 block identifiers. Both directions use that same set, and groups outside it are removed from training and testing.",
        "date_transfer_absolute": [
            {
                "train_doy": item["train_doy"],
                "test_doy": item["test_doy"],
                "macro_f1_h": item["controlled_s2a"]["macro_f1_h"],
                "macro_f1_m": item["controlled_s2a"]["macro_f1_m"],
                "estimate": item["controlled_s2a"]["estimate"],
                "ci95": item["controlled_s2a"]["ci95"],
                "n": item["controlled_s2a"]["n"],
                "n_groups": item["controlled_s2a"]["n_groups"],
                "classes": item["classes"],
            }
            for item in directions
        ],
        "block_grouped": {
            "macro_f1_h": external["enmap"]["absolute_macro_f1"]["enmap"],
            "macro_f1_m": external["enmap"]["absolute_macro_f1"]["simulated_s2a"],
            "estimate": external["enmap"]["controlled_s2a"]["estimate"],
            "ci95": external["enmap"]["controlled_s2a"]["ci95"],
            "n": external["enmap"]["n"],
            "n_blocks": external["enmap"]["n_blocks"],
        },
    }


def run(project: Path, data_root: Path = DATA) -> dict:
    out = project / "outputs" / "revision5"
    out.mkdir(parents=True, exist_ok=True)
    log = out / "STATUS.txt"
    payload = {
        "wavelengths": wavelength_audit(project),
        "from_saved_predictions": prediction_only(project),
        "czech": czech_table(project),
    }
    _write(out / "round5_partial.json", payload)
    _log(log, "saved-prediction contrasts and the Czech class table are stored")
    fitted = refit(project, data_root, log)
    payload.update(fitted)
    _write(out / "round5.json", payload)
    published = payload["published_one_based"]["controlled"]
    _log(log, f"published controlled {published['estimate']:.5f} ci {published['ci95'][0]:.5f} {published['ci95'][1]:.5f}")
    shift = payload["shift_five_fold"]["controlled"]
    _log(log, f"shift controlled {shift['estimate']:.5f} ci {shift['ci95'][0]:.5f} {shift['ci95'][1]:.5f}")
    return payload
