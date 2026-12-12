"""Export out-of-fold predictions and analysis metadata from stored results.

Protocols A and B of the common test set and the Czech replication stored only their scores, so their predictions are
recomputed with the same functions and seeds and written only when every macro-F1 equals the stored value.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from agrihsi.labels import LEVEL1_NAMES, LEVEL2_NAMES, LEVEL3_NAMES
from agrihsi.metrics import macro_f1
from agrihsi.round5 import DATA, ENGLISH
from agrihsi.srf import ASSIGNMENT_CODES

TOLERANCE = 1e-12
CZECH_DATES = {169: "2024-06-17", 211: "2024-07-29"}


class Stored:
    """Values needed to check exported predictions against the stored scores."""

    def __init__(self, project: Path):
        out = project / "outputs"
        result = json.loads((out / "revision" / "revision_results.json").read_text(encoding="utf-8"))
        models = json.loads((out / "revision3" / "models.json").read_text(encoding="utf-8"))
        round5 = json.loads((out / "revision5" / "round5.json").read_text(encoding="utf-8"))
        external = json.loads((out / "external" / "external_validation.json").read_text(encoding="utf-8"))
        self.protocol = result["protocol"]
        self.summary = result["summary"]
        self.absolute = {key: value["well_supported"] for key, value in self.summary["absolute"].items()}
        self.common = json.loads((out / "revision4" / "protocol_common.json").read_text(encoding="utf-8"))
        self.round5 = round5
        enmap = external["enmap"]
        self.cz = enmap
        self.cz_dirs = {row["train_doy"]: row for row in enmap["date_transfer"]["directions"]}
        self.distinct = _distinct(round5, models["wavelength_maps"])


def _distinct(round5: dict, maps: dict) -> list[dict]:
    rows = []
    seen = {}
    named = round5["wavelengths"]["maps"]
    for code, key, label in ASSIGNMENT_CODES:
        indices = tuple(named[key]["zero_based_indices"])
        same = seen.get(indices)
        rows.append({"code": code, "key": key, "label": label, "indices": list(indices), "same_as": same,
                     "contrasts": maps[key]})
        seen.setdefault(indices, code)
    one = round5["wavelengths"]["published_one_based_130_135"]
    rows.append({"code": "W8", "key": "published_one_based",
                 "label": "One-based reading of bands 130-135",
                 "indices": one["zero_based_indices"], "same_as": None, "contrasts": {}})
    return rows


def _write_csv(path: Path, header: list[str], rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


def _frame_out(frame, folder: Path, stem: str) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / f"{stem}.parquet", index=False)
    frame.to_csv(folder / f"{stem}.csv", index=False, encoding="utf-8")
    return {"rows": int(len(frame)), "columns": int(frame.shape[1])}


def _check(name: str, value: float, stored: float) -> None:
    if abs(value - stored) > TOLERANCE:
        raise RuntimeError(f"{name}: recomputed macro-F1 {value!r} differs from the stored {stored!r}")


# Predictions ---------------------------------------------------------------------------------------------------------

def french_columns() -> list[tuple[str, str, str, str]]:
    """(column, source file, stored key, description) of every French prediction column."""
    cols = [
        ("pred_H", "oof", "hsi", "Full EnMAP spectrum H, 218 stored bands"),
        ("pred_M_S2A", "oof", "sim_s2a", "Sentinel-2 bands simulated from H with the measured Sentinel-2A response, M"),
        ("pred_M_S2B", "oof", "sim_s2b", "Simulation with the measured Sentinel-2B response"),
        ("pred_M_Gaussian", "oof", "sim_gaussian", "Simulation with Gaussian responses"),
        ("pred_H_without_water_regions", "oof", "hsi_no_water", "H without bands at 1340-1460 nm and 1790-1960 nm"),
        ("pred_Tannual", "oof", "s2_year", "Annual Sentinel-2 series T^annual (twelve monthly composites)"),
        ("pred_Tannual_plus_M", "oof", "s2_sim", "T^annual + M"),
        ("pred_Tannual_plus_H", "oof", "hsi_s2", "T^annual + H"),
        ("pred_Tlim", "oof", "s2_known", "Date-limited series T^lim (composites dated on or before the EnMAP date)"),
        ("pred_Tlim_plus_M", "oof", "sim_known", "T^lim + M"),
        ("pred_Tlim_plus_H", "oof", "hsi_known", "T^lim + H"),
        ("pred_Tcomp", "r3", "s2_prev", "Completed-month series T^comp (months completed before the EnMAP month)"),
        ("pred_Tcomp_plus_M", "r3", "sim_prev", "T^comp + M"),
        ("pred_Tcomp_plus_H", "r3", "hsi_prev", "T^comp + H"),
    ]
    for month in (3, 6, 8, 10, 12):
        cols += [(f"pred_T{month:02d}", "oof", f"s2_m{month}", f"Retrospective series T_m ending in month {month}"),
                 (f"pred_T{month:02d}_plus_M", "r3", f"sim_m{month}", f"T_m + M, series ending in month {month}"),
                 (f"pred_T{month:02d}_plus_H", "oof", f"hsi_m{month}", f"T_m + H, series ending in month {month}")]
    cols += [
        ("pred_L", "oof", "prior", "Previous-year level-2 label L (indicator variables)"),
        ("pred_L_plus_H", "oof", "prior_hsi", "L + H"),
        ("pred_L_plus_Tannual", "oof", "prior_s2", "L + T^annual"),
        ("pred_L_plus_Tannual_plus_M", "r3", "prior_tm", "L + T^annual + M"),
        ("pred_L_plus_Tannual_plus_H", "oof", "prior_all", "L + T^annual + H"),
        ("pred_L_plus_Tannual_plus_P40", "pca", "prior_pca40", "L + T^annual + P_40(H)"),
        ("pred_L_plus_Tlim_plus_M", "r3", "prior_known_m", "L + T^lim + M"),
        ("pred_L_plus_Tlim_plus_H", "r3", "prior_known_h", "L + T^lim + H"),
    ]
    cols += [(f"pred_P{k}", "oof", f"pca_{k}", f"First {k} principal components of H, P_{k}(H), fitted in the training "
              "fold") for k in (10, 20, 40)]
    cols += [(f"pred_bins{k}", "oof", f"bins_{k}", f"H averaged over {k} contiguous groups of stored bands")
             for k in (10, 20, 40, 80, 120)]
    cols += [(f"pred_select{k}", "oof", f"select_{k}", f"{k} bands of H with the largest ANOVA F statistic in the "
              "training fold") for k in (10, 20, 40)]
    cols += [
        ("pred_Tannual_plus_P10", "pca", "s2_pca10", "T^annual + P_10(H)"),
        ("pred_Tannual_plus_P40", "pca", "s2_pca40", "T^annual + P_40(H)"),
        ("pred_Tannual_plus_Pk", "pca", "s2_pca_selected", "T^annual + P_k(H), k chosen from 10, 20 and 40 in each "
                                                           "training fold"),
        ("pred_Tlim_plus_P40", "pca", "known_pca40", "T^lim + P_40(H)"),
    ]
    for metres in (60, 120, 240):
        cols += [(f"pred_H_{metres}m", "oof", f"hsi_{metres}", f"H aggregated to {metres} m pixels"),
                 (f"pred_M_{metres}m", "oof", f"sim_{metres}", f"M aggregated to {metres} m pixels")]
    cols += [
        ("pred_level3_H", "oof", "level3_hsi", "Level-3 model with H (level-3 identifiers)"),
        ("pred_level3_M", "oof", "level3_sim", "Level-3 model with M (level-3 identifiers)"),
        ("pred_RF_H", "oof", "rf_hsi", "Random forest, H"),
        ("pred_RF_M", "oof", "rf_sim", "Random forest, M"),
        ("pred_LR_H", "oof", "logistic_hsi", "Multinomial logistic regression, H"),
        ("pred_LR_M", "oof", "logistic_sim", "Multinomial logistic regression, M"),
    ]
    inputs = (("hsi", "H"), ("sim", "M"), ("s2", "Tannual"), ("s2_sim", "Tannual_plus_M"), ("s2_hsi", "Tannual_plus_H"),
              ("known_sim", "Tlim_plus_M"), ("known_hsi", "Tlim_plus_H"))
    for prefix, short, label in (("tuned", "HGBES", "Gradient boosting with early stopping"),
                                 ("cat", "CatBoost", "CatBoost with early stopping")):
        cols += [(f"pred_{short}_{name}", "r3", f"{prefix}_{key}", f"{label}; input {name.replace('_plus_', ' + ')}")
                 for key, name in inputs]
    maps = (("W2", "drop_water_1400"), ("W3", "drop_water_1900"), ("W4", "drop_overlap_alternate"),
            ("W5", "drop_ends"), ("W6", "drop_last"), ("W7", "drop_first"))
    for code, key in maps:
        cols += [(f"pred_M_{code}", "r3", f"map_{key}_sim", f"M under wavelength assignment {code}"),
                 (f"pred_Tannual_plus_M_{code}", "r3", f"map_{key}_s2sim", f"T^annual + M under {code}"),
                 (f"pred_Tlim_plus_M_{code}", "r3", f"map_{key}_known", f"T^lim + M under {code}")]
    cols += [
        ("pred_M_W8", "r5", "pub_sim", "M under wavelength assignment W8 (one-based reading of bands 130-135)"),
        ("pred_Tannual_plus_M_W8", "r5", "pub_s2sim", "T^annual + M under W8"),
        ("pred_Tlim_plus_M_W8", "r5", "pub_known", "T^lim + M under W8"),
        ("pred_H_shift", "r5", "shift_h", "H with 0.1 added to every band (diagnostic)"),
        ("pred_M_shift", "r5", "shift_m", "M simulated from the shifted H"),
        ("pred_Tannual_plus_H_shift", "r5", "shift_th", "T^annual + shifted H"),
        ("pred_Tannual_plus_M_shift", "r5", "shift_tm", "T^annual + M of the shifted H"),
        ("pred_Tlim_plus_H_shift", "r5", "shift_lh", "T^lim + shifted H"),
        ("pred_Tlim_plus_M_shift", "r5", "shift_lm", "T^lim + M of the shifted H"),
        ("pred_H_without_group3", "nofold3", "hsi", "H, models trained without acquisition group 3 (-1 in group 3)"),
        ("pred_M_without_group3", "nofold3", "sim", "M, models trained without group 3"),
        ("pred_Tannual_without_group3", "nofold3", "s2", "T^annual, models trained without group 3"),
        ("pred_Tannual_plus_M_without_group3", "nofold3", "s2_sim", "T^annual + M, models trained without group 3"),
        ("pred_Tannual_plus_H_without_group3", "nofold3", "s2_hsi", "T^annual + H, models trained without group 3"),
    ]
    return cols


FRENCH_META = (
    ("segment", "Row of the segment in the evaluated set (identical in every French prediction file)"),
    ("window", "H2Crop window identifier (EnMAP acquisition, MGRS tile and window offset)"),
    ("enmap_date", "EnMAP acquisition date (YYYYMMDD)"),
    ("tile", "Sentinel-2 MGRS tile"),
    ("acquisition_group", "Acquisition-linked group, which is the outer fold (0-4)"),
    ("enmap_year", "Year of the EnMAP acquisition"),
    ("enmap_month", "Month of the EnMAP acquisition"),
    ("area_10m_pixels", "Segment area in 10 m label pixels"),
    ("purity_30m", "Area-weighted share of the segment class in the 30 m EnMAP pixels"),
    ("label_level2", "Reference level-2 class identifier (metadata/class_dictionary.csv)"),
    ("label_level3", "Reference level-3 class identifier"),
    ("previous_year_label_level2", "Level-2 label of the previous year, the input L"),
    ("primary_class", "1 for the 22 primary level-2 classes over which macro-F1 is computed"),
)


def _stack_folds(project: Path, key: str, folds: np.ndarray) -> np.ndarray:
    out = np.full(len(folds), -1, dtype=np.int16)
    for fold in range(5):
        stored = np.load(project / "outputs" / "revision5" / "folds" / f"fold_{fold}.npz")
        out[folds == fold] = stored[key]
    return out


def _cache_columns(data_root: Path, y: np.ndarray) -> dict:
    path = data_root / "cache" / "parcels.npz"
    if not path.is_file():
        return {}
    from agrihsi.round3 import primary_mask

    cache = np.load(path, mmap_mode="r")
    window = np.asarray(cache["window"]).astype(str)
    mask, _kept = primary_mask(window)
    if not np.array_equal(np.asarray(cache["level2"][mask], dtype=np.int32), y):
        raise RuntimeError("the primary cache index does not match the stored predictions")
    return {"window": window[mask], "enmap_date": np.asarray(cache["date"][mask]),
            "label_level3": np.asarray(cache["level3"][mask])}


def french_predictions(project: Path, data_root: Path, folder: Path, stored):
    import pandas as pd

    out = project / "outputs"
    sources = {"oof": np.load(out / "revision" / "oof_predictions.npz"),
               "r3": np.load(out / "revision3" / "round3_predictions.npz"),
               "pca": np.load(out / "revision4" / "pca_predictions.npz"),
               "nofold3": np.load(out / "revision3" / "nofold3_predictions.npz")}
    oof = sources["oof"]
    y = np.asarray(oof["y"], dtype=np.int32)
    folds = np.asarray(oof["fold"], dtype=np.int16)
    claim = np.asarray(stored.protocol["well_supported"]["ids"], dtype=np.int32)
    cached = _cache_columns(data_root, y)
    frame = {"segment": np.arange(len(y), dtype=np.int32)}
    if cached:
        frame["window"] = cached["window"]
        frame["enmap_date"] = cached["enmap_date"].astype(np.int32)
    frame.update({
        "tile": np.asarray(oof["tile"]).astype(str),
        "acquisition_group": folds,
        "enmap_year": np.asarray(oof["year"], dtype=np.int16),
        "enmap_month": np.asarray(oof["month"], dtype=np.int16),
        "area_10m_pixels": np.asarray(oof["area"], dtype=np.int32),
        "purity_30m": np.round(np.asarray(oof["purity30"], dtype=np.float64), 4),
        "label_level2": y.astype(np.int16),
    })
    if cached:
        frame["label_level3"] = cached["label_level3"].astype(np.int16)
    frame["previous_year_label_level2"] = np.asarray(oof["prior_label"], dtype=np.int16)
    frame["primary_class"] = np.isin(y, claim).astype(np.int8)
    for column, source, key, _description in french_columns():
        values = _stack_folds(project, key, folds) if source == "r5" else np.asarray(sources[source][key])
        if values.shape != y.shape:
            raise RuntimeError(f"{column} has {values.shape} rows, expected {y.shape}")
        frame[column] = values.astype(np.int16)
    for column, key in (("pred_H", "hsi"), ("pred_M_S2A", "sim_s2a"), ("pred_Tannual", "s2_year"),
                        ("pred_Tannual_plus_M", "s2_sim"), ("pred_Tannual_plus_H", "hsi_s2"),
                        ("pred_Tlim_plus_M", "sim_known"), ("pred_Tlim_plus_H", "hsi_known")):
        _check(f"French {column}", macro_f1(y, frame[column], claim), stored.absolute[key]["macro_f1"])
    return _frame_out(pd.DataFrame(frame), folder, "french_oof_predictions"), frame


def common_test_predictions(project: Path, data_root: Path, folder: Path, stored, french: dict) -> dict:
    """Protocols A and B refitted as in the stored common-test analysis; C and D are the out-of-fold predictions."""
    import pandas as pd

    from agrihsi.revision import SEED, _weights_for, load_measured_srf
    from agrihsi.round3 import _fit_seed, primary_mask
    from agrihsi.srf import apply_srf, candidate_index_maps, load_enmap_nominal_bands

    cache = np.load(data_root / "cache" / "parcels.npz", mmap_mode="r")
    window = np.asarray(cache["window"]).astype(str)
    primary, _kept = primary_mask(window)
    y_all = np.asarray(cache["level2"], dtype=np.int32)
    tiles_all = np.asarray(cache["tile"]).astype(str)
    design = json.loads((project / "outputs" / "design_audit.json").read_text(encoding="utf-8"))
    test_tiles, train_tiles = design["tile_assignment"]["test"], design["tile_assignment"]["train"]
    y = np.asarray(french["label_level2"], dtype=np.int32)
    tiles = np.asarray(french["tile"])
    common = np.isin(tiles, test_tiles) & (y > 0)
    centres, _fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(project / "resources" / "S2_SRF_v4.xlsx")
    hsi = np.asarray(cache["hsi_30"], dtype=np.float32)
    wavelengths = centres[candidate_index_maps(centres, hsi.shape[1])["drop_water_both"]]
    sim = apply_srf(hsi, _weights_for(wavelengths, "gaussian", measured)).astype(np.float32)
    train_a = np.isin(tiles_all, train_tiles) & (y_all > 0)
    train_b = train_a & primary
    test_full = np.isin(tiles_all, test_tiles) & primary & (y_all > 0)
    if int(test_full.sum()) != int(common.sum()) or not np.array_equal(y_all[test_full], y[common]):
        raise RuntimeError("the common test set does not match the stored predictions")
    labels = np.asarray(stored.protocol["well_supported"]["ids"], dtype=np.int32)
    y_c = y[common]
    predicted = {
        "A_H": _fit_seed(hsi[train_a], y_all[train_a], hsi[test_full], SEED),
        "A_M_Gaussian": _fit_seed(sim[train_a], y_all[train_a], sim[test_full], SEED),
        "B_H": _fit_seed(hsi[train_b], y_all[train_b], hsi[test_full], SEED),
        "B_M_Gaussian": _fit_seed(sim[train_b], y_all[train_b], sim[test_full], SEED),
        "C_H": np.asarray(french["pred_H"])[common],
        "C_M_Gaussian": np.asarray(french["pred_M_Gaussian"])[common],
        "D_H": np.asarray(french["pred_H"])[common],
        "D_M_S2A": np.asarray(french["pred_M_S2A"])[common],
    }
    for protocol, left, right in (("A", "A_H", "A_M_Gaussian"), ("B", "B_H", "B_M_Gaussian"),
                                  ("C", "C_H", "C_M_Gaussian"), ("D", "D_H", "D_M_S2A")):
        _check(f"protocol {protocol} H", macro_f1(y_c, predicted[left], labels), stored.common[protocol]["macro_f1_hsi"])
        _check(f"protocol {protocol} M", macro_f1(y_c, predicted[right], labels), stored.common[protocol]["macro_f1_sim"])
    frame = {"segment": np.flatnonzero(common).astype(np.int32), "tile": tiles[common],
             "label_level2": y_c.astype(np.int16), "primary_class": np.isin(y_c, labels).astype(np.int8)}
    frame.update({key: np.asarray(value, dtype=np.int16) for key, value in predicted.items()})
    return _frame_out(pd.DataFrame(frame), folder, "common_test_predictions")


def _czech_source_rows() -> list[int]:
    """Data-row numbers (header excluded) of the rows that the Czech loader keeps, with the same tests."""
    from agrihsi.external_validation import ARCHIVE

    kept = []
    with (ARCHIVE / "03_Plodiny2023_2024_EnMAP.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        header = next(reader)
        band_cols = [index for index, name in enumerate(header) if name.startswith("BAND")]
        for number, row in enumerate(reader, start=1):
            if len(row) <= band_cols[-1] or not row[2].strip() or not row[3].strip():
                continue
            values = row[band_cols[0]: band_cols[-1] + 1]
            if len(values) != 224 or any(item.strip() in {"", "NaN", "nan"} for item in values):
                continue
            kept.append(number)
    return kept


def czech_predictions(project: Path, folder: Path, stored) -> dict:
    """Czech replication recomputed with the stored seeds; the steps follow the Czech analysis line by line."""
    import pandas as pd

    from agrihsi import external_validation as ev
    from agrihsi.models import cap_per_class
    from agrihsi.revision import _weights_for, load_measured_srf
    from agrihsi.srf import load_enmap_nominal_bands

    spectra, users, labels, names, doy, _area = ev._load_enmap()
    source = np.asarray(_czech_source_rows(), dtype=np.float64)
    if len(source) != len(spectra):
        raise RuntimeError("the Czech row numbers do not match the loader")
    spectra = spectra / 10000.0
    finite = np.isfinite(spectra).all(axis=1) & (np.nanmax(spectra, axis=1) > 0)
    keep = finite & (np.mean(spectra == 0, axis=1) < 0.8)
    spectra, users, labels, doy, source = spectra[keep], users[keep], labels[keep], doy[keep], source[keep]
    spectra, users, labels, names, doy, source = ev._drop_exact_duplicates(spectra, users, labels, names, doy, source)
    counts = {name: len(set(users[labels == code].tolist())) for code, name in names.items()}
    eligible = sorted(code for code, name in names.items() if name not in ev.EXCLUDED and counts[name] >= ev.MIN_PARCELS)
    mask = np.isin(labels, eligible)
    spectra, users, labels, doy, source = spectra[mask], users[mask], labels[mask], doy[mask], source[mask]
    code_map = {code: index for index, code in enumerate(eligible)}
    y = np.asarray([code_map[int(code)] for code in labels], dtype=np.int32)
    claim = np.arange(len(eligible), dtype=np.int32)
    group = [names[code] for code in eligible]
    centres, _fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(project / "resources" / "S2_SRF_v4.xlsx")
    simulated = spectra @ _weights_for(centres, "s2a", measured).T
    gaussian = spectra @ _weights_for(centres, "gaussian", measured).T
    folds = ev._parcel_folds(users, 5, ev.SEED)
    pred = {key: np.empty(len(y), dtype=np.int32) for key in ("H", "M_S2A", "M_Gaussian")}
    for fold in range(5):
        test = folds == fold
        train_index = np.flatnonzero(~test)[cap_per_class(y[~test], ev.MAX_PER_CLASS, ev.SEED + fold)]
        for key, x in (("H", spectra), ("M_S2A", simulated), ("M_Gaussian", gaussian)):
            pred[key][test] = ev._predict(x[train_index], y[train_index], x[test], ev.SEED)
    absolute = stored.cz["absolute_macro_f1"]
    _check("Czech H", macro_f1(y, pred["H"], claim), absolute["enmap"])
    _check("Czech M", macro_f1(y, pred["M_S2A"], claim), absolute["simulated_s2a"])
    _check("Czech Gaussian", macro_f1(y, pred["M_Gaussian"], claim), absolute["simulated_gaussian"])

    days: dict = {}
    for user, day in zip(users.tolist(), doy.tolist()):
        days.setdefault(user, set()).add(int(day))
    single = np.asarray([len(days[user]) == 1 for user in users.tolist()])
    present = sorted(set(int(day) for day in doy[single].tolist()))
    withheld = np.full(len(y), "", dtype=object)
    dw = {key: np.full(len(y), -1, dtype=np.int32) for key in ("H", "M_S2A", "M_Gaussian")}
    for train_day, test_day in (present, present[::-1]):
        train = single & (doy == train_day)
        test = single & (doy == test_day)
        shared = np.asarray([
            int(label) for label in claim
            if np.any(y[train] == label) and np.any(y[test] == label)
            and len(set(users[train & (y == label)].tolist())) >= 20
            and len(set(users[test & (y == label)].tolist())) >= 20
        ], dtype=np.int32)
        train &= np.isin(y, shared)
        test &= np.isin(y, shared)
        train_index = np.flatnonzero(train)[cap_per_class(y[train], ev.MAX_PER_CLASS, ev.SEED)]
        direction = stored.cz_dirs[train_day]
        if len(train_index) != direction["n_train"]:
            raise RuntimeError(f"Czech training set for day {train_day}: {len(train_index)} spectra")
        for key, x in (("H", spectra), ("M_S2A", simulated), ("M_Gaussian", gaussian)):
            dw[key][test] = ev._predict(x[train_index], y[train_index], x[test], ev.SEED)
        _check(f"Czech day {train_day} H", macro_f1(y[test], dw["H"][test], shared),
               direction["controlled_s2a"]["macro_f1_h"])
        _check(f"Czech day {train_day} M", macro_f1(y[test], dw["M_S2A"][test], shared),
               direction["controlled_s2a"]["macro_f1_m"])
        _check(f"Czech day {train_day} Gaussian", macro_f1(y[test], dw["M_Gaussian"][test], shared),
               direction["controlled_gaussian"]["macro_f1_m"])
        withheld[test] = f"train {CZECH_DATES[train_day]}, test {CZECH_DATES[test_day]}"

    def english(index: np.ndarray) -> list[str]:
        return ["" if value < 0 else ENGLISH.get(group[value], group[value]) for value in index.tolist()]

    frame = {
        "record": np.arange(len(y), dtype=np.int32),
        "source_data_row": source.astype(np.int32),
        "land_user_ID_UZ": users.astype(str),
        "crop_group_SAMAS": [group[value] for value in y.tolist()],
        "crop_group": english(y),
        "doy": doy.astype(np.int16),
        "date": [CZECH_DATES[int(day)] for day in doy.tolist()],
        "fold": folds.astype(np.int8),
        "pred_H": english(pred["H"]),
        "pred_M_S2A": english(pred["M_S2A"]),
        "pred_M_Gaussian": english(pred["M_Gaussian"]),
        "date_withheld_evaluation": withheld.astype(str),
        "date_withheld_pred_H": english(dw["H"]),
        "date_withheld_pred_M_S2A": english(dw["M_S2A"]),
        "date_withheld_pred_M_Gaussian": english(dw["M_Gaussian"]),
    }
    return _frame_out(pd.DataFrame(frame), folder, "czech_predictions")


def prediction_dictionary(folder: Path, french_meta_present: bool) -> int:
    rows = [("french_oof_predictions", name, text) for name, text in FRENCH_META
            if french_meta_present or name not in ("window", "enmap_date", "label_level3")]
    rows += [("french_oof_predictions", column, f"Out-of-fold prediction (level-2 identifier; -1 = not predicted). "
              f"Input: {description}") for column, _source, _key, description in french_columns()]
    rows += [
        ("common_test_predictions", "segment", "Row in french_oof_predictions"),
        ("common_test_predictions", "tile", "Sentinel-2 tile (five original test tiles)"),
        ("common_test_predictions", "label_level2", "Reference level-2 class"),
        ("common_test_predictions", "primary_class", "1 for the 22 primary classes"),
        ("common_test_predictions", "A_H / A_M_Gaussian", "Protocol A: trained on every segment of the original "
                                                         "training tiles, overlapping windows included"),
        ("common_test_predictions", "B_H / B_M_Gaussian", "Protocol B: trained on the non-overlapping segments of "
                                                         "those tiles"),
        ("common_test_predictions", "C_H / C_M_Gaussian", "Protocol C: acquisition-blocked out-of-fold predictions, "
                                                         "Gaussian response"),
        ("common_test_predictions", "D_H / D_M_S2A", "Protocol D: acquisition-blocked out-of-fold predictions, "
                                                    "measured Sentinel-2A response"),
        ("czech_predictions", "record", "Row of the spectrum in the evaluated Czech set"),
        ("czech_predictions", "source_data_row", "Data row in 03_Plodiny2023_2024_EnMAP.csv, header excluded"),
        ("czech_predictions", "land_user_ID_UZ", "LPIS land-user identifier used to group the folds"),
        ("czech_predictions", "crop_group_SAMAS / crop_group", "Reference crop group (SAMAS name and English name)"),
        ("czech_predictions", "doy / date", "EnMAP acquisition day of year and date"),
        ("czech_predictions", "fold", "Land-user-grouped fold (0-4); both dates in training"),
        ("czech_predictions", "pred_H / pred_M_S2A / pred_M_Gaussian", "Predictions of the five-fold evaluation"),
        ("czech_predictions", "date_withheld_evaluation", "Date-withheld evaluation in which the spectrum is a test "
                                                          "case (empty when it is not)"),
        ("czech_predictions", "date_withheld_pred_*", "Predictions of that date-withheld evaluation"),
    ]
    return _write_csv(folder / "columns.csv", ["file", "column", "description"], rows)


# Metadata ------------------------------------------------------------------------------------------------------------

def metadata(project: Path, folder: Path, stored) -> dict:
    from agrihsi.labels import load_hierarchy

    written = {}
    with (project / "resources" / "enmap_l2a_nominal_bands.csv").open(encoding="utf-8", newline="") as handle:
        bands = [(int(row["band"]), float(row["center_nm"]), float(row["fwhm_nm"])) for row in csv.DictReader(handle)]
    with (project / "outputs" / "revision6" / "enmap_wavelength_assignments.csv").open(encoding="utf-8",
                                                                                     newline="") as handle:
        audit = list(csv.DictReader(handle))
    kept = {}
    for row in stored.distinct:
        deleted = set(int(index) for index in row["indices"])
        kept[row["code"]] = [index for index in range(224) if index not in deleted]
    if [int(row["kept_primary"]) for row in audit] != [int(index in kept["W1"]) for index in range(224)]:
        raise RuntimeError("W1 does not match the stored primary assignment")
    if [int(row["kept_alternative"]) for row in audit] != [int(index in kept["W8"]) for index in range(224)]:
        raise RuntimeError("W8 does not match the stored alternative assignment")
    codes = [row["code"] for row in stored.distinct]
    header = ["stored_position"] + [item for code in codes for item in (f"{code}_mission_band", f"{code}_centre_nm")]
    rows = []
    for position in range(218):
        line = [position]
        for code in codes:
            index = kept[code][position]
            line += [bands[index][0], f"{bands[index][1]:.3f}"]
        rows.append(line)
    written["wavelength_assignments"] = _write_csv(folder / "wavelength_assignments.csv", header, rows)
    rows = []
    for row in stored.distinct:
        deleted = sorted(int(index) for index in row["indices"])
        rows.append([row["code"], row["label"], ";".join(str(index + 1) for index in deleted),
                     ";".join(f"{bands[index][1]:.2f}" for index in deleted), row["same_as"] or ""])
    written["wavelength_assignment_codes"] = _write_csv(
        folder / "wavelength_assignment_codes.csv",
        ["code", "description", "deleted_mission_bands_one_based", "deleted_centres_nm", "identical_to"], rows)

    rows = []
    for reading, name in (("zero-based reading of bands 130-135 (W1, primary)", "primary_zero_based_130_135"),
                          ("one-based reading of bands 130-135 (W8)", "alternative_one_based_130_135")):
        with (project / "outputs" / "revision6" / f"srf_weights_{name}.csv").open(encoding="utf-8",
                                                                                  newline="") as handle:
            reader = csv.reader(handle)
            columns = next(reader)
            rows += [[reading, *line] for line in reader]
    written["spectral_response_weights"] = _write_csv(folder / "spectral_response_weights.csv",
                                                      ["reading", *columns], rows)

    hierarchy = load_hierarchy(project / "resources" / "cascade_labels.csv")
    parent1, parent2 = {}, {}
    with (project / "resources" / "cascade_labels.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parent1[int(row["level2_id"])] = row["level1_name"].strip()
            parent2[int(row["level3_id"])] = int(row["level2_id"])
    oof = np.load(project / "outputs" / "revision" / "oof_predictions.npz")
    y = np.asarray(oof["y"])
    tiles = np.asarray(oof["tile"]).astype(str)
    claim = set(stored.protocol["well_supported"]["ids"])
    rows = []
    for class_id in sorted(int(value) for value in np.unique(y) if value > 0):
        name = hierarchy.name(2, class_id)
        rows.append(["French H2Crop", 2, class_id, name, LEVEL2_NAMES.get(name, name.capitalize()),
                     LEVEL1_NAMES.get(parent1[class_id], parent1[class_id]), int(class_id in claim),
                     int(np.sum(y == class_id)), len(set(tiles[y == class_id].tolist()))])
    for row in sorted(stored.summary["level3"], key=lambda item: item["id"]):
        parent = parent2[int(row["id"])]
        rows.append(["French H2Crop", 3, row["id"], row["name"], LEVEL3_NAMES.get(row["name"], row["name"]),
                     LEVEL2_NAMES.get(hierarchy.name(2, parent), hierarchy.name(2, parent)), "", row["support"], ""])
    shared = {row["czech"] for row in stored.round5["czech"]["shared_date_classes"]}
    for index, row in enumerate(stored.round5["czech"]["classes"]):
        rows.append(["Czech EnMAP table", "SAMAS group", index, row["czech"], row["english"],
                     "shared by both dates" if row["czech"] in shared else "", 1, row["n_spectra"], row["n_blocks"]])
    written["class_dictionary"] = _write_csv(
        folder / "class_dictionary.csv",
        ["dataset", "level", "class_id", "source_name", "display_name", "parent_or_note", "primary_class",
         "n_segments_or_spectra", "n_tiles_or_land_users"], rows)

    with (project / "outputs" / "revision" / "spatial_fold_manifest.csv").open(encoding="utf-8",
                                                                              newline="") as handle:
        reader = csv.reader(handle)
        columns = ["acquisition_group" if name == "fold" else name for name in next(reader)]
        rows = list(reader)
    written["spatial_fold_manifest"] = _write_csv(folder / "spatial_fold_manifest.csv", columns, rows)
    return written



def publish(project: Path, data_root: Path, root: Path) -> dict:
    """Write predictions/ and metadata/ and return row counts."""
    stored = Stored(project)
    predictions = root / "predictions"
    french_info, french = french_predictions(project, data_root, predictions, stored)
    return {
        "french": french_info,
        "common": common_test_predictions(project, data_root, predictions, stored, french),
        "czech": czech_predictions(project, predictions, stored),
        "columns": prediction_dictionary(predictions, "window" in french),
        "metadata": metadata(project, root / "metadata", stored),
    }


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    print(publish(project, DATA, project / "outputs" / "exported_predictions"))
