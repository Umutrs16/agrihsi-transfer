"""Independent checks on the public Czech EO4AMS tables.

The EnMAP table repeats the controlled contrast: one spectrum against a
Sentinel-2 simulation of that same spectrum. It does not repeat the
conditional contrast. The file has no Sentinel-2 time series joined to these
rows, and almost no land-user group is observed on both EnMAP dates.

The PRISMA table is a different question. Those columns are paired with
measured Sentinel-2 spectra, not with a simulation of the PRISMA spectrum.
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from agrihsi.metrics import macro_f1, paired_delta_bootstrap, tile_wilcoxon
from agrihsi.models import cap_per_class, fit_hgb, prepare_features
from agrihsi.revision import _interpolate, _weights_for, load_measured_srf
from agrihsi.revision_design import wavelength_delta
from agrihsi.srf import S2A_CHARACTERISATION, load_enmap_nominal_bands

SEED = 20261210
MIN_PARCELS = 50
MAX_PER_CLASS = 2500
EXCLUDED = {"nevyhodnoceno"}
ARCHIVE = Path(os.environ.get("AGRIHSI_EO4AMS", r"J:\AgriHSI-Data\external\eo4ams\extracted"))


def run(project: Path) -> dict:
    out = project / "outputs" / "external"
    out.mkdir(parents=True, exist_ok=True)
    centres, _fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(project / "resources" / "S2_SRF_v4.xlsx")
    payload = {
        "source_doi": "10.5281/zenodo.14160887",
        "enmap": _enmap(centres, measured),
        "prisma_sentinel2": _prisma(),
    }
    path = out / "external_validation.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    contrast = payload["enmap"]["controlled_s2a"]
    print(
        f"enmap controlled {contrast['estimate']:.5f} "
        f"ci {contrast['ci95'][0]:.5f} {contrast['ci95'][1]:.5f} "
        f"n {contrast['n']} blocks {contrast['n_groups']}",
        flush=True,
    )
    return payload


def _enmap(centres: np.ndarray, measured: dict) -> dict:
    spectra, parcels, labels, names, doy, area = _load_enmap()
    spectra = spectra / 10000.0
    finite = np.isfinite(spectra).all(axis=1) & (np.nanmax(spectra, axis=1) > 0)
    zero_fraction = np.mean(spectra == 0, axis=1)
    keep = finite & (zero_fraction < 0.8)
    spectra, parcels, labels, doy, area = (
        spectra[keep], parcels[keep], labels[keep], doy[keep], area[keep],
    )
    n_complete = int(len(spectra))
    spectra, parcels, labels, names, doy, area = _drop_exact_duplicates(spectra, parcels, labels, names, doy, area)
    n_after_dedup = int(len(spectra))
    parcel_counts = {}
    for code, name in names.items():
        parcel_counts[name] = len(set(parcels[labels == code].tolist()))
    eligible_codes = [
        code for code, name in names.items()
        if name not in EXCLUDED and parcel_counts[name] >= MIN_PARCELS
    ]
    eligible_codes.sort()
    mask = np.isin(labels, eligible_codes)
    spectra, parcels, labels, doy = spectra[mask], parcels[mask], labels[mask], doy[mask]
    code_map = {code: index for index, code in enumerate(eligible_codes)}
    y = np.asarray([code_map[int(code)] for code in labels], dtype=np.int32)
    claim = np.arange(len(eligible_codes), dtype=np.int32)
    weights = _weights_for(centres, "s2a", measured)
    gaussian = _weights_for(centres, "gaussian", measured)
    coverage = _measured_coverage(centres, measured)
    simulated = spectra @ weights.T
    simulated_gaussian = spectra @ gaussian.T
    folds = _parcel_folds(parcels, 5, SEED)
    pred_h = np.empty(len(y), dtype=np.int32)
    pred_m = np.empty(len(y), dtype=np.int32)
    pred_g = np.empty(len(y), dtype=np.int32)
    for fold in range(5):
        test = folds == fold
        train = ~test
        capped = cap_per_class(y[train], MAX_PER_CLASS, SEED + fold)
        train_index = np.flatnonzero(train)[capped]
        pred_h[test] = _predict(spectra[train_index], y[train_index], spectra[test], SEED)
        pred_m[test] = _predict(simulated[train_index], y[train_index], simulated[test], SEED)
        pred_g[test] = _predict(simulated_gaussian[train_index], y[train_index], simulated_gaussian[test], SEED)
        print(f"enmap fold {fold} train {len(train_index)} test {int(test.sum())}", flush=True)
    block_dates = {}
    for parcel, day in zip(parcels.tolist(), doy.tolist()):
        block_dates.setdefault(parcel, set()).add(int(day))
    return {
        "definition": (
            "Czech LPIS blocks in 2024 with a complete 224-band EnMAP spectrum. "
            "The controlled gain is full spectrum minus a Sentinel-2 simulation of the same spectrum. "
            "Folds keep every spectrum from one block together. "
            "The conditional gain is not estimated: the table has no joined Sentinel-2 time series, "
            "and blocks are not repeated across the two acquisition days."
        ),
        "year": 2024,
        "doy": sorted(set(int(day) for day in doy.tolist())),
        "n_complete_spectra": n_complete,
        "n_after_exact_dedup": n_after_dedup,
        "n": int(len(y)),
        "n_blocks": int(len(set(parcels.tolist()))),
        "n_blocks_with_two_dates": int(sum(1 for days in block_dates.values() if len(days) > 1)),
        "reflectance_scale": 10000,
        "wavelength_max_abs_diff_from_nominal_nm": 0.0,
        "n_bands": 224,
        "classes": [names[code] for code in eligible_codes],
        "min_parcels": MIN_PARCELS,
        "excluded_names": sorted(EXCLUDED),
        "measured_s2a_coverage": coverage.tolist(),
        "controlled_s2a": _contrast(y, pred_h, pred_m, parcels, claim),
        "controlled_gaussian": _contrast(y, pred_h, pred_g, parcels, claim),
        "date_transfer": _date_transfer(spectra, simulated, simulated_gaussian, parcels, y, doy, claim),
        "absolute_macro_f1": {
            "enmap": macro_f1(y, pred_h, claim),
            "simulated_s2a": macro_f1(y, pred_m, claim),
            "simulated_gaussian": macro_f1(y, pred_g, claim),
        },
    }


def _load_enmap() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, np.ndarray, np.ndarray]:
    path = ARCHIVE / "03_Plodiny2023_2024_EnMAP.csv"
    spectra = []
    parcels = []
    labels = []
    doy = []
    area = []
    names = {}
    next_code = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        header = next(reader)
        band_cols = [index for index, name in enumerate(header) if name.startswith("BAND")]
        if len(band_cols) != 224:
            raise RuntimeError(f"expected 224 EnMAP bands, found {len(band_cols)}")
        for row in reader:
            if len(row) <= band_cols[-1] or not row[2].strip() or not row[3].strip():
                continue
            values = row[band_cols[0]: band_cols[-1] + 1]
            if len(values) != 224 or any(item.strip() in {"", "NaN", "nan"} for item in values):
                continue
            name = row[9].strip()
            if name not in names:
                names[name] = next_code
                next_code += 1
            spectra.append([float(item) for item in values])
            parcels.append(row[0])
            labels.append(names[name])
            doy.append(int(row[3]))
            area.append(float(row[1]) if row[1].strip() else np.nan)
    inverse = {code: name for name, code in names.items()}
    return (
        np.asarray(spectra, dtype=np.float64),
        np.asarray(parcels, dtype=object),
        np.asarray(labels, dtype=np.int32),
        inverse,
        np.asarray(doy, dtype=np.int32),
        np.asarray(area, dtype=np.float64),
    )


def _drop_exact_duplicates(spectra, parcels, labels, names, doy, area):
    seen = set()
    keep = []
    for index in range(len(spectra)):
        key = (parcels[index], int(labels[index]), int(doy[index]), spectra[index].round(6).tobytes())
        if key in seen:
            continue
        seen.add(key)
        keep.append(index)
    chosen = np.asarray(keep, dtype=int)
    return spectra[chosen], parcels[chosen], labels[chosen], names, doy[chosen], area[chosen]


def _parcel_folds(parcels: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    unique = np.asarray(sorted(set(parcels.tolist())))
    order = np.random.default_rng(seed).permutation(len(unique))
    assignment = {}
    for fold, chunk in enumerate(np.array_split(order, n_folds)):
        for position in chunk:
            assignment[unique[position]] = fold
    return np.asarray([assignment[parcel] for parcel in parcels.tolist()], dtype=np.int32)


def _predict(x_train, y_train, x_test, seed: int) -> np.ndarray:
    train, (test,), _scaler = prepare_features(x_train, [x_test])
    model = fit_hgb(train, y_train, seed)
    return model.predict(test).astype(np.int32)


def _contrast(y, pred_h, pred_m, groups, labels) -> dict:
    group_ids = np.asarray(groups, dtype=str)
    result = paired_delta_bootstrap(y, pred_h, pred_m, group_ids, labels)
    result["wilcoxon"] = tile_wilcoxon(y, pred_h, pred_m, group_ids, labels)
    result["n"] = int(len(y))
    result["n_groups"] = int(len(np.unique(group_ids)))
    result["macro_f1_h"] = macro_f1(y, pred_h, labels)
    result["macro_f1_m"] = macro_f1(y, pred_m, labels)
    return result


def _date_transfer(spectra, simulated, gaussian, parcels, y, doy, labels) -> dict:
    days = {}
    for parcel, day in zip(parcels.tolist(), doy.tolist()):
        days.setdefault(parcel, set()).add(int(day))
    mixed = {parcel for parcel, present in days.items() if len(present) > 1}
    single = np.asarray([parcel not in mixed for parcel in parcels.tolist()])
    present_days = sorted(set(int(day) for day in doy[single].tolist()))
    payload = {"n_blocks_excluded_for_two_dates": len(mixed), "directions": []}
    if len(present_days) != 2:
        payload["skipped"] = f"{len(present_days)} acquisition days after removing repeated blocks"
        return payload
    for train_day, test_day in (present_days, present_days[::-1]):
        train = single & (doy == train_day)
        test = single & (doy == test_day)
        shared = [
            int(label) for label in labels
            if np.any(y[train] == label) and np.any(y[test] == label)
            and len(set(parcels[train & (y == label)].tolist())) >= 20
            and len(set(parcels[test & (y == label)].tolist())) >= 20
        ]
        if len(shared) < 2:
            payload["directions"].append({"train_doy": int(train_day), "test_doy": int(test_day), "skipped": "fewer than two shared classes"})
            continue
        shared_labels = np.asarray(shared, dtype=np.int32)
        train = train & np.isin(y, shared_labels)
        test = test & np.isin(y, shared_labels)
        capped = cap_per_class(y[train], MAX_PER_CLASS, SEED)
        train_index = np.flatnonzero(train)[capped]
        pred_h = _predict(spectra[train_index], y[train_index], spectra[test], SEED)
        pred_m = _predict(simulated[train_index], y[train_index], simulated[test], SEED)
        pred_g = _predict(gaussian[train_index], y[train_index], gaussian[test], SEED)
        y_test = y[test]
        groups = parcels[test]
        payload["directions"].append({
            "train_doy": int(train_day),
            "test_doy": int(test_day),
            "classes": shared_labels.tolist(),
            "n_train": int(len(train_index)),
            "controlled_s2a": _contrast(y_test, pred_h, pred_m, groups, shared_labels),
            "controlled_gaussian": _contrast(y_test, pred_h, pred_g, groups, shared_labels),
        })
        print(f"date transfer train {train_day} test {test_day}", flush=True)
    return payload


def _measured_coverage(wavelengths: np.ndarray, measured: dict) -> np.ndarray:
    table = measured["s2a"]
    native_delta = wavelength_delta(table["wavelength"])
    native_mass = (table["response"] * native_delta).sum(axis=1)
    interpolated = _interpolate(table, wavelengths)
    observed = (interpolated * wavelength_delta(wavelengths)).sum(axis=1)
    return observed / native_mass


def _prisma() -> dict:
    prisma_wl, prisma, labels = _load_column_table(ARCHIVE / "02_Plodiny_Prisma.csv")
    s2_wl, s2, s2_labels = _load_column_table(ARCHIVE / "02_Plodiny_Sentinel2.csv")
    if not np.array_equal(labels, s2_labels):
        raise RuntimeError("PRISMA and Sentinel-2 sample labels do not align")
    if np.nanmedian(s2) > 2:
        s2 = s2 / 10000.0
    counts = Counter(labels.tolist())
    kept_names = sorted(name for name, count in counts.items() if count >= 20)
    mask = np.isin(labels, kept_names)
    prisma, s2, labels = prisma[mask], s2[mask], labels[mask]
    code = {name: index for index, name in enumerate(kept_names)}
    y = np.asarray([code[name] for name in labels.tolist()], dtype=np.int32)
    claim = np.arange(len(kept_names), dtype=np.int32)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    pred_h = np.empty(len(y), dtype=np.int32)
    pred_m = np.empty(len(y), dtype=np.int32)
    for fold, (train, test) in enumerate(splitter.split(prisma, y)):
        pred_h[test] = _predict(prisma[train], y[train], prisma[test], SEED)
        pred_m[test] = _predict(s2[train], y[train], s2[test], SEED)
    groups = np.arange(len(y)).astype(str)
    return {
        "definition": (
            "Paired PRISMA and Sentinel-2 spectra from the same public table. "
            "The contrast is measured PRISMA minus measured Sentinel-2, not a simulation of one spectrum. "
            "The file has no coordinates, so the five folds are stratified random splits and the interval treats spectra as independent."
        ),
        "n": int(len(y)),
        "n_prisma_bands": int(prisma.shape[1]),
        "n_sentinel_bands": int(s2.shape[1]),
        "prisma_wavelength_nm": [float(prisma_wl[0]), float(prisma_wl[-1])],
        "sentinel_wavelength_nm": [float(value) for value in s2_wl],
        "sentinel_band_names": _name_sentinel_bands(s2_wl),
        "classes": kept_names,
        "min_samples": 20,
        "controlled_measured": _contrast(y, pred_h, pred_m, groups, claim),
        "absolute_macro_f1": {
            "prisma": macro_f1(y, pred_h, claim),
            "sentinel2": macro_f1(y, pred_m, claim),
        },
    }


def _load_column_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=";")
        header = next(reader)
        wavelengths = []
        rows = []
        for row in reader:
            wavelengths.append(float(row[0]))
            rows.append([float(item) if item.strip() else np.nan for item in row[1:]])
    data = np.asarray(rows, dtype=np.float64).T
    labels = np.asarray(header[1:], dtype=object)
    if not np.isfinite(data).all():
        raise RuntimeError(f"{path.name} contains missing reflectance")
    return np.asarray(wavelengths, dtype=np.float64), data, labels


def _name_sentinel_bands(wavelengths: np.ndarray) -> list[str | None]:
    names = []
    for value in wavelengths:
        nearest = min(S2A_CHARACTERISATION, key=lambda band: abs(band[1] - value))
        names.append(nearest[0] if abs(nearest[1] - value) <= 15 else None)
    return names
