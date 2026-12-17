"""Only the date-deduplicated T4 and support-matched T3 controls.

Use the original fitting functions, folds, label support and seeds. Nothing
is written to the original matrices or prediction directory.
"""

import argparse
import hashlib

import numpy as np
import pandas as pd

from agrihsi.density_audit import DAILY, MATCHED, SEEDS, SHARED, T3, T4, matched_indices
from agrihsi.metrics import macro_f1
from agrihsi.revision import _fit_matrix
from agrihsi.temporal_density import S2_BANDS, gap_statistics, select_nested
from prepare_density_audit import AUDIT, OUT, segment_index
from train_temporal_density import _features_for_segment, _load_static, _ordered_slots, _shared_scene_features

PRED = AUDIT / "predictions"


def date_series(frame, segments, mode):
    if mode == "enmap":
        frame = frame.loc[frame.by_enmap]
    frame = frame.sort_values(["row", "s2_date"])
    row = frame.row.to_numpy()
    if not np.array_equal(np.unique(row), np.arange(len(segments))) or frame.duplicated(["row", "s2_date"]).any():
        raise ValueError("incomplete panel or repeated segment day")
    dates = pd.to_datetime(frame.s2_date, format="%Y-%m-%d")
    limit = segments.enmap_date if mode == "enmap" else segments.year * 10000 + 1231
    stamp = dates.dt.year * 10000 + dates.dt.month * 100 + dates.dt.day
    if (stamp.to_numpy() > limit.to_numpy()[row]).any() or not np.array_equal(
            dates.dt.year.to_numpy(), segments.year.to_numpy()[row]):
        raise ValueError("observation outside cutoff")
    doy = dates.dt.dayofyear.to_numpy(np.int16)
    data = frame[list(S2_BANDS)].to_numpy(np.float32)
    bounds = np.r_[0, np.flatnonzero(np.diff(row)) + 1, len(row)]
    return [(data[a:b], doy[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]


def matched_vector(days, spectra, shared, intersects, selected=None):
    if not intersects:
        if len(shared):
            raise ValueError("clear shared scene outside footprint")
        # Same missing-vector convention as _shared_scene_features.
        return np.full(531, np.nan)
    chosen = matched_indices(days, shared, selected)
    values = _ordered_slots(spectra, days, chosen, 4)
    flags = np.isfinite(values.reshape(-1, len(S2_BANDS))[:, 0])
    return np.r_[values, flags, gap_statistics([days[i] for i in chosen])]


def shared_matrix(segments):
    """Reconstruct the original exact-ID design, including no-coverage cases."""
    manifest = pd.read_parquet(OUT / "t5_scene_manifest.parquet")
    wanted = set(manifest.image_id)
    frames = []
    for path in sorted((OUT / "s2_tables").glob("H2CropS2_full_*.csv")):
        f = pd.read_csv(path, usecols=["segment_id", "image_id", "valid_fraction", *S2_BANDS])
        frames.append(f.loc[f.image_id.isin(wanted)].drop_duplicates(["segment_id", "image_id"]))
    return _shared_scene_features(segments, pd.concat(frames, ignore_index=True), manifest)


def design_matrices(frame, segments):
    shared = shared_matrix(segments)
    support = pd.read_parquet(AUDIT / "support.parquet")
    np.testing.assert_array_equal(np.nan_to_num(shared[:, -1]), support.shared)
    flags = np.nan_to_num(shared[:, 480:528]).reshape(-1, 12, 4)
    np.testing.assert_array_equal((flags.sum(axis=2) > 0).sum(axis=1), support.shared_months)
    data = frame.sort_values(["row", "s2_date"])
    row = data.row.to_numpy()
    np.testing.assert_array_equal(np.unique(row), np.arange(len(segments)))
    days = data.s2_date.to_numpy()
    spectra = data[list(S2_BANDS)].to_numpy(np.float64)
    exact = data.shared_scene.ne("").to_numpy()
    by_enmap = data.by_enmap.to_numpy()
    bounds = np.r_[0, np.flatnonzero(np.diff(row)) + 1, len(row)]
    matched, annual, limited = [np.empty_like(shared) for _ in range(3)]
    with np.load(OUT / "scene_features.npz") as stored:
        old = stored[f"annual|{T3}"]
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        d, x = days[a:b], spectra[a:b]
        valid = np.ones(len(d), bool)
        t3 = select_nested(d, valid)[T3]
        # Reproduce actual spectra, not just numbers of dates, including same-day ties.
        slots = _ordered_slots(x, d, t3, 4).astype(np.float32)
        if not np.array_equal(slots, old[i, :480], equal_nan=True):
            raise ValueError(f"T3 row {i} no longer matches stored slot features")
        matched[i] = matched_vector(d, x, d[exact[a:b]], np.isfinite(shared[i, -1]), t3)
        annual[i] = _features_for_segment(d, x, valid, T4)
        limited[i] = _features_for_segment(d, x, by_enmap[a:b], T4)
        if (i + 1) % 10000 == 0:
            print("verified T3 spectra and fitted calendar support", i + 1, flush=True)
    np.testing.assert_array_equal(matched[:, 480:528], shared[:, 480:528])
    np.testing.assert_array_equal(matched[:, -1], shared[:, -1])
    np.testing.assert_array_equal(annual[:, -1], support.dates)
    np.testing.assert_array_equal(limited[:, -1], support.dates_enmap)
    pd.DataFrame({
        "segment_id": segments.segment_id, "n_shared": support.shared,
        "n_matched": np.nan_to_num(matched[:, -1]).astype(int),
        "months": support.shared_months, "no_intersection": ~np.isfinite(shared[:, -1]),
        "different_spectra": ~np.all((shared[:, :480] == matched[:, :480]) |
                                     (np.isnan(shared[:, :480]) & np.isnan(matched[:, :480])), axis=1),
    }).to_parquet(AUDIT / "matched_support.parquet", index=False)
    return {("annual", SHARED): shared, ("annual", MATCHED): matched,
            ("annual", DAILY): annual, ("enmap", DAILY): limited}


def save_result(name, pred, static):
    if pred.shape != static["y"].shape or np.any(pred < 0):
        raise ValueError(f"incomplete predictions: {name}")
    dest = PRED / f"{name}.npy"
    np.save(dest.with_suffix(".tmp.npy"), pred)
    dest.with_suffix(".tmp.npy").replace(dest)
    print(name, macro_f1(static["y"], pred, static["published_labels"]), flush=True)


def fit_hgb(frame, segments, static):
    from train_temporal_transformer import _msi_by_fold

    msi = _msi_by_fold(static)
    for (cutoff, protocol), matrix in design_matrices(frame, segments).items():
        reps = ("T", "TM", "TH") if protocol == DAILY else ("T",)
        for rep in reps:
            name = f"hgb_{cutoff}_{protocol}_{rep}"
            if (PRED / f"{name}.npy").exists():
                continue
            pred = np.full(len(segments), -1, np.int16)
            for fold in range(5):
                test = static["fold"] == fold
                block = matrix
                if rep != "T":
                    block = np.column_stack([matrix, msi[fold] if rep == "TM" else static["hsi"]])
                pred[test] = _fit_matrix(block[~test], static["y"][~test], block[test], "hgb")
                if protocol == SHARED:
                    reference = np.load(OUT / "predictions" / f"annual_{SHARED}_T_fold{fold}.npy")
                    np.testing.assert_array_equal(pred[test], reference, err_msg="shared replay changed")
                print(name, "fold", fold, flush=True)
            save_result(name, pred, static)


def fit_transformer(frame, segments, static):
    from train_temporal_transformer import _fit_one, _msi_by_fold

    msi = _msi_by_fold(static)
    for mode in ("annual", "enmap"):
        series = date_series(frame, segments, mode)
        for seed in SEEDS:
            for source, rep in (("none", "T"), ("msi", "TM"), ("hsi", "TH")):
                name = f"transformer_{mode}_{DAILY}_{rep}_seed{seed}"
                if (PRED / f"{name}.npy").exists():
                    continue
                print("starting", name, flush=True)
                pred = _fit_one(static, series, seed, source, msi)
                save_result(name, pred, static)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["hgb", "transformer"])
    model = parser.parse_args().model
    segments = segment_index()
    pd.testing.assert_frame_equal(segments, pd.read_parquet(AUDIT / "segment_index.parquet"), check_index_type=False)
    PRED.mkdir(exist_ok=True)
    input_path = AUDIT / "daily_inputs.parquet"
    with input_path.open("rb") as stream:
        key = hashlib.file_digest(stream, "sha256").hexdigest()
    lock = PRED / f"{model}_inputs.txt"
    if lock.is_file() and lock.read_text() != key:
        raise ValueError("changed daily inputs; use a separate prediction directory")
    lock.write_text(key)
    print("loading daily series and outer folds", flush=True)
    static = _load_static(segments)
    np.testing.assert_array_equal(static["fold"], segments.fold)
    (fit_transformer if model == "transformer" else fit_hgb)(pd.read_parquet(input_path), segments, static)


if __name__ == "__main__":
    main()
