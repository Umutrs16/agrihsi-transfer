"""Complete the Transformer T3 panel and isolate HGB calendar-slot placement.

Requires the original scene_features, daily inputs and stored T3 selections.
Never writes into the original prediction directories.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agrihsi.density_audit import T3
from agrihsi.metrics import macro_f1
from agrihsi.revision import SEED, _fit_matrix
from agrihsi.sampling import INPUTS, PERIODS, t3_design, t3_jobs
from prepare_density_audit import AUDIT, OUT, segment_index
from train_temporal_density import _load_static

DEST = OUT / "r4" / "predictions"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def designs(segments):
    daily = pd.read_parquet(AUDIT / "daily_inputs.parquet")
    selected = pd.read_parquet(AUDIT / "selected_dates.parquet")
    keys = ["row", "s2_date", "scene", "by_enmap"]
    pd.testing.assert_frame_equal(daily[keys], selected[keys], check_index_type=False)
    date = pd.to_datetime(daily.s2_date, format="%Y-%m-%d")
    rows = daily.row.to_numpy()
    dates = (date.dt.year * 10000 + date.dt.month * 100 + date.dt.day).to_numpy()
    np.testing.assert_array_equal(date.dt.year, segments.year.to_numpy()[rows])
    np.testing.assert_array_equal(daily.by_enmap, dates <= segments.enmap_date.to_numpy()[rows])
    if (selected.T3_enmap & ~daily.by_enmap).any():
        raise ValueError("post-acquisition T3 date")
    with np.load(OUT / "scene_features.npz") as matrices:
        for mode, flag in zip(PERIODS, ("T3", "T3_enmap")):
            old = matrices[f"{mode}|{T3}"]
            series, fixed = t3_design(daily.loc[selected[flag]], old)
            changes = np.sum(np.any(old[:, 480:528] != fixed[:, 480:528], axis=1))
            print(mode, int(fixed[:, -1].sum()), "verified T3 tokens;", changes, "rows with moved slots", flush=True)
            yield mode, series, fixed, old


def guard(path, payload):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError(f"Stored inputs or results changed: {path.name}")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)


def run(model, replay_packed=False):
    from train_temporal_transformer import _fit_one, _msi_by_fold

    segments = segment_index()
    pd.testing.assert_frame_equal(segments, pd.read_parquet(AUDIT / "segment_index.parquet"), check_index_type=False)
    print("Checking fold keys, stored T3 vectors and spectral inputs", flush=True)
    static = _load_static(segments)
    np.testing.assert_array_equal(static["fold"], segments.fold)
    msi = _msi_by_fold(static)
    DEST.mkdir(parents=True, exist_ok=True)
    sources = [AUDIT / name for name in ("segment_index.parquet", "daily_inputs.parquet", "selected_dates.parquet")]
    sources.append(OUT / "scene_features.npz")
    sources.extend(OUT / "predictions" / f"transformer_{mode}_{T3}_{rep}_seed42.npy"
                   for mode in PERIODS for rep in ("T", "TH"))
    lock = {p.name: sha(p) for p in sources}
    for key, a in [("hsi", static["hsi"]), *[(f"msi_fold{k}", a) for k, a in msi.items()]]:
        lock[key] = hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
    guard(DEST / f"{model}_inputs.json", lock)
    for mode, series, fixed, packed in designs(segments):
        if model == "hgb":
            jobs = [(SEED, rep) for rep in INPUTS]
            protocol = "T3f"
        else:
            jobs = [(s, rep) for cut, s, rep in t3_jobs() if cut == mode]
            protocol = "T3"
        if model == "hgb" and mode == "annual" and replay_packed:
            for fold in range(5):
                test = static["fold"] == fold
                fit = _fit_matrix(packed[~test], static["y"][~test], packed[test], "hgb")
                original = np.load(OUT / "predictions" / f"annual_{T3}_T_fold{fold}.npy")
                np.testing.assert_array_equal(fit, original)
                print("Replayed original packed T3 T fold", fold, len(fit), "exact labels", flush=True)
        for seed, rep in jobs:
            path = DEST / f"{model}_{mode}_{protocol}_{rep}_{seed}.npy"
            print("Starting", path.stem, flush=True)
            if path.exists():
                if not path.with_suffix(".json").is_file():
                    raise ValueError(f"Missing prediction checksum: {path.name}")
                pred = np.load(path)
            else:
                if model == "transformer":
                    kind = {"T": "none", "TM": "msi", "TH": "hsi"}[rep]
                    pred = _fit_one(static, series, seed, kind, msi)
                else:
                    pred = np.full(len(segments), -1, dtype=np.int16)
                    for fold in range(5):
                        test = static["fold"] == fold
                        block = fixed if rep == "T" else np.column_stack(
                            (fixed, msi[fold] if rep == "TM" else static["hsi"]))
                        pred[test] = _fit_matrix(block[~test], static["y"][~test], block[test], "hgb")
                        print(path.stem, "fold", fold, flush=True)
                if pred.shape != static["y"].shape or not np.isin(pred, static["y"]).all():
                    raise ValueError(f"Invalid predictions: {path.name}")
                tmp = path.with_suffix(".partial.npy")
                np.save(tmp, pred)
                tmp.replace(path)
            score = macro_f1(static["y"], pred, static["published_labels"])
            guard(path.with_suffix(".json"), {"sha256": sha(path), "macro_f1": float(score), "n": len(pred)})
            print("Verified", path.stem, score, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("transformer", "hgb"))
    parser.add_argument("--replay-packed", action="store_true", help="Also refit the five original annual HGB T3 T folds.")
    args = parser.parse_args()
    run(args.model, args.replay_packed)
