"""Fit the small masked temporal transformer on the downloaded scene table.

Histogram gradient boosting remains the comparable model. This network is only
a check on whether a sequence model changes the density result. Early stopping
uses one training tile and never the test fold.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import importlib.util

from agrihsi.density_audit import transformer_means
from agrihsi.metrics import paired_delta_bootstrap
from agrihsi.revision import MIN_TRAIN, load_measured_srf
from agrihsi.revision_design import score_set
from agrihsi.srf import load_enmap_nominal_bands
from agrihsi.temporal_density import S2_BANDS, density_interaction, masked_temporal_transformer, select_nested

_spec = importlib.util.spec_from_file_location("train_temporal_density", Path(__file__).with_name("train_temporal_density.py"))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
_load_static = _module._load_static
_scene_frame = _module._scene_frame
_simulated = _module._simulated

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs" / "temporal_density"
PROTOCOLS = ("T1_one_per_month", "T3_four_per_month", "T4_all_valid")


def _stamp(mode: str, year: int, enmap_date: int) -> str:
    if mode == "annual":
        return f"{int(year):04d}-12-31"
    text = f"{int(enmap_date):08d}"
    return f"{text[:4]}-{text[4:6]}-{text[6:8]}"


def _pack(frame: pd.DataFrame, segments: pd.DataFrame) -> dict[tuple, list]:
    order = {segment_id: index for index, segment_id in enumerate(segments["segment_id"])}
    frame = frame[frame["segment_id"].isin(order)].copy()
    frame["row"] = frame["segment_id"].map(order).astype(int)
    frame = frame.sort_values(["row", "s2_date"])
    spectra = frame.loc[:, S2_BANDS].to_numpy(dtype=np.float32)
    valid = (frame["valid_fraction"].to_numpy(dtype=float) >= 0.80) & np.isfinite(spectra).all(axis=1)
    dates = frame["s2_date"].astype(str).to_numpy()
    rows = frame["row"].to_numpy()
    bounds = np.append(np.flatnonzero(np.diff(rows, prepend=-1)), len(rows))
    empty = (np.zeros((0, len(S2_BANDS)), np.float32), np.zeros(0, np.int16))
    packed = {(mode, protocol): [empty] * len(segments) for mode in ("annual", "enmap") for protocol in PROTOCOLS}
    for start, stop in zip(bounds[:-1], bounds[1:]):
        row = int(rows[start])
        block_dates = dates[start:stop]
        block_spectra = spectra[start:stop]
        block_valid = valid[start:stop]
        for mode in ("annual", "enmap"):
            limit = _stamp(mode, int(segments["year"].iloc[row]), int(segments["enmap_date"].iloc[row]))
            keep = np.asarray([bool(flag) and str(day) <= limit for day, flag in zip(block_dates, block_valid)])
            selected = select_nested(list(block_dates), keep, cutoff=None)
            chosen = {
                "T1_one_per_month": selected["T1_one_per_month"],
                "T3_four_per_month": selected["T3_four_per_month"],
                "T4_all_valid": selected["T4_all_valid"],
            }
            for protocol, indexes in chosen.items():
                if not indexes:
                    packed[(mode, protocol)][row] = (np.zeros((0, len(S2_BANDS)), np.float32), np.zeros(0, np.int16))
                    continue
                doy = np.asarray([pd.Timestamp(str(block_dates[index])[:10]).dayofyear for index in indexes], dtype=np.int16)
                packed[(mode, protocol)][row] = (block_spectra[np.asarray(indexes)], doy)
    return packed


def _msi_by_fold(static: dict) -> dict[int, np.ndarray]:
    """Simulated Sentinel-2A reflectance. The wavelength map is fit inside each outer training fold."""
    centres, _fwhm = load_enmap_nominal_bands(PROJECT / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(PROJECT / "resources" / "S2_SRF_v4.xlsx")
    fitted = {}
    for fold_id in range(5):
        train = np.flatnonzero(static["fold"] != fold_id)
        fitted[fold_id], chosen = _simulated(static, train, centres, measured)
        print(f"simulated MSI fold {fold_id} map {chosen}", flush=True)
    return fitted


def _fit_one(static, series, seed: int, source: str, msi_by_fold: dict | None) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions = np.full(len(static["y"]), -1, dtype=np.int16)
    for fold_id in range(5):
        test = np.flatnonzero(static["fold"] == fold_id)
        train_all = np.flatnonzero(static["fold"] != fold_id)
        counts = {tile: int(np.sum(static["tiles"][train_all] == tile)) for tile in np.unique(static["tiles"][train_all])}
        holdout = max(counts, key=counts.get)
        monitor = train_all[static["tiles"][train_all] == holdout]
        train = train_all[static["tiles"][train_all] != holdout]
        present, inverse = np.unique(static["y"][train], return_inverse=True)
        eligible_mask = np.zeros(len(present), dtype=bool)
        for index, label in enumerate(present):
            eligible_mask[index] = int(np.sum(static["y"][train] == label)) >= MIN_TRAIN
        if eligible_mask.sum() < 2:
            continue
        kept_labels = present[eligible_mask]
        label_to_index = {int(label): index for index, label in enumerate(kept_labels)}
        train = train[np.isin(static["y"][train], kept_labels)]
        monitor = monitor[np.isin(static["y"][monitor], kept_labels)]
        values = np.concatenate([series[row][0] for row in train if len(series[row][0])])
        centre = values.mean(axis=0)
        scale = values.std(axis=0)
        scale[scale < 1e-6] = 1.0
        matrix = None
        if source == "hsi":
            matrix = static["hsi"]
        elif source == "msi":
            matrix = msi_by_fold[fold_id]
        static_centre = static_scale = None
        if matrix is not None:
            static_centre = matrix[train].mean(axis=0)
            static_scale = matrix[train].std(axis=0)
            static_scale[static_scale < 1e-6] = 1.0
        frequencies = np.array([np.sum(static["y"][train] == label) for label in kept_labels], dtype=np.float32)
        weight = torch.tensor(len(train) / (len(kept_labels) * frequencies), dtype=torch.float32, device=device)
        torch.manual_seed(seed)
        model = masked_temporal_transformer(static_dim=0 if matrix is None else int(matrix.shape[1]), n_classes=len(kept_labels)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        best_state = None
        best_loss = float("inf")
        patience = 0
        generator = np.random.default_rng(seed)

        def batch(indices):
            lengths = [len(series[row][0]) for row in indices]
            width = max(lengths) if lengths else 1
            spectra = np.zeros((len(indices), width, len(S2_BANDS)), np.float32)
            doy = np.zeros((len(indices), width), np.float32)
            missing = np.ones((len(indices), width), dtype=bool)
            for position, row in enumerate(indices):
                observation, day = series[row]
                count = len(observation)
                if count == 0:
                    continue
                spectra[position, :count] = (observation - centre) / scale
                doy[position, :count] = day
                missing[position, :count] = False
            static_tensor = None
            if matrix is not None:
                static_tensor = torch.tensor((matrix[list(indices)] - static_centre) / static_scale, dtype=torch.float32, device=device)
            return (
                torch.tensor(spectra, device=device),
                torch.tensor(doy, device=device),
                torch.tensor(missing, device=device),
                static_tensor,
                torch.tensor([label_to_index.get(int(static["y"][row]), 0) for row in indices], dtype=torch.long, device=device),
            )

        for _epoch in range(100):
            model.train()
            order = generator.permutation(train)
            for start in range(0, len(order), 256):
                chosen = order[start:start + 256]
                if max(len(series[row][0]) for row in chosen) == 0:
                    continue
                spectra, doy, missing, static_tensor, target = batch(chosen)
                optimizer.zero_grad()
                loss = loss_fn(model(spectra, doy, missing, static_tensor), target)
                loss.backward()
                optimizer.step()
            model.eval()
            losses = []
            with torch.no_grad():
                for start in range(0, len(monitor), 256):
                    chosen = monitor[start:start + 256]
                    if max(len(series[row][0]) for row in chosen) == 0:
                        continue
                    spectra, doy, missing, static_tensor, target = batch(chosen)
                    losses.append(float(loss_fn(model(spectra, doy, missing, static_tensor), target)))
            current = float(np.mean(losses)) if losses else float("inf")
            if current < best_loss - 1e-4:
                best_loss = current
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 15:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            for start in range(0, len(test), 256):
                chosen = test[start:start + 256]
                spectra, doy, missing, static_tensor, _target = batch(chosen)
                score = model(spectra, doy, missing, static_tensor).argmax(dim=1).cpu().numpy()
                predictions[chosen] = kept_labels[score]
        print(f"transformer fold {fold_id} device {device}", flush=True)
    return predictions


def main() -> None:
    geometries = pd.read_parquet(OUT / "segment_geometries.parquet")
    segments = pd.DataFrame(geometries.drop(columns="geometry"))
    print("loading scene table", flush=True)
    scenes = _scene_frame()
    segments = segments[segments["segment_id"].isin(set(scenes["segment_id"]))].reset_index(drop=True)
    print(f"packing sequences for {len(segments)} segments", flush=True)
    static = _load_static(segments)
    packed = _pack(scenes, segments)
    print("sequences packed", flush=True)
    labels = static["published_labels"]
    rows = []
    prediction_dir = OUT / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    msi_by_fold = None
    sources = (("none", "T"), ("msi", "T+M"), ("hsi", "T+H"))
    comparable = {"T1_one_per_month", "T4_all_valid"}
    for mode in ("annual", "enmap"):
        for protocol in PROTOCOLS:
            for source, representation in sources:
                if representation == "T+M" and protocol not in comparable:
                    continue
                seeds = (42, 123, 2026) if protocol in comparable else (42,)
                for seed in seeds:
                    destination = prediction_dir / f"transformer_{mode}_{protocol}_{representation.replace('+', '')}_seed{seed}.npy"
                    if destination.exists():
                        predicted = np.load(destination)
                    else:
                        if source == "msi" and msi_by_fold is None:
                            msi_by_fold = _msi_by_fold(static)
                        predicted = _fit_one(static, packed[(mode, protocol)], seed, source, msi_by_fold)
                        np.save(destination, predicted)
                        print(f"saved {destination.name}", flush=True)
                    score = score_set(static["y"], predicted, labels)
                    score.update({
                        "cutoff": mode, "protocol": protocol, "representation": representation,
                        "model": "masked_temporal_transformer", "label_set": "published_well_supported", "seed": seed,
                    })
                    rows.append(score)
                    print(f"scored {mode} {protocol} {representation} seed {seed} macro_f1 {score['macro_f1']:.4f}", flush=True)
    scored = pd.DataFrame(rows)
    scored.to_csv(OUT / "transformer_seed_scores.csv", index=False)
    existing = pd.read_csv(OUT / "absolute_metrics.csv") if (OUT / "absolute_metrics.csv").exists() else pd.DataFrame()
    if not existing.empty and "model" in existing.columns:
        existing = existing[existing["model"] != "masked_temporal_transformer"]
    published = transformer_means(scored)
    pd.concat([existing, published], ignore_index=True).to_csv(OUT / "absolute_metrics.csv", index=False)
    _write_transformer_gains(static, prediction_dir)


def _prediction(prediction_dir: Path, mode: str, protocol: str, representation: str, seed: int) -> np.ndarray | None:
    path = prediction_dir / f"transformer_{mode}_{protocol}_{representation.replace('+', '')}_seed{seed}.npy"
    if not path.exists():
        return None
    return np.load(path)


def _write_transformer_gains(static: dict, prediction_dir: Path) -> None:
    """Separate view, conditional and total gains. T+H minus T is not the conditional gain."""
    labels = static["published_labels"]
    tiles = static["tiles"]
    gains = []
    for mode in ("annual", "enmap"):
        for seed in (42, 123, 2026):
            loaded = {}
            for protocol in ("T1_one_per_month", "T4_all_valid"):
                for representation in ("T", "T+M", "T+H"):
                    loaded[(protocol, representation)] = _prediction(prediction_dir, mode, protocol, representation, seed)
            if any(value is None for value in loaded.values()):
                continue
            for protocol in ("T1_one_per_month", "T4_all_valid"):
                view = paired_delta_bootstrap(static["y"], loaded[(protocol, "T+M")], loaded[(protocol, "T")], tiles, labels, n_boot=2000)
                conditional = paired_delta_bootstrap(static["y"], loaded[(protocol, "T+H")], loaded[(protocol, "T+M")], tiles, labels, n_boot=2000)
                total = paired_delta_bootstrap(static["y"], loaded[(protocol, "T+H")], loaded[(protocol, "T")], tiles, labels, n_boot=2000)
                gains.append({
                    "cutoff": mode, "protocol": protocol, "seed": seed,
                    "view_gain": view["estimate"], "view_ci95_low": view["ci95"][0], "view_ci95_high": view["ci95"][1],
                    "conditional_gain": conditional["estimate"], "conditional_ci95_low": conditional["ci95"][0], "conditional_ci95_high": conditional["ci95"][1],
                    "total_gain": total["estimate"], "total_ci95_low": total["ci95"][0], "total_ci95_high": total["ci95"][1],
                })
            interaction = density_interaction(
                static["y"],
                loaded[("T1_one_per_month", "T+H")], loaded[("T1_one_per_month", "T+M")],
                loaded[("T4_all_valid", "T+H")], loaded[("T4_all_valid", "T+M")],
                tiles, labels, n_boot=2000,
            )
            gains.append({
                "cutoff": mode, "protocol": "I_density_low_minus_high", "seed": seed,
                "view_gain": None, "view_ci95_low": None, "view_ci95_high": None,
                "conditional_gain": interaction["estimate"],
                "conditional_ci95_low": interaction["ci95"][0], "conditional_ci95_high": interaction["ci95"][1],
                "total_gain": None, "total_ci95_low": None, "total_ci95_high": None,
            })
    if gains:
        pd.DataFrame(gains).to_csv(OUT / "transformer_conditional_gains.csv", index=False)
        print(f"wrote transformer conditional gains for {len(gains)} rows", flush=True)


if __name__ == "__main__":
    main()
