"""PCA fusion, a common test set for the protocol ladder, and shift stability.

New files go under outputs/revision4. Earlier predictions are not replaced.
PCA widths 10, 20 and 40 were the pre-specified grid. The width used for the
selected-width model is chosen inside each training block.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from agrihsi.metrics import macro_f1, overall_accuracy, paired_delta_bootstrap, tile_wilcoxon
from agrihsi.models import cap_per_class, fit_hgb, prepare_features
from agrihsi.revision import (
    MAX_PER_CLASS,
    MIN_TRAIN,
    N_BOOT,
    SEED,
    _fit_matrix,
    _jsonable,
    _prior_columns,
    _weights_for,
    load_measured_srf,
)
from agrihsi.revision_design import frames_available, masked_series, weighted_f1
from agrihsi.round3 import (
    _fit_seed,
    _load_oof,
    _observed_s2,
    assemble,
    bootstrap_stat,
    primary_mask,
)
from agrihsi.srf import apply_srf, candidate_index_maps, load_enmap_nominal_bands


WIDTHS = (10, 20, 40)


def _log(path: Path, message: str) -> None:
    line = time.strftime("%H:%M:%S") + " " + message
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")


def _contrast(y, left, right, tiles, labels) -> dict:
    valid = (left >= 0) & (right >= 0)
    block = paired_delta_bootstrap(y[valid], left[valid], right[valid], tiles[valid], labels, N_BOOT, SEED)
    block["n"] = int(valid.sum())
    block["wilcoxon"] = tile_wilcoxon(y[valid], left[valid], right[valid], tiles[valid], labels)
    block["macro_f1_left"] = macro_f1(y[valid], left[valid], labels)
    block["macro_f1_right"] = macro_f1(y[valid], right[valid], labels)
    return block


def _inside(block: dict, delta: float) -> bool:
    low, high = block["ci95"]
    return bool(low >= -delta and high <= delta)


def reconcile(project: Path) -> dict:
    """One purity mask, denominator rules, and descriptive equivalence bounds."""
    out = project / "outputs" / "revision4"
    log = out / "STATUS.txt"
    oof, result, labels = _load_oof(project)
    y = np.asarray(oof["y"], dtype=np.int32)
    tiles = np.asarray(oof["tile"]).astype(str)
    # Compare in float32. Casting 0.9 to float64 first drops the four stored values that equal float32(0.9).
    purity = np.asarray(oof["purity30"], dtype=np.float32)
    high = purity >= np.float32(0.9)

    def interaction(index: np.ndarray) -> float:
        hi = index[high[index]]
        lo = index[~high[index]]
        if hi.size < 30 or lo.size < 30:
            return float("nan")
        gain_hi = macro_f1(y[hi], oof["hsi"][hi], labels) - macro_f1(y[hi], oof["sim_s2a"][hi], labels)
        gain_lo = macro_f1(y[lo], oof["hsi"][lo], labels) - macro_f1(y[lo], oof["sim_s2a"][lo], labels)
        return float(gain_hi - gain_lo)

    purity_block = bootstrap_stat(tiles, interaction)
    purity_block["n_high"] = int(high.sum())
    purity_block["n_other"] = int((~high).sum())
    purity_block["n_exact_boundary"] = int(np.sum(purity == np.float32(0.9)))
    purity_block["rule"] = "30 m purity greater than or equal to 0.9, the same rule as the purity slices"
    _log(log, f"purity high {purity_block['n_high']} interaction {purity_block['estimate']}")

    claim = set(int(label) for label in labels)
    outside = ~np.isin(y, list(claim))
    conditional = json.loads((project / "outputs" / "revision3" / "existing.json").read_text(encoding="utf-8"))["temporal_interaction"]
    # The stored conditional contrast is the full-year one in revision results.
    full_year = result["summary"]["contrasts"]["conditional"]
    limited = result["summary"]["contrasts"]["strict_conditional"]
    thresholds = {}
    for name, block in (("full_year_conditional", full_year), ("date_limited_conditional", limited), ("temporal_interaction", conditional)):
        thresholds[name] = {
            "estimate": block.get("estimate"),
            "ci95": block.get("ci95"),
            "inside_0_5_pp": _inside(block, 0.005),
            "inside_1_pp": _inside(block, 0.01),
            "inside_2_pp": _inside(block, 0.02),
        }
    saved = {
        "pca40_minus_simulated": _contrast(y, oof["pca_40"], oof["sim_s2a"], tiles, labels),
        "pca10_minus_simulated": _contrast(y, oof["pca_10"], oof["sim_s2a"], tiles, labels),
        "pca40_minus_hsi": _contrast(y, oof["pca_40"], oof["hsi"], tiles, labels),
        "pca10_minus_hsi": _contrast(y, oof["pca_10"], oof["hsi"], tiles, labels),
    }
    _log(log, f"pca40 minus simulated {saved['pca40_minus_simulated']['estimate']}")
    meta = np.load(project / "outputs" / "revision" / "window_metadata.npz")
    cloud_max = np.asarray(meta["cloud_max"])
    payload = {
        "purity_interaction": purity_block,
        "equivalence": thresholds,
        "saved_representation": saved,
        "denominator": {
            "n_segments": int(len(y)),
            "n_claim_class_segments": int(np.isin(y, list(claim)).sum()),
            "n_outside_claim": int(outside.sum()),
            "n_claim_classes": int(len(labels)),
            "macro_f1": "Mean of the 22 claim classes. A class with no reference segments in a resample is omitted from that draw, not entered as zero.",
            "weighted_f1": "The same 22 classes, weighted by their reference support in the scored segments.",
            "overall_accuracy": "Share of all scored segments, including segments outside the 22 classes, whose prediction equals the reference label. It is not an area-weighted map accuracy.",
            "rare_training_class": "A class with fewer than 50 training segments in a fold is absent from that model. Test segments of that class can only be scored incorrect.",
        },
        "level3_rule": (
            "Segments are connected components of the level-2 label. "
            "The level-3 value is the majority level-3 label inside that component. "
            "The spectrum is the mean of the same component and is not recomputed on the level-3 subset."
        ),
        "cloud_archive": {
            "n_windows": int(cloud_max.size),
            "max": int(cloud_max.max()),
            "n_positive": int(np.sum(cloud_max > 0)),
            "statement": (
                "Recomputing segment means with the released cloud mask did not change the retained observations "
                "or the estimated spectral gain, because the mask contained no flagged pixels. "
                "A mask that is identically zero is not an independent demonstration that every pixel was cloud-free."
            ),
        },
        "exact_boundary_note": "Four segments have a stored 30 m purity of 0.9. The interaction uses the inclusive threshold, so those four segments are in the high-purity group.",
    }
    _write(out / "reconcile.json", payload)
    return payload


def _project(h_train: np.ndarray, y_train: np.ndarray, h_apply: np.ndarray, width: int) -> np.ndarray:
    """PCA scores for every row of h_apply. The projector is fit on the capped training rows."""
    from sklearn.decomposition import PCA

    classes, counts = np.unique(y_train, return_counts=True)
    eligible = classes[counts >= MIN_TRAIN]
    keep = np.isin(y_train, eligible)
    chosen = cap_per_class(y_train[keep], MAX_PER_CLASS, SEED)
    _scaled_cap, transformed, _scaler = prepare_features(h_train[keep][chosen], [h_apply])
    scaled_apply = transformed[0]
    components = min(width, _scaled_cap.shape[1], _scaled_cap.shape[0] - 1)
    pca = PCA(n_components=components, random_state=SEED)
    pca.fit(_scaled_cap)
    return pca.transform(scaled_apply).astype(np.float32)


def _select_width(h_train, extra_train, y_train, labels) -> int:
    classes, counts = np.unique(y_train, return_counts=True)
    eligible = classes[counts >= MIN_TRAIN]
    keep = np.isin(y_train, eligible)
    y_keep = y_train[keep]
    chosen = cap_per_class(y_keep, MAX_PER_CLASS, SEED)
    h_cap = h_train[keep][chosen]
    extra_cap = extra_train[keep][chosen]
    y_cap = y_keep[chosen]
    rng = np.random.default_rng(SEED)
    val = np.zeros(len(y_cap), dtype=bool)
    for label in np.unique(y_cap):
        index = np.flatnonzero(y_cap == label)
        if index.size < 2:
            continue
        n_val = min(index.size - 1, max(1, int(round(index.size * 0.15))))
        val[rng.choice(index, size=n_val, replace=False)] = True
    if val.sum() < 20 or (~val).sum() < 20:
        return 40
    scores = {}
    for width in WIDTHS:
        scores_train = _project(h_cap[~val], y_cap[~val], h_cap, width)
        pred = _fit_matrix(
            np.concatenate([extra_cap[~val], scores_train[~val]], axis=1),
            y_cap[~val],
            np.concatenate([extra_cap[val], scores_train[val]], axis=1),
            "hgb",
        )
        scores[width] = macro_f1(y_cap[val], pred, labels)
    best = sorted(scores, key=lambda width: (-(scores[width] if np.isfinite(scores[width]) else -1.0), width))[0]
    return int(best)


def pca_fusion(project: Path, data_root: Path) -> dict:
    out = project / "outputs" / "revision4"
    log = out / "STATUS.txt"
    destination = out / "pca_predictions.npz"
    if (out / "pca_fusion.json").is_file() and destination.is_file():
        _log(log, "pca fusion already stored")
        return json.loads((out / "pca_fusion.json").read_text(encoding="utf-8"))
    _log(log, "pca fusion loading primary arrays")
    data = assemble(project, data_root)
    _oof, _result, labels = _load_oof(project)
    y = data["y"]
    fold = data["fold"]
    observed = _observed_s2(data)
    names = ("s2_pca10", "s2_pca40", "s2_pca_selected", "known_pca40", "prior_pca40")
    collected = {name: np.full(len(y), -1, dtype=np.int16) for name in names}
    chosen_widths = []
    for fold_id in range(5):
        train = fold != fold_id
        test = fold == fold_id
        selection = __import__("agrihsi.revision", fromlist=["_select_map"])._select_map(
            data["hsi"][train], observed[train], data["centres"], data["measured"]
        )
        weights = _weights_for(np.asarray(selection["wavelengths"]), "s2a", data["measured"])
        sim = apply_srf(data["hsi"], weights).astype(np.float32)
        full = masked_series(data["s2"], np.ones((len(y), data["s2"].shape[1]), dtype=bool))
        known = masked_series(data["s2"], frames_available(data["s2_dates"], data["enmap_date"]))
        prior_columns, _ids = _prior_columns(data["prior"], data["prior"][train])
        started = time.time()
        width = _select_width(data["hsi"][train], full[train], y[train], labels)
        chosen_widths.append({"fold": fold_id, "width": width})
        _log(log, f"pca fold {fold_id} selected width {width}")
        projections = {item: _project(data["hsi"][train], y[train], data["hsi"], item) for item in WIDTHS}
        specs = {
            "s2_pca10": np.concatenate([full, projections[10]], axis=1),
            "s2_pca40": np.concatenate([full, projections[40]], axis=1),
            "s2_pca_selected": np.concatenate([full, projections[width]], axis=1),
            "known_pca40": np.concatenate([known, projections[40]], axis=1),
            "prior_pca40": np.concatenate([prior_columns, full, projections[40]], axis=1),
        }
        for name, matrix in specs.items():
            collected[name][test] = _fit_matrix(matrix[train], y[train], matrix[test], "hgb")
        _log(log, f"pca fold {fold_id} fit {time.time() - started:.0f}s")
        del sim
    np.savez_compressed(destination, **collected)
    oof = np.load(project / "outputs" / "revision" / "oof_predictions.npz")
    round3 = np.load(project / "outputs" / "revision3" / "round3_predictions.npz")
    tiles = data["tiles"]
    payload = {
        "selected_widths": chosen_widths,
        "selection_rule": (
            "Inside each training block, a class-stratified 15 percent of the capped training rows "
            "chooses among 10, 20 and 40 components by macro-F1. The test block is not used. "
            "A tie uses the smaller width. Fixed widths 10 and 40 are also reported."
        ),
        "note": (
            "PCA-40 was the strongest fixed width in the earlier test-set dimension sweep. "
            "The fusion results for that fixed width are therefore exploratory. "
            "The selected-width model is the comparison that does not use the test block to choose the width."
        ),
        "conditional_pca40": _contrast(y, collected["s2_pca40"], oof["s2_sim"], tiles, labels),
        "conditional_pca10": _contrast(y, collected["s2_pca10"], oof["s2_sim"], tiles, labels),
        "conditional_pca_selected": _contrast(y, collected["s2_pca_selected"], oof["s2_sim"], tiles, labels),
        "representation_pca40_minus_full": _contrast(y, collected["s2_pca40"], oof["hsi_s2"], tiles, labels),
        "date_limited_pca40": _contrast(y, collected["known_pca40"], oof["sim_known"], tiles, labels),
        "history_pca40": _contrast(y, collected["prior_pca40"], round3["prior_tm"], tiles, labels),
        "absolute": {
            name: macro_f1(y, collected[name], labels)
            for name in names
        },
    }
    _write(out / "pca_fusion.json", payload)
    _log(log, f"pca conditional 40 {payload['conditional_pca40']['estimate']} selected {payload['conditional_pca_selected']['estimate']}")
    return payload


def _score_pair(y, pred_h, pred_m, tiles, labels) -> dict:
    block = paired_delta_bootstrap(y, pred_h, pred_m, tiles, labels, N_BOOT, SEED)
    block["n"] = int(len(y))
    block["n_tiles"] = int(len(np.unique(tiles)))
    block["macro_f1_hsi"] = macro_f1(y, pred_h, labels)
    block["macro_f1_sim"] = macro_f1(y, pred_m, labels)
    block["wilcoxon"] = tile_wilcoxon(y, pred_h, pred_m, tiles, labels)
    return block


def _gain_difference(y, h_a, m_a, h_b, m_b, tiles, labels) -> dict:
    def stat(index: np.ndarray) -> float:
        gain_a = macro_f1(y[index], h_a[index], labels) - macro_f1(y[index], m_a[index], labels)
        gain_b = macro_f1(y[index], h_b[index], labels) - macro_f1(y[index], m_b[index], labels)
        return float(gain_a - gain_b)

    block = bootstrap_stat(tiles, stat)
    block["n"] = int(len(y))
    return block


def protocol_common(project: Path, data_root: Path) -> dict:
    out = project / "outputs" / "revision4"
    log = out / "STATUS.txt"
    path = out / "protocol_common.json"
    if path.is_file():
        _log(log, "common-test protocol already stored")
        return json.loads(path.read_text(encoding="utf-8"))
    _log(log, "common-test protocol loading the full cache")
    cache = np.load(data_root / "cache" / "parcels.npz", mmap_mode="r")
    window = np.asarray(cache["window"]).astype(str)
    primary, _kept = primary_mask(window)
    y_all = np.asarray(cache["level2"], dtype=np.int32)
    tiles_all = np.asarray(cache["tile"]).astype(str)
    design = json.loads((project / "outputs" / "design_audit.json").read_text(encoding="utf-8"))
    test_tiles = design["tile_assignment"]["test"]
    train_tiles = design["tile_assignment"]["train"]
    oof, _result, labels = _load_oof(project)
    y = np.asarray(oof["y"], dtype=np.int32)
    tiles = np.asarray(oof["tile"]).astype(str)
    common = np.isin(tiles, test_tiles) & (y > 0)
    _log(log, f"common segments {int(common.sum())}")
    centres, _fwhm = load_enmap_nominal_bands(project / "resources" / "enmap_l2a_nominal_bands.csv")
    measured = load_measured_srf(project / "resources" / "S2_SRF_v4.xlsx")
    hsi = np.asarray(cache["hsi_30"], dtype=np.float32)
    wavelengths = centres[candidate_index_maps(centres, hsi.shape[1])["drop_water_both"]]
    gaussian = _weights_for(wavelengths, "gaussian", measured)
    sim = apply_srf(hsi, gaussian).astype(np.float32)
    train_a = np.isin(tiles_all, train_tiles) & (y_all > 0)
    train_b = train_a & primary
    test_full = np.isin(tiles_all, test_tiles) & primary & (y_all > 0)
    if int(test_full.sum()) != int(common.sum()):
        raise RuntimeError(f"common-set size {int(common.sum())} does not match the full-cache index {int(test_full.sum())}")
    if not np.array_equal(y_all[test_full], y[common]):
        raise RuntimeError("common-set labels do not match the saved predictions")
    pred_h_a = _fit_seed(hsi[train_a], y_all[train_a], hsi[test_full], SEED)
    pred_m_a = _fit_seed(sim[train_a], y_all[train_a], sim[test_full], SEED)
    pred_h_b = _fit_seed(hsi[train_b], y_all[train_b], hsi[test_full], SEED)
    pred_m_b = _fit_seed(sim[train_b], y_all[train_b], sim[test_full], SEED)
    y_c = y[common]
    tiles_c = tiles[common]
    h_c = np.asarray(oof["hsi"][common])
    m_c = np.asarray(oof["sim_gaussian"][common])
    m_d = np.asarray(oof["sim_s2a"][common])
    payload = {
        "n": int(common.sum()),
        "test_tiles": test_tiles,
        "definition": (
            "The same non-overlapping segments in the original five test tiles. "
            "A was trained on every segment in the original training tiles. "
            "B was trained on the non-overlapping segments in those tiles. "
            "C and D are the published acquisition-fold predictions, restricted to these segments. "
            "C uses the interval-weighted Gaussian and D the measured Sentinel-2A response."
        ),
        "A": _score_pair(y_c, pred_h_a, pred_m_a, tiles_c, labels),
        "B": _score_pair(y_c, pred_h_b, pred_m_b, tiles_c, labels),
        "C": _score_pair(y_c, h_c, m_c, tiles_c, labels),
        "D": _score_pair(y_c, h_c, m_d, tiles_c, labels),
        "design_C_minus_B": _gain_difference(y_c, h_c, m_c, pred_h_b, pred_m_b, tiles_c, labels),
        "srf_D_minus_C": _gain_difference(y_c, h_c, m_d, h_c, m_c, tiles_c, labels),
    }
    _write(path, payload)
    _log(log, f"common A {payload['A']['estimate']} B {payload['B']['estimate']} C {payload['C']['estimate']} D {payload['D']['estimate']}")
    _log(log, f"design {payload['design_C_minus_B']['estimate']} srf {payload['srf_D_minus_C']['estimate']}")
    return payload


def _scaled_gap(x_train, x_shift) -> float:
    left, _empty, _scaler = prepare_features(x_train, [])
    right, _empty2, _scaler2 = prepare_features(x_shift, [])
    return float(np.max(np.abs(left - right)))


def _scaled_gap_apply(x_train, x_shift, x_test, x_test_shift) -> float:
    _left, (test_left,), _scaler = prepare_features(x_train, [x_test])
    _right, (test_right,), _scaler2 = prepare_features(x_shift, [x_test_shift])
    return float(np.max(np.abs(test_left - test_right)))


def _bin_flip_fraction(x_train, x_shift, x_test, x_test_shift, n_bins: int = 255) -> float:
    """Share of test entries whose quantile bin changes after the shift."""
    left, (test_left,), _scaler = prepare_features(x_train, [x_test])
    right, (test_right,), _scaler2 = prepare_features(x_shift, [x_test_shift])
    changed = 0
    total = test_left.size
    edges_n = min(n_bins, max(2, left.shape[0] // 2))
    for column in range(left.shape[1]):
        edges = np.quantile(left[:, column], np.linspace(0, 1, edges_n + 1)[1:-1])
        edges = np.unique(edges)
        if edges.size == 0:
            continue
        bin_left = np.searchsorted(edges, test_left[:, column])
        bin_right = np.searchsorted(edges, test_right[:, column])
        changed += int(np.count_nonzero(bin_left != bin_right))
    return float(changed / total)


def shift_stability(project: Path, data_root: Path) -> dict:
    out = project / "outputs" / "revision4"
    log = out / "STATUS.txt"
    path = out / "shift_stability.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    _log(log, "shift stability on fold 0")
    data = assemble(project, data_root)
    oof, _result, labels = _load_oof(project)
    train = data["fold"] != 0
    test = data["fold"] == 0
    y = data["y"]
    observed = _observed_s2(data)
    from agrihsi.revision import _select_map

    selection = _select_map(data["hsi"][train], observed[train], data["centres"], data["measured"])
    weights = _weights_for(np.asarray(selection["wavelengths"]), "s2a", data["measured"])
    hsi = data["hsi"]
    hsi_shift = hsi + np.float32(0.1)
    sim = apply_srf(hsi, weights).astype(np.float32)
    sim_shift = apply_srf(hsi_shift, weights).astype(np.float32)
    base_h = _fit_matrix(hsi[train], y[train], hsi[test], "hgb")
    repeat_h = _fit_matrix(hsi[train], y[train], hsi[test], "hgb")
    shift_h = _fit_matrix(hsi_shift[train], y[train], hsi_shift[test], "hgb")
    base_m = _fit_matrix(sim[train], y[train], sim[test], "hgb")
    shift_m = _fit_matrix(sim_shift[train], y[train], sim_shift[test], "hgb")
    classes, counts = np.unique(y[train], return_counts=True)
    eligible = classes[counts >= MIN_TRAIN]
    keep = np.isin(y[train], eligible)
    chosen = cap_per_class(y[train][keep], MAX_PER_CLASS, SEED)
    x_cap = hsi[train][keep][chosen]
    x_cap_shift = hsi_shift[train][keep][chosen]
    y_test = y[test]
    tiles = data["tiles"][test]

    def gain(pred_h, pred_m) -> float:
        return macro_f1(y_test, pred_h, labels) - macro_f1(y_test, pred_m, labels)

    known = frames_available(data["s2_dates"], data["enmap_date"])
    shifted_s2 = np.array(data["s2"], copy=True)
    shifted_s2 -= np.float32(0.1)
    known_shift = masked_series(shifted_s2, known)
    bands = data["s2"].shape[2]
    frames = data["s2"].shape[1]
    shifted_values = known_shift[:, : frames * bands].reshape(len(y), frames, bands)
    absent_changed = bool(np.any(shifted_values[~known] != 0))
    pred_known = _fit_matrix(known_shift[train], y[train], known_shift[test], "hgb")
    payload = {
        "fold": 0,
        "n_test": int(test.sum()),
        "repeat_unshifted_label_change": float(np.mean(base_h != repeat_h)),
        "repeat_matches_saved": bool(np.array_equal(base_h, oof["hsi"][test])),
        "scaled_max_abs_difference": _scaled_gap(x_cap, x_cap_shift),
        "test_scaled_max_abs_difference": _scaled_gap_apply(x_cap, x_cap_shift, hsi[test], hsi_shift[test]),
        "test_bin_flip_fraction": _bin_flip_fraction(x_cap, x_cap_shift, hsi[test], hsi_shift[test]),
        "hsi_shift_label_change": float(np.mean(shift_h != base_h)),
        "simulated_shift_label_change": float(np.mean(shift_m != base_m)),
        "unshifted_macro_f1": macro_f1(y_test, base_h, labels),
        "shifted_hsi_macro_f1": macro_f1(y_test, shift_h, labels),
        "unshifted_oa": overall_accuracy(y_test, base_h),
        "shifted_hsi_oa": overall_accuracy(y_test, shift_h),
        "unshifted_controlled_gain": gain(base_h, base_m),
        "shifted_controlled_gain": gain(shift_h, shift_m),
        "date_limited_absent_frames_remain_zero": not absent_changed,
        "date_limited_shift_label_change": float(np.mean(pred_known != oof["s2_known"][test])),
        "date_limited_unshifted_macro_f1": macro_f1(y_test, oof["s2_known"][test], labels),
        "date_limited_shifted_macro_f1": macro_f1(y_test, pred_known, labels),
        "interpretation": (
            "A second fit of the unshifted model uses the same seed. "
            "A uniform shift is removed by the training-fold scaler up to a very small residual, "
            "but histogram bin edges still move where values sit on a boundary. "
            "The simulated broad bands are rebuilt from the shifted EnMAP cube, so the controlled gain on this fold "
            "compares two models that saw the same shift. "
            "Absent Sentinel-2 months are set back to zero after the diagnostic shift, so the missing-month code is not itself shifted. "
            "None of these shifts is adopted as a correction."
        ),
    }
    payload["controlled_gain_change"] = payload["shifted_controlled_gain"] - payload["unshifted_controlled_gain"]
    _write(path, payload)
    _log(log, f"shift label change {payload['hsi_shift_label_change']:.4f} gain change {payload['controlled_gain_change']:.6f} bin flip {payload['test_bin_flip_fraction']:.6f}")
    return payload


def run_all(project: Path, data_root: Path) -> None:
    reconcile(project)
    shift_stability(project, data_root)
    pca_fusion(project, data_root)
    protocol_common(project, data_root)
