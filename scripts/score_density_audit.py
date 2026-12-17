"""Rescore the same segment panel; all differences are raw macro-F1 here.

With --from-panel this requires only the derived prediction panel, segment
keys, evaluation labels, fold manifest and reference tables. No model or EE access.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agrihsi.density_audit import (DAILY, MATCHED, SEEDS, SHARED, T1, T2, T3, T4,
                                  TileDraws, summarize, transformer_means)
from agrihsi.metrics import class_f1, macro_f1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/temporal_density"
AUDIT = OUT / "audit"
PANEL = AUDIT / "oof_panel.parquet"
MODES = ("annual", "enmap")
NAMES = {"T0": "T0_original_monthly", "T1": T1, "T2": T2, "T3": T3, "T4g": T4, "T4d": DAILY,
         "S": SHARED, "X": MATCHED, "T5": "T5_four_scene_pixel_composite",
         "T6": "T6_monthly_pixel_composite", "Ph": "phenology_all_valid"}
BASE = ("T", "TM", "TH")
INDEX = ["segment_id", "window", "tile_id", "year", "level2", "fold", "enmap_date"]
N_BOOT = 2000


def specifications(controls, *, complete=False):
    for model in ("HGB", "Transformer"):
        for mode in MODES:
            for protocol in NAMES:
                if not controls and protocol in ("X", "T4d"):
                    continue
                if mode == "enmap" and protocol in ("S", "X", "T5", "T6"):
                    continue
                if model == "Transformer":
                    if protocol not in ("T1", "T3", "T4g", "T4d"):
                        continue
                    preliminary = protocol == "T3" and not complete
                    seeds, reps = ((42,), ("T", "TH")) if preliminary else (SEEDS, BASE)
                else:
                    seeds = (20261210,)
                    reps = ("T",) if protocol in ("X", "Ph") else BASE
                    if protocol not in ("T4d", "X", "Ph"):
                        reps = (*reps, "TPCA")
                yield model, mode, protocol, seeds, reps
                if complete and model == "HGB" and protocol == "T3":
                    yield model, mode, "T3f", (20261210,), BASE


def prediction(model, mode, protocol, seed, rep, folds):
    main = OUT / "predictions"
    extra = AUDIT / "predictions"
    name = NAMES[protocol]
    if model == "Transformer":
        directory = extra if protocol == "T4d" else main
        result = np.load(directory / f"transformer_{mode}_{name}_{rep}_seed{seed}.npy")
    elif protocol in ("X", "T4d"):
        result = np.load(extra / f"hgb_{mode}_{name}_{rep}.npy")
    elif protocol == "Ph":
        result = np.load(main / f"phenology_{mode}.npy")
    else:
        result = np.full(len(folds), -1, np.int16)
        for fold in range(5):
            part = np.load(main / f"{mode}_{name}_{rep}_fold{fold}.npy")
            test = folds == fold
            if part.shape != (test.sum(),):
                raise ValueError(f"fold size mismatch: {name}, {fold}")
            result[test] = part
    if result.shape != (len(folds),) or np.any(result < 0):
        raise ValueError(f"incomplete predictions: {model} {mode} {name} {seed} {rep}")
    return result


def col(model, mode, protocol, rep, seed):
    return f"{model}_{mode}_{protocol}_{rep}_{seed}"


def make_panel(controls, labels):
    from prepare_density_audit import segment_index

    segments = segment_index()
    pd.testing.assert_frame_equal(pd.read_parquet(AUDIT / "segment_index.parquet"), segments,
                                  check_index_type=False)
    metrics = pd.read_csv(OUT / "absolute_metrics.csv")
    seeds = pd.read_csv(OUT / "transformer_seed_scores.csv")
    summaries = transformer_means(seeds)
    hgb = metrics[metrics.model == "histogram_gradient_boosting"]
    primary = hgb[hgb.label_set == "published_well_supported"]
    y, folds = segments.level2.to_numpy(), segments.fold.to_numpy()
    columns = {}
    for model, mode, protocol, runs, reps in specifications(controls):
        for s in runs:
            for rep in reps:
                v = prediction(model, mode, protocol, s, rep, folds)
                key = col(model, mode, protocol, rep, s)
                columns[key] = v
                if protocol in ("X", "T4d"):
                    continue
                table = primary if model == "HGB" else seeds[seeds.seed == s]
                rep_name = "T+" + rep[1:] if rep != "T" else rep
                check = table[(table.cutoff == mode) & (table.protocol == NAMES[protocol]) &
                              (table.representation == rep_name)]
                if len(check) != 1 or check.n.iat[0] != len(y):
                    raise ValueError(f"missing or repeated reference: {key}")
                np.testing.assert_allclose(macro_f1(y, v, labels), check.macro_f1.iat[0], rtol=0, atol=1e-12,
                                           err_msg=f"misaligned predictions: {key}")
    if controls:
        np.testing.assert_array_equal(columns[col("HGB", "annual", "S", "T", 20261210)],
                                      np.load(AUDIT / "predictions" / f"hgb_annual_{SHARED}_T.npy"))
        updated = pd.concat([hgb, summaries], ignore_index=True)
        updated.to_csv(OUT / "absolute_metrics.csv", index=False)
    return pd.concat([segments[INDEX], pd.DataFrame(columns)], axis=1)


def contrasts(scores):
    """Arrays are [seed, observed + paired tile draws]. Never average CIs."""
    out = dict(scores)

    def diff(a, b):
        if a.shape != b.shape:
            raise ValueError("unpaired seeds or bootstrap draws")
        return a - b

    for p, rep in scores:
        if rep != "TM":
            continue
        out[p, "view"] = diff(scores[p, "TM"], scores[p, "T"])
        out[p, "conditional"] = diff(scores[p, "TH"], scores[p, "TM"])
        out[p, "total"] = diff(scores[p, "TH"], scores[p, "T"])
        if (p, "TPCA") in scores:
            out[p, "pc40_vs_M"] = diff(scores[p, "TPCA"], scores[p, "TM"])
        np.testing.assert_allclose(out[p, "view"] + out[p, "conditional"], out[p, "total"], atol=1e-14)
    for top in ("T4g", "T4d"):
        if (top, "T") in scores:
            out[top + "-T1", "temporal"] = diff(scores[top, "T"], scores["T1", "T"])
            out["T1-" + top, "I_density"] = diff(out["T1", "conditional"], out[top, "conditional"])
    if ("T4d", "T") in scores:
        out["T4d-T4g", "temporal"] = diff(scores["T4d", "T"], scores["T4g", "T"])
        out["T4d-T4g", "conditional_change"] = diff(out["T4d", "conditional"], out["T4g", "conditional"])
    if ("T2", "T") in scores:
        for a, b in (("T2", "T1"), ("T3", "T2"), ("T4g", "T3"), ("T4d", "T3")):
            if (a, "T") not in scores:
                continue
            out[f"{a}-{b}", "temporal"] = diff(scores[a, "T"], scores[b, "T"])
            out[f"{a}-{b}", "conditional_change"] = diff(out[a, "conditional"], out[b, "conditional"])
        for top in ("T4g", "T4d"):
            if (top, "T") in scores:
                steps = ("T2-T1", "T3-T2", top + "-T3")
                np.testing.assert_allclose(sum(out[k, "conditional_change"] for k in steps),
                                           -out["T1-" + top, "I_density"], atol=1e-14)
                np.testing.assert_allclose(sum(out[k, "temporal"] for k in steps),
                                           out[top + "-T1", "temporal"], atol=1e-14)
    if ("T3f", "TM") in scores or (("T2", "T") not in scores and ("T3", "TM") in scores):
        steps = (("T3f", "T3"), ("T4d", "T3f")) if ("T3f", "T") in scores else (
            ("T3", "T1"), ("T4d", "T3"), ("T4g", "T3"))
        for a, b in steps:
            out[f"{a}-{b}", "temporal"] = diff(scores[a, "T"], scores[b, "T"])
            out[f"{a}-{b}", "conditional_change"] = diff(out[a, "conditional"], out[b, "conditional"])
        low, high = steps[0][1], steps[1][0]
        for single, change in (("T", "temporal"), ("conditional", "conditional_change")):
            np.testing.assert_allclose(sum(out[f"{a}-{b}", change] for a, b in steps[:2]),
                                       out[high, single] - out[low, single], atol=1e-14)
    if ("S", "T") in scores:
        for a, b in (("S", "T5"), ("T0", "T6"), ("T4g", "T6"), ("T3", "S"), ("T3", "X"), ("X", "S")):
            if (a, "T") in scores and (b, "T") in scores:
                out[f"{a}-{b}", "temporal"] = diff(scores[a, "T"], scores[b, "T"])
        out["T5-S", "I_composite"] = diff(out["T5", "conditional"], out["S", "conditional"])
    return out


def hgb_sensitivities(panel, labels, directory):
    """Delete groups only at scoring time. Never change or refit their models."""
    rows = []
    for omitted in [None, *range(5)]:
        block = panel if omitted is None else panel.loc[panel.fold != omitted]
        sampler = TileDraws(block.level2, block.tile_id, labels, n_boot=N_BOOT)
        high, low = [sampler.score(block[col("HGB", "annual", p, "T", 20261210)])
                     for p in ("T4g", "T1")]
        result = summarize(high - low)
        rows.append(dict(excluded_group="none" if omitted is None else str(omitted),
                         n_segments=len(block), n_tiles=sampler.n_tiles,
                         **{k: result[k] for k in ("estimate", "lo", "hi")}))
    influence = pd.DataFrame(rows)
    influence.to_csv(directory / "hgb_leave_group.csv", index=False)
    crops = []
    for mode in MODES:
        for protocol in ("T1", "T4g", "T4d"):
            key = col("HGB", mode, protocol, "TH", 20261210)
            if key not in panel:
                continue
            for label in labels:
                high, low = [class_f1(panel.level2.to_numpy(), panel[col("HGB", mode, protocol, rep, 20261210)]
                                      .to_numpy(), label) for rep in ("TH", "TM")]
                crops.append(dict(cutoff=mode, protocol=protocol, level2=label, n=(panel.level2 == label).sum(),
                                  f1_hsi=high, f1_simulated_msi=low, conditional_gain=high-low))
    pd.DataFrame(crops).to_csv(directory / "hgb_class_gains.csv", index=False)
    return influence


def evaluate(panel, labels, controls, directory, *, complete=False):
    manifest = pd.read_csv(ROOT / "outputs/revision/spatial_fold_manifest.csv").set_index("tile")
    if not panel.segment_id.is_unique or panel[INDEX].isna().any().any():
        raise ValueError("invalid common segment key")
    np.testing.assert_array_equal(panel.fold, panel.tile_id.map(manifest.fold))
    if (len(panel), panel.tile_id.nunique(), panel.window.nunique()) != (66981, 31, 2457):
        raise ValueError("unexpected coverage")
    y, tile, fold = panel.level2.to_numpy(), panel.tile_id.to_numpy(), panel.fold.to_numpy()
    sampler = TileDraws(y, tile, labels, n_boot=N_BOOT)
    groups, fold_rows, all_rows, individual = {}, [], [], []
    for model, mode, protocol, seeds, reps in specifications(controls, complete=complete):
        data = groups.setdefault((model, mode), {})
        for rep in reps:
            data[protocol, rep] = np.stack([sampler.score(panel[col(model, mode, protocol, rep, seed)].to_numpy())
                                            for seed in seeds])
        if model != "Transformer":
            continue
        for s in seeds:
            for j in range(5):
                test = fold == j
                scores = {rep: macro_f1(y[test], panel[col(model, mode, protocol, rep, s)].to_numpy()[test], labels)
                          for rep in reps}
                if "TM" in scores:
                    scores.update(conditional=scores["TH"] - scores["TM"], view=scores["TM"] - scores["T"],
                                  total=scores["TH"] - scores["T"])
                fold_rows.append(dict(cutoff=mode, protocol=protocol, seed=s, fold=j, n=int(test.sum()),
                                      n_labels=len(np.intersect1d(y[test], labels)), **scores))
    for (model, mode), data in groups.items():
        for (quantity, measure), effects in contrasts(data).items():
            key = dict(model=model, cutoff=mode, protocol=quantity, measure=measure)
            all_rows.append({**key, **summarize(effects)})
            if model == "Transformer":
                for seed, row in zip((42,) if quantity == "T3" and not complete else SEEDS, effects, strict=True):
                    individual.append({**key, "seed": seed, **summarize(row)})
    results = pd.DataFrame(all_rows)
    if results.duplicated(["model", "cutoff", "protocol", "measure"]).any():
        raise ValueError("non-unique result key")
    results.to_csv(directory / "estimates.csv", index=False)
    pd.DataFrame(individual).to_csv(directory / "transformer_by_seed.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(directory / "transformer_folds.csv", index=False)
    influence = hgb_sensitivities(panel, labels, directory)
    main = results.query("model == 'HGB' and cutoff == 'annual' and protocol == 'T4g-T1' and measure == 'temporal'")
    np.testing.assert_allclose(influence.loc[[0], ["estimate", "lo", "hi"]],
                               main[["estimate", "lo", "hi"]], rtol=0, atol=1e-12)
    print(results[results.measure.isin(["conditional", "I_density", "temporal", "conditional_change"])].to_string(index=False))
    return results


def verify_intervals(table, directory):
    """Cross-check the original resampling implementation, including sign."""
    previous = OUT / "temporal_support_diagnostics.json"
    if previous.is_file():
        rows = json.loads(previous.read_text(encoding="utf-8"))["density_delta_leave_group"]
        np.testing.assert_allclose(pd.read_csv(directory / "hgb_leave_group.csv")[["estimate", "lo", "hi"]],
                                   [[r["estimate"], *r["ci95"]] for r in rows], rtol=0, atol=1e-11)
    reference = {
        "temporal_gain_all_valid_minus_one_per_month": ("T4g-T1", "temporal"),
        "conditional_gain_low_density_minus_high_density": ("T1-T4g", "I_density"),
        "archive_monthly_minus_reconstructed_monthly": ("T0-T6", "temporal"),
        "all_valid_bins_minus_monthly_pixel_composite": ("T4g-T6", "temporal"),
        "shared_scenes_minus_pixel_composite": ("S-T5", "temporal"),
        "conditional_gain_composite_minus_shared_scenes": ("T5-S", "I_composite"),
    }
    indexed = table[table.model == "HGB"].set_index(["cutoff", "protocol", "measure"])
    for row in json.loads((OUT / "endpoints.json").read_text(encoding="utf-8")):
        value = indexed.loc[(row["cutoff"], *reference[row["contrast"]])]
        np.testing.assert_allclose([value.estimate, value.lo, value.hi],
                                   [row["estimate"], *row["ci95"]], rtol=0, atol=1e-11)
    individual = pd.read_csv(directory / "transformer_by_seed.csv").set_index(
        ["cutoff", "protocol", "measure", "seed"])
    for row in pd.read_csv(OUT / "transformer_conditional_gains.csv").itertuples():
        protocol = {T1: "T1", T4: "T4g", "I_density_low_minus_high": "T1-T4g"}[row.protocol]
        measure = "I_density" if protocol == "T1-T4g" else "conditional"
        value = individual.loc[(row.cutoff, protocol, measure, row.seed)]
        np.testing.assert_allclose([value.estimate, value.lo, value.hi],
                                   [row.conditional_gain, row.conditional_ci95_low, row.conditional_ci95_high],
                                   rtol=0, atol=1e-11)
    print("Verified original paired HGB endpoints and per-seed Transformer intervals.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--base-only", action="store_true", help="Audit original fits separately.")
    mode.add_argument("--from-panel", action="store_true", help="Recompute without raw inputs or refitting.")
    args = parser.parse_args()
    if (AUDIT / "extent.csv").exists() and not args.base_only:
        if not args.from_panel:
            parser.error("Released panel protected. Use --from-panel or rebuild in a separate working copy.")
        from score_sampling import replay
        return replay(AUDIT)
    directory = AUDIT / ("base" if args.base_only else "recomputed") if args.base_only or args.from_panel else AUDIT
    directory.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ROOT / "outputs/revision/revision_results.json").read_text(encoding="utf-8"))
    labels = np.array(protocol["protocol"]["well_supported"]["ids"])
    if args.from_panel:
        panel = pd.read_parquet(PANEL)
        np.testing.assert_array_equal(labels, json.loads((AUDIT / "labels.json").read_text(encoding="utf-8")))
        pd.testing.assert_frame_equal(panel[INDEX], pd.read_parquet(AUDIT / "segment_index.parquet")[INDEX],
                                      check_index_type=False)
    else:
        panel = make_panel(not args.base_only, labels)
        panel.to_parquet(directory / PANEL.name, compression="zstd", index=False)
        (directory / "labels.json").write_text(json.dumps(labels.tolist()), encoding="utf-8")
    results = evaluate(panel, labels, not args.base_only, directory)
    if not args.from_panel:
        verify_intervals(results, directory)
    else:
        pd.testing.assert_frame_equal(results, pd.read_csv(AUDIT / "estimates.csv"), atol=1e-11, rtol=0)
        for name in ("transformer_folds.csv", "transformer_by_seed.csv", "hgb_leave_group.csv", "hgb_class_gains.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(directory / name), pd.read_csv(AUDIT / name),
                                          atol=1e-11, rtol=0)
        print("Reproduced estimates, SDs, intervals, seed/fold, class and leave-group results.")


if __name__ == "__main__":
    main()
