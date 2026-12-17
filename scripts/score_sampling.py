"""Complete-panel scoring, joint cutoff contrasts and support diagnostics.

The default is an offline replay of the released held-out predictions.
--build is for a separate working copy with the original and additional fits.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from agrihsi.density_audit import SEEDS, TileDraws, summarize
from agrihsi.metrics import macro_f1
from agrihsi.sampling import INPUTS, PERIODS, gain_shift, metrics, support_counts, t3_jobs
from score_density_audit import (AUDIT, INDEX, N_BOOT, OUT, ROOT, col, evaluate, prediction,
                                specifications, verify_intervals)

R4 = OUT / "r4"
RUNS = {"HGB": (20261210,), "Transformer": SEEDS}
PROTOCOLS = {"HGB": ("T0", "T1", "T2", "T3", "T3f", "T4g", "T4d"),
             "Transformer": ("T1", "T3", "T4g", "T4d")}
CORE = ("estimates.csv", "transformer_by_seed.csv", "transformer_folds.csv",
        "hgb_class_gains.csv", "hgb_leave_group.csv")
TABLES = (*CORE, "extent.csv", "support_by_fold.csv", "evaluation_sets.csv", "label_scores.csv",
          "label_scores_by_seed.csv", "sampling_influence.csv", "coverage_gains.csv")


def combine():
    """Check every old vector against its original file and add only the 20 new vectors."""
    if (AUDIT / "extent.csv").exists():
        raise RuntimeError("Do not rebuild on top of the distributed reference panel.")
    panel = pd.read_parquet(AUDIT / "oof_panel.parquet")
    for model, cut, p, seeds, reps in specifications(True):
        for s in seeds:
            for rep in reps:
                ref = prediction(model, cut, p, s, rep, panel.fold.to_numpy())
                np.testing.assert_array_equal(ref, panel[col(model, cut, p, rep, s)])
    fits = R4 / "predictions"
    locks = [json.loads((fits / f"{m}_inputs.json").read_text()) for m in ("transformer", "hgb")]
    if locks[0] != locks[1]:
        raise ValueError("training inputs differ between classifiers")
    for f in ("segment_index.parquet", "daily_inputs.parquet", "selected_dates.parquet"):
        with (AUDIT / f).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != locks[0][f]:
                raise ValueError(f"changed inputs: {f}")
    jobs = [("Transformer", cut, "T3", s, rep) for cut, s, rep in t3_jobs()]
    jobs.extend(("HGB", cut, "T3f", 20261210, rep) for cut in PERIODS for rep in INPUTS)
    labels = read_labels()
    for model, cut, p, s, rep in jobs:
        key = col(model, cut, p, rep, s)
        if key in panel:
            raise ValueError("duplicate control " + key)
        file = fits / f"{model.lower()}_{cut}_{p}_{rep}_{s}.npy"
        info = json.loads(file.with_suffix(".json").read_text())
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"] or info["n"] != len(panel):
                raise ValueError("incomplete fit " + key)
        x = np.load(file)
        np.testing.assert_allclose(macro_f1(panel.level2.to_numpy(), x, labels), info["macro_f1"], atol=1e-13)
        panel[key] = x
    return panel


def read_labels():
    return np.asarray(json.loads((AUDIT / "labels.json").read_text()), dtype=int)


def label_sets(panel, labels):
    """Use exactly the old archive labels; infer actual support before looking at any scores."""
    base = ROOT / "outputs"
    cfg = json.loads((base / "revision/revision_results.json").read_text(encoding="utf-8"))
    rule = cfg["protocol"]["class_rule_train"]
    np.testing.assert_array_equal(labels, cfg["protocol"]["well_supported"]["ids"])
    crops = sorted(r["id"] for r in cfg["summary"]["per_class"]
                   if r["level1"] in {"arable_crops", "permanent_crops_perennial"})
    with np.load(base / "revision/oof_predictions.npz") as saved:
        y, fold = saved["y"], saved["fold"]
        archive = [k for k in labels if min(np.count_nonzero((fold != i) & (y == k)) for i in range(5)) >= rule]
    prev = json.loads((base / "revision6/round6.json").read_text(encoding="utf-8"))
    np.testing.assert_array_equal(archive, prev["french_support"]["common_class_ids"])
    support = support_counts(panel, labels)
    smallest = support.groupby("label")[["outer", "fit"]].min()
    sets = {"primary": labels.tolist(), "archive": archive,
            "outer": smallest.index[smallest.outer >= rule].tolist(),
            "common": smallest.index[smallest.fit >= rule].tolist(), "crops": crops}
    if not set(sets["common"]) <= set(sets["outer"]) <= set(labels) or not set(crops) <= set(labels):
        raise ValueError("non-nested training support")
    spec = pd.DataFrame([dict(tier=key, labels=" ".join(map(str, ids)), k=len(ids),
                              reference_n=panel.level2.isin(ids).sum(), scored_n=len(panel))
                         for key, ids in sets.items()])
    return sets, support, spec


def label_scores(panel, sets, support):
    rows = []
    truth = panel.level2.to_numpy()
    for model, cut, p, seeds, reps in specifications(True, complete=True):
        support_key = "outer" if model == "HGB" else "fit"
        for s in seeds:
            for rep in reps:
                v = panel[col(model, cut, p, rep, s)].to_numpy()
                for j, table in support.groupby("fold"):
                    excluded = table.loc[table[support_key] < 50, "label"]
                    if np.isin(v[panel.fold == j], excluded).any():
                        raise ValueError(f"prediction in untrained primary label: {model} {p} {j}")
                rows.append(dict(model=model, cutoff=cut, protocol=p, seed=s, input=rep,
                                 **metrics(truth, v, sets)))
    scores = pd.DataFrame(rows)
    keys = ["model", "cutoff", "protocol", "input"]
    means = scores.drop(columns="seed").groupby(keys, sort=False, as_index=False).mean()
    return means, scores


def score_matrix(panel, draw, model, cut, p, *, equal=False):
    def score(key):
        if not equal:
            return draw.score(panel[key].to_numpy())
        # This is the unweighted mean of tile-specific macro-F1s, not a
        # weighted confusion matrix or the mean of acquisition-group scores.
        truth, pred = panel.level2.to_numpy(), panel[key].to_numpy()
        local = [macro_f1(truth[ii], pred[ii], draw.labels)
                 for ii in panel.groupby("tile_id", sort=True).indices.values()]
        if not np.isfinite(local).all():
            raise ValueError("tile with no evaluation labels")
        return np.array([np.mean(local)])

    return {rep: np.stack([score(col(model, cut, p, rep, s)) for s in RUNS[model]])
            for rep in INPUTS}


def effects(delta, model):
    if delta.shape[1] == 1:
        stat = dict(estimate=delta[:, 0].mean(), lo=np.nan, hi=np.nan, n_seeds=len(delta),
                    sd=delta[:, 0].std(ddof=1) if len(delta) > 1 else np.nan)
    else:
        stat = summarize(delta)
    if model == "Transformer":
        stat.update({f"seed_{seed}": value for seed, value in zip(SEEDS, delta[:, 0], strict=True)})
    return stat


def extent(panel, draw, model, p):
    annual, limited = [score_matrix(panel, draw, model, cut, p) for cut in PERIODS]
    contrast = gain_shift(limited, annual)
    return dict(model=model, protocol=p, n=len(panel), tiles=draw.n_tiles,
                annual=(annual["TH"] - annual["TM"])[:, 0].mean(),
                enmap=(limited["TH"] - limited["TM"])[:, 0].mean(), **effects(contrast, model))


def evaluate_scope(panel, labels, model, cut, name, *, equal=False, boot=False, details=None):
    draw = TileDraws(panel.level2, panel.tile_id, labels, n_boot=N_BOOT if boot and not equal else 0)
    meta = dict(model=model, cutoff=cut, scope=name, n=len(panel), tiles=draw.n_tiles,
                k=len(np.intersect1d(panel.level2, labels)))
    scores = {}
    for p in (("T1", "T3", "T4g", "T4d") if details is not None else ("T4g", "T4d")):
        values = score_matrix(panel, draw, model, cut, p, equal=equal)
        scores[p] = values
        if details is not None:
            details.append(dict(**meta, protocol=p, T=values["T"][:, 0].mean(),
                                **effects(values["TH"] - values["TM"], model)))
    g, d = scores["T4g"], scores["T4d"]
    delta = effects(d["T"] - g["T"], model)
    return dict(**meta, gain_g=(g["TH"] - g["TM"])[:, 0].mean(), gain_d=(d["TH"] - d["TM"])[:, 0].mean(),
                temporal=delta["estimate"], temporal_lo=delta["lo"], temporal_hi=delta["hi"],
                **effects(gain_shift(d, g), model))


def influence(panel, sets, coverage):
    """Delete only at scoring time. Every contrast within a scope uses exactly the same subjects."""
    pd.testing.assert_frame_equal(panel[["segment_id", "tile_id", "fold"]],
                                  coverage[["segment_id", "tile_id", "fold"]], check_index_type=False)
    large = panel.fold.value_counts().idxmax()
    n_tile = panel.groupby("tile_id").level2.transform("size")
    rows, diagnostics = [], []
    for cut in PERIODS:
        c, v = coverage[f"{cut}_min_C"], coverage[f"{cut}_min_V"]
        scopes = {"pooled": panel, "C90": panel[c >= .90], "V80": panel[v >= .80],
                  "full": panel[c >= 1 - 1e-6], "equal31": panel, "equal100": panel[n_tile >= 100]}
        for j in range(5):
            scopes[f"group{j}"] = panel[panel.fold == j]
            scopes[f"omit{j}"] = panel[panel.fold != j]
        for model in RUNS:
            for name, block in scopes.items():
                detail = name in ("pooled", "C90", "V80", "full")
                rows.append(dict(tier="primary", **evaluate_scope(
                    block, sets["primary"], model, cut, name, equal=name.startswith("equal"),
                    boot=detail or name.startswith("omit"), details=diagnostics if detail else None)))
            for name in ("pooled", f"omit{large}"):
                rows.append(dict(tier="common", **evaluate_scope(
                    scopes[name], sets["common"], model, cut, name, boot=True)))
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def audit(panel, reference, folder):
    old = pd.read_parquet(AUDIT / "segment_index.parquet")
    pd.testing.assert_frame_equal(panel[INDEX], old[INDEX], check_index_type=False)
    columns = [col(m, t, p, rep, s) for m, t, p, runs, reps in specifications(True, complete=True)
               for s in runs for rep in reps]
    if not panel.columns.is_unique or set(panel) != set(INDEX + columns) or panel.isna().any().any():
        raise ValueError("the complete prediction panel is required")
    labels = read_labels()
    sets, support, spec = label_sets(panel, labels)
    scores, seed_scores = label_scores(panel, sets, support)
    results = evaluate(panel, labels, True, folder, complete=True)
    draw = TileDraws(panel.level2, panel.tile_id, labels, n_boot=N_BOOT)
    joint = pd.DataFrame([extent(panel, draw, model, p) for model, ps in PROTOCOLS.items() for p in ps])
    for row in joint.itertuples():
        r = results[(results.model == row.model) & (results.protocol == row.protocol)
                    & (results.measure == "conditional")].set_index("cutoff")
        np.testing.assert_allclose(r.loc[list(PERIODS), "estimate"], [row.annual, row.enmap], rtol=0, atol=1e-12)
        np.testing.assert_allclose(row.enmap - row.annual, row.estimate, atol=1e-12)
    print("Joint cutoff estimates verified; computing group and coverage sensitivity.", flush=True)
    group, coverage = influence(panel, sets, pd.read_parquet(reference / "coverage_by_segment.parquet"))
    for name, table in zip(TABLES[len(CORE):], [joint, support, spec, scores, seed_scores, group, coverage], strict=True):
        table.to_csv(folder / name, index=False)
    return results


def replay(reference):
    dest = reference / "recomputed"
    dest.mkdir(parents=True, exist_ok=True)
    table = audit(pd.read_parquet(reference / "oof_panel.parquet"), reference, dest)
    for name in TABLES:
        pd.testing.assert_frame_equal(pd.read_csv(dest / name), pd.read_csv(reference / name),
                                      rtol=0, atol=1e-11)
    print(f"Replayed {len(table)} estimates, all cutoff, support, coverage, group and seed/fold records.")


def build():
    panel = combine()
    with TemporaryDirectory(dir=R4) as temp:
        folder = Path(temp)
        panel.to_parquet(folder / "oof_panel.parquet", index=False, compression="zstd")
        current = audit(panel, R4, folder)
        verify_intervals(current, folder)
        # T3 42 was previously exploratory. All other estimates must be unchanged.
        keys = ["model", "cutoff", "protocol", "measure"]
        previous = pd.read_csv(AUDIT / "estimates.csv")
        previous = previous[~((previous.model == "Transformer") & (previous.protocol == "T3"))]
        old = previous.set_index(keys)
        pd.testing.assert_frame_equal(old, current.set_index(keys).loc[old.index], rtol=0, atol=1e-11)
        for name in (*TABLES, "oof_panel.parquet"):
            (folder / name).replace(R4 / name)
    print("Frozen full panel", panel.shape, "verified estimates", len(current))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Combine only after all model fits have completed.")
    parser.add_argument("--from-panel", action="store_true", help="Replay the published predictions (default).")
    options = parser.parse_args()
    if options.build and options.from_panel:
        parser.error("choose one input")
    if options.build:
        build()
    else:
        replay(AUDIT if (AUDIT / "extent.csv").exists() else R4)
