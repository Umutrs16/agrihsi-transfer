"""Audit envelope provenance, primary-sample selection and paired translations.

All inputs are local. No classifier output is used to choose a coordinate,
scene, window or translation. Supplied vector labels are not ground control.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from agrihsi.density_audit import OFFSETS, paired_offsets, rank_offsets
from agrihsi.labels import LEVEL2_NAMES, load_hierarchy
from agrihsi.round3 import primary_mask
from agrihsi.temporal_density import FULL_EDGE_TOLERANCE_M, S2_BANDS, acquisition_key
from prepare_density_audit import AUDIT, OUT, PROJECT

DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))
CHANGE = "2022-01-25"


def origin_audit(headers, tolerance):
    h = headers.copy()
    h["key"] = h.window.map(lambda name: "{}T{}Z_{:03d}_{}".format(*acquisition_key(name)))
    h["full"] = (abs(h.xmax - h.xmin - 1920) <= tolerance) & (abs(h.ymax - h.ymin - 1920) <= tolerance)
    h["ox"] = (h.xmin - 30 * h.x).where(h.full)
    h["oy"] = (h.ymax + 30 * h.y).where(h.full)
    group = h.groupby("key", sort=True)
    acq = group.agg(n_headers=("window", "size"), n_full=("full", "sum"), ox=("ox", "first"), oy=("oy", "first"))
    for axis in ("x", "y"):
        col = group["o" + axis]
        acq["spread_" + axis] = col.max() - col.min()
    acq["reason"] = np.select([
        acq.n_full.eq(0), (acq.spread_x > tolerance) | (acq.spread_y > tolerance)
    ], ["no_edge", "conflict"], default="retained")
    h["reason"] = h.key.map(acq.reason)
    left = h.key.map(acq.ox) + 30 * h.x
    top = h.key.map(acq.oy) - 30 * h.y
    outside = ((h.xmin < left - tolerance) | (h.xmax > left + 1920 + tolerance)
               | (h.ymax > top + tolerance) | (h.ymin < top - 1920 - tolerance))
    h.loc[outside & h.reason.eq("retained"), "reason"] = "outside"
    acq.loc[acq.reason.ne("retained"), ["ox", "oy"]] = np.nan
    return h, acq


def held_out_edges(headers):
    """Predict each full header from the others, including conflicted groups.

    Compare the two grid spacings in H2Crop. This tests consistency with the
    released files, not absolute accuracy against independent ground control.
    """
    checks = []
    for key, block in headers[headers.full].groupby("key"):
        if len(block) < 2:
            continue
        edge = block[["xmin", "ymax"]].to_numpy(float)
        offsets = block[["x", "y"]].to_numpy(float) * [1, -1]
        result = pd.DataFrame({"key": key, "window": block.window, "other_headers": len(block)-1})
        for step in (10, 30):
            origins = edge - step * offsets
            other = np.stack([np.median(np.delete(origins, i, axis=0), axis=0) for i in range(len(block))])
            result[f"error_{step}_m"] = np.abs(origins - other).max(axis=1)
        checks.append(result)
    return pd.concat(checks, ignore_index=True)


def selection(cache, segments):
    names = cache["window"].astype(str)
    keep, _ = primary_mask(names)
    primary = pd.DataFrame({"window": names[keep], "tile": cache["tile"][keep].astype(str),
                            "year": cache["year"][keep], "level2": cache["level2"][keep],
                            "date": cache["date"][keep], "cache_row": np.flatnonzero(keep)})
    primary["retained"] = primary.cache_row.isin(segments.cache_row)
    fold = pd.read_csv(PROJECT / "outputs/revision/spatial_fold_manifest.csv").set_index("tile")
    primary["fold"] = primary.tile.map(fold.fold).astype(int)
    np.testing.assert_array_equal(primary.groupby("tile").size().sort_index(), fold.n_segments.sort_index())
    for name in ["window", "level2", "year", "fold"]:
        np.testing.assert_array_equal(primary.set_index("cache_row").loc[segments.cache_row, name], segments[name])
    source = pd.read_parquet(OUT / "window_origins.parquet")
    if not source.window.is_unique or not set(primary.window).issubset(source.window):
        raise ValueError("missing or duplicate shapefile header")
    h, acq = origin_audit(source, FULL_EDGE_TOLERANCE_M)
    np.testing.assert_array_equal(h.reason == "retained", h.usable)
    np.testing.assert_array_equal(h.full, h.full_edge)
    for axis in ("x", "y"):
        np.testing.assert_allclose(h.key.map(acq["o" + axis]), h["origin_" + axis], rtol=0, atol=1e-9, equal_nan=True)
    tol_rows = []
    for tol in (.01, .05, .10):
        alt, groups = origin_audit(source, tol)
        tol_rows.append(dict(tolerance_m=tol, full=int(alt.full.sum()), accepted=int(groups.reason.eq("retained").sum()),
                             usable=int(alt.reason.eq("retained").sum()), changed=int((alt.reason != h.reason).sum())))
    pd.DataFrame(tol_rows).to_csv(AUDIT / "origin_tolerances.csv", index=False)
    h["n_primary"] = h.window.map(primary.window.value_counts()).fillna(0).astype(int)
    h["primary"] = h.n_primary.gt(0)
    h["fold"] = h.tile.map(fold.fold)
    acq["primary_windows"] = h.groupby("key").primary.sum()
    acq["retained_windows"] = (h.primary & h.usable).groupby(h.key).sum()
    held_out = held_out_edges(h)
    for step in (10, 30):
        column = f"error_{step}_m"
        acq[f"max_loo_{step}_m"] = held_out.groupby("key")[column].max()
        print("spacing", step, "headers within tolerance", (held_out[column] <= FULL_EDGE_TOLERANCE_M).sum(),
              "of", len(held_out), "groups with all headers consistent",
              (acq[f"max_loo_{step}_m"] <= FULL_EDGE_TOLERANCE_M).sum(), flush=True)
    held_out.to_csv(AUDIT / "held_out_headers.csv", index=False)
    acq.to_csv(AUDIT / "acquisition_origins.csv")
    omitted = h.loc[h.primary & ~h.usable].copy()
    if set(omitted.window) != set(pd.read_csv(OUT / "windows_not_georeferenced.csv").window):
        raise ValueError("window exclusions do not reproduce")
    np.testing.assert_array_equal(primary.retained, primary.window.isin(h.loc[h.usable, "window"]))
    omitted[["window", "date", "tile", "year", "fold", "x", "y", "n_primary", "reason"]].sort_values(
        ["date", "tile", "window"]).to_csv(AUDIT / "excluded_windows.csv", index=False)
    omitted.groupby(["tile", "year", "date", "reason"], as_index=False).agg(
        windows=("window", "size"), segments=("n_primary", "sum")).to_csv(AUDIT / "excluded_groups.csv", index=False)
    hierarchy = load_hierarchy(PROJECT / "resources/cascade_labels.csv")
    for name in ("year", "level2", "tile", "fold"):
        table = primary.groupby(name).retained.agg(original="size", retained="sum")
        table["excluded"] = table.original - table.retained
        table["retention"] = table.retained / table.original
        for col in ("original", "retained", "excluded"):
            table[f"share_{col}"] = table[col] / table[col].sum()
        if name == "level2":
            raw = [hierarchy.name(2, i) for i in table.index]
            table["class_name"] = [LEVEL2_NAMES.get(x, x) for x in raw]
        table.sort_values("original", ascending=False).to_csv(AUDIT / f"composition_{name}.csv")
    primary.groupby(["year", "tile", "fold", "level2", "retained"]).size().to_csv(
        AUDIT / "composition_joint.csv", header=["n"])
    mapped = h.loc[h.primary & h.usable].copy()
    for zone, frame in mapped.groupby("utm_zone"):
        project = Transformer.from_crs(32600 + int(zone), 2154, always_xy=True)
        x, y = project.transform((frame.rect_xmin + frame.rect_xmax) / 2, (frame.rect_ymin + frame.rect_ymax) / 2)
        mapped.loc[frame.index, "east_km"] = np.asarray(x) / 1000
        mapped.loc[frame.index, "north_km"] = np.asarray(y) / 1000
    mapped[["window", "tile", "year", "fold", "n_primary", "east_km", "north_km"]].to_csv(
        AUDIT / "window_centres_lambert93.csv", index=False)
    good = acq[acq.reason == "retained"]
    print("acquisitions", acq.reason.value_counts().to_dict(), "accepted n_full",
          good.n_full.describe().to_dict(), "single", int(good.n_full.eq(1).sum()), flush=True)
    print("excluded", omitted.groupby("reason").n_primary.agg(["size", "sum"]).to_dict(),
          "retained", len(mapped), "segments", int(primary.retained.sum()), flush=True)


def correlation(x, y):
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    usable = (x.std(axis=0) >= 1e-8) & (y.std(axis=0) >= 1e-8)
    if not usable.any():
        return np.nan
    xx, yy = x[:, usable], y[:, usable]
    return float(np.median((xx * yy).sum(axis=0) / np.sqrt((xx * xx).sum(axis=0) * (yy * yy).sum(axis=0))))


def translation_differences(windows):
    """One full-precision difference per planned position and matched window."""
    paired = windows[windows.analysis.eq("target_image")].copy()
    if paired.empty or paired.window.duplicated().any() or not paired.min_n.equals(paired.max_n):
        raise ValueError("paired window identifiers or translated supports do not agree")
    paired["r0"] = paired.zero
    out = paired.melt(id_vars=["window", "tile_id", "year", "min_n", "r0"], value_vars=list(OFFSETS),
                      var_name="offset", value_name="r").rename(columns={"min_n": "n"})
    out["delta"] = out.r - out.r0
    return out


def spatial_offsets(segments, stored, archive_dates):
    sample = pd.read_csv(OUT / "georeference_validation_sample.csv")
    exports = pd.concat([pd.read_csv(p) for p in sorted((OUT / "s2_tables").glob("H2CropS2shift_*.csv"))],
                        ignore_index=True)
    same_date = exports[exports.s2_date == exports.target_date].copy()
    same_date = same_date.loc[np.isfinite(same_date[list(S2_BANDS)].to_numpy()).all(axis=1)]
    strict = paired_offsets(exports, sample)
    manifest = sample.set_index("window")[["tile_id", "year", "s2_date", "image_id"]]
    rows = pd.Series(segments.index, index=segments.segment_id)
    counts = exports[exports.s2_date.eq(exports.target_date)].groupby("window").image_id.nunique()
    tables = []
    statistics = {}
    for analysis, frame in (("date_only", same_date), ("target_image", strict)):
        frame = frame.reset_index(drop=True)
        idx = frame.parent_id.map(rows).to_numpy(int)
        months = frame.s2_date.str[5:7].astype(int).to_numpy() - 1
        np.testing.assert_array_equal(segments.window.to_numpy()[idx], frame.window)
        np.testing.assert_array_equal(archive_dates[idx, months], frame.s2_date.str.replace("-", "").astype(int))
        x, y = frame[list(S2_BANDS)].to_numpy(float), stored[idx, months]
        if not np.isfinite(y).all():
            raise ValueError("non-finite stored target reflectance")
        records = []
        for (window, offset), ids in frame.groupby(["window", "offset"]).indices.items():
            records.append(dict(window=window, offset=offset, n=len(ids), r=correlation(x[ids], y[ids])))
        results = pd.DataFrame(records)
        matrix = results.pivot(index="window", columns="offset", values="r")[list(OFFSETS)]
        if set(matrix.index) != set(manifest.index):
            raise ValueError("incomplete set of exported windows")
        if analysis == "date_only" and (OUT / "georeference_shift_scores.csv").exists():
            old = pd.read_csv(OUT / "georeference_shift_scores.csv").pivot(
                index="window", columns="offset", values="correlation")
            np.testing.assert_allclose(old.loc[matrix.index, matrix.columns], matrix, rtol=0, atol=1e-10)
        panel = manifest.join(matrix).join(rank_offsets(matrix))
        panel["min_n"] = results.groupby("window").n.min()
        panel["max_n"] = results.groupby("window").n.max()
        panel["same_date_images"] = counts
        panel["analysis"] = analysis
        tables.append(panel)
        subsets = [(analysis, panel)]
        if analysis == "target_image":
            if not panel.min_n.equals(panel.max_n):
                raise ValueError("translation changed paired support")
            subsets.append(("complete_eight", panel[panel.min_n.eq(8)]))
        for name, block in subsets:
            margin = block.zero_minus_best_shift
            statistics[name] = dict(
                n=len(block), n_tiles=int(block.tile_id.nunique()), n_first=int(margin.gt(0).sum()),
                n_second=int((block.zero_rank.eq(2) & ~block.tie_at_zero).sum()),
                n_tie=int(block.tie_at_zero.sum()), n_multiscene=int(block.same_date_images.gt(1).sum()),
                median_margin=float(margin.median()), q25_margin=float(margin.quantile(.25)),
                q75_margin=float(margin.quantile(.75)), median_abs_margin=float(margin.abs().median()),
                median_r=block[list(OFFSETS)].median().to_dict(),
                median_delta=block[list(OFFSETS)].sub(block.zero, axis=0).median().to_dict())
    windows = pd.concat(tables).reset_index()
    windows.to_csv(AUDIT / "offset_windows.csv", index=False)
    translation_differences(windows).to_csv(AUDIT / "offset_pairs.csv", index=False)
    members = strict.loc[strict.offset.eq("zero"), ["window", "parent_id"]]
    members.rename(columns={"parent_id": "segment_id"}).to_csv(AUDIT / "offset_membership.csv", index=False)
    windows["zero_best"] = windows.zero_minus_best_shift.gt(0)
    windows["zero_second"] = windows.zero_rank.eq(2) & ~windows.tie_at_zero
    windows["complete"] = windows.min_n.eq(8) & windows.max_n.eq(8)
    windows.groupby(["analysis", "tile_id", "year"]).agg(
        n=("window", "size"), n_first=("zero_best", "sum"), n_second=("zero_second", "sum"),
        n_tie=("tie_at_zero", "sum"), n_complete=("complete", "sum"),
        median_zero=("zero", "median"), median_margin=("zero_minus_best_shift", "median")
    ).to_csv(AUDIT / "offset_by_tile_year.csv")
    (AUDIT / "offset_summary.json").write_text(json.dumps(statistics, indent=2, allow_nan=False), encoding="utf-8")
    for name, row in statistics.items():
        print(name, {k: v for k, v in row.items() if not isinstance(v, dict)}, "zero", row["median_r"]["zero"], flush=True)


def same_day(segments, stored, archive_dates):
    """One clear granule per date using exactly the same tie rule as the model."""
    daily = pd.read_parquet(AUDIT / "daily_inputs.parquet")
    row = daily.row.to_numpy()
    stamp = daily.s2_date.str.replace("-", "", regex=False).to_numpy(int)
    month = (stamp // 100) % 100 - 1
    use = stamp == archive_dates[row, month]
    ref = stored[row[use], month[use]]
    observed = daily.loc[use, list(S2_BANDS)].to_numpy(float)
    pairs = daily.loc[use, ["row", "s2_date", "scene"]].reset_index(drop=True)
    pairs["window"] = segments.window.to_numpy()[row[use]]
    if pairs.duplicated(["row", "s2_date"]).any() or not np.isfinite(ref).all():
        raise ValueError("ambiguous or missing archived month")
    residual = observed - ref
    pairs["bias"] = np.median(residual, axis=1)
    pairs["rmse"] = np.sqrt(np.mean(residual ** 2, axis=1))
    norm = np.linalg.norm(observed, axis=1) * np.linalg.norm(ref, axis=1)
    cosine = np.divide((observed * ref).sum(axis=1), norm, out=np.full(len(norm), np.nan), where=norm > 0)
    pairs["sam"] = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    grouped = pairs.groupby(["window", "s2_date"], sort=True)
    comparison = grouped.agg(n=("row", "size"), bias=("bias", "median"), rmse=("rmse", "median"), sam=("sam", "median"))
    comparison["r"] = [correlation(observed[idx], ref[idx]) if len(idx) >= 8 else np.nan
                       for idx in (grouped.indices[key] for key in comparison.index)]
    comparison = comparison.reset_index()
    comparison.to_csv(AUDIT / "same_day_windows.csv", index=False)
    by_period = {}
    for name, block in (("all", comparison), ("before", comparison[comparison.s2_date < CHANGE]),
                        ("since", comparison[comparison.s2_date >= CHANGE])):
        by_period[name] = dict(windows=block.window.nunique(), window_dates=len(block),
                               pairs=int(block.n.sum()), n_r=int(block.r.notna().sum()),
                               bias=block.bias.median(), shifted_bias=(block.bias + .1).median(),
                               rmse=block.rmse.median(), sam=block.sam.median(), r=block.r.median())
    (AUDIT / "radiometry.json").write_text(json.dumps(by_period, indent=2, allow_nan=False), encoding="utf-8")
    print("radiometry", by_period, flush=True)


def main():
    segments = pd.read_parquet(AUDIT / "segment_index.parquet")
    with np.load(DATA / "cache/parcels.npz") as cache:
        selection(cache, segments)
        stored = cache["s2_30"][segments.cache_row.to_numpy()].astype(float)
    with np.load(PROJECT / "outputs/revision/window_metadata.npz") as meta:
        lookup = pd.Index(meta["window"].astype(str)).get_indexer(segments.window)
        if (lookup < 0).any():
            raise ValueError("missing date metadata")
        dates = meta["s2_date"][lookup]
    spatial_offsets(segments, stored, dates)
    same_day(segments, stored, dates)


if __name__ == "__main__":
    main()
