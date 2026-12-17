"""Offline verification of the fixed scenes, chosen dates, geometry and counts.

Run with PYTHONPATH=src. No Earth Engine, spectra or fitted models are needed.
--save-selections materialises the T1/T2/T3/X choices from valid membership.
"""

import argparse
from collections import Counter
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from agrihsi.density_audit import (OFFSETS, T1, T2, T3, calendar_from_counts,
                                  matched_indices, rank_offsets, scene_id)
from agrihsi.temporal_density import select_nested
from prepare_density_audit import AUDIT, OUT


def validate_shared(counts):
    keys = ["tile_id", "year", "s2_date", "joined_id"]
    if counts.duplicated(keys).any() or not counts.scene.equals(counts.joined_id.map(scene_id)):
        raise ValueError("non-unique or incorrectly decoded image IDs")
    calendar = calendar_from_counts(counts.rename(columns={"joined_id": "image_id"}))
    frozen = counts.loc[counts.shared_calendar, keys]
    if set(calendar.drop(columns="month").itertuples(index=False, name=None)) != set(
            frozen.itertuples(index=False, name=None)):
        raise ValueError("shared calendar differs from ranked eligible images")
    return calendar


def validate_counts(segments, support, checks, reference):
    for col in ["segment_id", "tile_id", "year", "level2", "fold"]:
        np.testing.assert_array_equal(segments[col], support[col])
    np.testing.assert_array_equal(segments.segment_id, reference.segment_id)
    np.testing.assert_array_equal(checks.S, reference.n_shared)
    np.testing.assert_array_equal(checks.X, reference.n_matched)
    np.testing.assert_array_equal(checks.S, checks.X)
    np.testing.assert_array_equal(checks.S_months, reference.months)
    np.testing.assert_array_equal(checks.S_months, support.shared_months)
    np.testing.assert_array_equal(checks.S, support.shared)
    for suffix in ("", "_enmap"):
        for col, source in (("T4g", "granules"), ("T4d", "dates")):
            np.testing.assert_array_equal(checks[col + suffix], support[source + suffix])
        np.testing.assert_array_equal(checks["T3" + suffix], checks["bins" + suffix])


def selected_windows(days):
    ranked = days.sort_values(["n", "s2_date"], ascending=[False, True])
    return ranked.drop_duplicates("window").groupby(["tile_id", "year"]).head(3)


def check_spatial():
    centres = pd.read_csv(AUDIT / "window_centres_lambert93.csv")
    excluded = pd.read_csv(AUDIT / "excluded_windows.csv")
    if not centres.window.is_unique or not excluded.window.is_unique or set(centres.window) & set(excluded.window):
        raise ValueError("overlapping or repeated windows")
    np.testing.assert_array_equal([len(centres), len(excluded), centres.n_primary.sum(),
                                   excluded.n_primary.sum(), centres.tile.nunique()], [2457, 53, 66981, 1028, 31])
    joint = pd.read_csv(AUDIT / "composition_joint.csv")
    for col in ("tile", "year", "fold", "level2"):
        totals = joint.groupby([col, "retained"]).n.sum().unstack(fill_value=0)
        observed = pd.read_csv(AUDIT / f"composition_{col}.csv").set_index(col).sort_index()
        np.testing.assert_array_equal(observed.index, totals.index)
        np.testing.assert_array_equal(observed.original, totals.sum(axis=1))
        for key, retained in (("retained", True), ("excluded", False)):
            np.testing.assert_array_equal(observed[key], totals[retained])
            np.testing.assert_allclose(observed["share_" + key], totals[retained] / totals[retained].sum())
    for retained, frame in ((True, centres), (False, excluded)):
        keys = ["tile", "year", "fold"]
        pd.testing.assert_series_equal(frame.groupby(keys).n_primary.sum(),
                                       joint[joint.retained == retained].groupby(keys).n.sum(), check_names=False)
    acq = pd.read_csv(AUDIT / "acquisition_origins.csv")
    loo = pd.read_csv(AUDIT / "held_out_headers.csv")
    np.testing.assert_array_equal([acq.n_headers.sum(), acq.n_full.sum(), len(loo), acq.reason.eq("retained").sum()],
                                  [16344, 11906, 11899, 199])
    for step in [10, 30]:
        errors = loo.groupby("key")[f"error_{step}_m"].max()
        np.testing.assert_allclose(acq[f"max_loo_{step}_m"], acq.key.map(errors), equal_nan=True)
    table = pd.read_csv(AUDIT / "offset_windows.csv", float_precision="round_trip")
    summary = json.loads((AUDIT / "offset_summary.json").read_text())
    selection = pd.read_csv(OUT / "georeference_validation_sample.csv")
    days = pd.read_csv(AUDIT / "same_day_windows.csv")
    ranked = selected_windows(days.merge(centres.rename(columns={"tile": "tile_id"}), on="window",
                                         validate="many_to_one"))
    keys = ["window", "tile_id", "year", "s2_date"]

    def sorted_keys(frame, cols):
        return frame[cols].sort_values("window").reset_index(drop=True)

    pd.testing.assert_frame_equal(sorted_keys(selection, keys), sorted_keys(ranked, keys))
    keys.append("image_id")
    if set(table.analysis) != {"date_only", "target_image"}:
        raise ValueError("missing offset analysis")
    for analysis, data in table.groupby("analysis"):
        pd.testing.assert_frame_equal(sorted_keys(selection, keys), sorted_keys(data, keys))
        rank = rank_offsets(data[list(OFFSETS)])
        for key in ("zero_rank", "tie_at_zero", "best_shift"):
            np.testing.assert_array_equal(rank[key], data[key])
        np.testing.assert_allclose(rank.zero_minus_best_shift, data.zero_minus_best_shift, atol=1e-14, rtol=0)
        groups = [(analysis, data)]
        if analysis == "target_image":
            np.testing.assert_array_equal(data.min_n, data.max_n)
            members = pd.read_csv(AUDIT / "offset_membership.csv")
            segments = pd.read_parquet(AUDIT / "segment_index.parquet", columns=["window", "segment_id"])
            if not members.segment_id.is_unique or len(members.merge(segments)) != len(members):
                raise ValueError("shift membership is not a subset of the segment panel")
            np.testing.assert_array_equal(data.window.map(members.window.value_counts()), data.min_n)
            long = pd.read_csv(AUDIT / "offset_pairs.csv", float_precision="round_trip")
            matrix = long.pivot(index="window", columns="offset", values="r")
            pd.testing.assert_frame_equal(matrix.loc[:, list(OFFSETS)],
                                          data.set_index("window")[list(OFFSETS)].sort_index(),
                                          check_names=False, check_exact=True)
            by_window = data.set_index("window")
            for source, column in (("r0", "zero"), ("tile_id", "tile_id"), ("year", "year"), ("n", "min_n")):
                np.testing.assert_array_equal(long[source], long.window.map(by_window[column]))
            np.testing.assert_array_equal(long.delta, long.r - long.r0)
            groups.append(("complete_eight", data[data.min_n == 8]))
        for name, group in groups:
            info = summary[name]
            np.testing.assert_array_equal([len(group), group.zero_minus_best_shift.gt(0).sum(),
                                           (group.zero_rank.eq(2) & ~group.tie_at_zero).sum(), group.tie_at_zero.sum()],
                                          [info[k] for k in ("n", "n_first", "n_second", "n_tie")])
            np.testing.assert_allclose(group.zero_minus_best_shift.median(), info["median_margin"], atol=1e-14)
            for offset in OFFSETS:
                np.testing.assert_allclose(group[offset].median(), info["median_r"][offset], atol=1e-14)
                np.testing.assert_allclose((group[offset] - group.zero).median(), info["median_delta"][offset],
                                           atol=1e-14)
    radiometry = json.loads((AUDIT / "radiometry.json").read_text())
    before = days.s2_date < "2022-01-25"
    for name, block in (("all", days), ("before", days[before]), ("since", days[~before])):
        stats = radiometry[name]
        np.testing.assert_array_equal([len(block), block.n.sum(), block.r.count()],
                                      [stats["window_dates"], stats["pairs"], stats["n_r"]])
        for col in ("bias", "rmse", "sam", "r"):
            np.testing.assert_allclose(block[col].median(), stats[col], atol=1e-12)
    print("Verified sample composition, internal spacing checks, window selection, offset ranks and radiometry.")


def select_dates(records):
    """One row per segment and date; S can use a different granule from T4d."""
    dates = records[records.day_order == 0][["row", "s2_date", "scene", "by_enmap"]].copy()
    shared = records[records.shared][["row", "s2_date", "scene"]].rename(columns={"scene": "scheduled"})
    dates = dates.merge(shared, how="left", on=["row", "s2_date"], validate="one_to_one")
    dates = dates.sort_values(["row", "s2_date"]).reset_index(drop=True)
    dates["scheduled"] = dates.scheduled.fillna("")
    days = dates.s2_date.to_numpy()
    rows = dates.row.to_numpy()
    scheduled = dates.scheduled.ne("").to_numpy()
    cutoff = dates.by_enmap.to_numpy()
    bounds = np.r_[0, np.flatnonzero(np.diff(rows)) + 1, len(rows)]
    flags = np.zeros((len(dates), 7), bool)
    for a, b in zip(bounds[:-1], bounds[1:]):
        block = days[a:b]
        for start, valid in ((0, np.ones(b-a, bool)), (3, cutoff[a:b])):
            selected = select_nested(block, valid)
            for k, name in enumerate([T1, T2, T3]):
                flags[a:b, start + k][selected[name]] = True
            if start == 0:
                x = matched_indices(block, block[scheduled[a:b]], selected[T3])
                flags[a:b, 6][x] = True
    dates[["T1", "T2", "T3", "T1_enmap", "T2_enmap", "T3_enmap", "X"]] = flags
    return dates


def check_membership(save):
    counts = pd.read_csv(AUDIT / "scene_manifest.csv")
    calendar = validate_shared(counts)
    pd.testing.assert_frame_equal(calendar, pd.read_parquet(OUT / "t5_scene_manifest.parquet"), check_dtype=False)
    segments = pd.read_parquet(AUDIT / "segment_index.parquet")
    checks = pd.read_parquet(AUDIT / "observation_counts.parquet")
    reference = pd.read_parquet(AUDIT / "matched_support.parquet")
    validate_counts(segments, pd.read_parquet(AUDIT / "support.parquet"), checks, reference)
    totals = calendar.groupby(["tile_id", "year"]).size()
    np.testing.assert_array_equal(checks.scheduled, totals.reindex(pd.MultiIndex.from_frame(segments[["tile_id", "year"]])))
    summary = pd.read_csv(AUDIT / "observation_protocol_summary.csv").set_index("code")
    np.testing.assert_array_equal(checks.columns, summary.index)
    np.testing.assert_allclose(checks.mean(), summary["mean"])
    np.testing.assert_array_equal(checks.eq(0).sum(), summary.n_zero)
    np.testing.assert_allclose(checks.quantile([.25, .5, .75]).T, summary[["q25", "median", "q75"]])
    catalogue = {k: v.set_index("scene", verify_integrity=True)
                 for k, v in counts.groupby(["tile_id", "year"])}
    source = pq.ParquetFile(AUDIT / "valid_scene_membership.parquet")
    target = AUDIT / "selected_dates.parquet"
    existing = pq.ParquetFile(target) if target.is_file() else None
    if existing is not None and existing.num_row_groups != source.num_row_groups:
        raise ValueError("inconsistent numbers of stored batches")
    valid, first, seen = Counter(), Counter(), set()
    outputs = []
    for i in range(source.num_row_groups):
        block = source.read_row_group(i).to_pandas()
        ids = block.row.unique()
        keys = segments.iloc[ids][["tile_id", "year"]].drop_duplicates()
        if len(keys) != 1 or seen.intersection(ids) or block.duplicated(["row", "scene"]).any():
            raise ValueError("non-disjoint batch or repeated image key")
        seen.update(ids)
        tile, year = keys.iloc[0]
        images = catalogue[tile, year]
        block["s2_date"] = block.scene.map(images.s2_date)
        np.testing.assert_array_equal(block.shared, block.scene.map(images.shared_calendar))
        np.testing.assert_array_equal(block.day_order, block.groupby(["row", "s2_date"], sort=False).cumcount())
        stamp = block.s2_date.str.replace("-", "", regex=False).to_numpy(int)
        np.testing.assert_array_equal(block.by_enmap, stamp <= segments.enmap_date.to_numpy()[block.row])
        for counter, values in [(valid, block), (first, block[block.day_order == 0])]:
            counter.update({(tile, year, scene): n for scene, n in values.scene.value_counts().items()})
        choices = select_dates(block)
        if existing is not None:
            pd.testing.assert_frame_equal(choices, existing.read_row_group(i).to_pandas())
        elif save:
            outputs.append(choices)
        daily = choices.groupby("row")
        raw = block.groupby("row")
        shared = choices[choices.scheduled.ne("")]
        months = shared.s2_date.str[:7].groupby(shared.row).nunique()
        np.testing.assert_array_equal(checks.S_months.iloc[ids], months.reindex(ids, fill_value=0))
        stamps = pd.to_datetime(choices.s2_date)
        max_gap = stamps.groupby(choices.row).diff().dt.days.groupby(choices.row).max()
        last = stamps[choices.by_enmap].groupby(choices.row).max()
        limits = pd.to_datetime(segments.enmap_date.loc[last.index], format="%Y%m%d")
        np.testing.assert_array_equal(checks.max_gap_t4.loc[max_gap.index], max_gap)
        np.testing.assert_array_equal(checks.gap_before_enmap_days.loc[last.index], (limits - last).dt.days)
        for col, totals in (("T4g", raw.size()), ("T4g_enmap", raw.by_enmap.sum()),
                            ("T4d", daily.size()), ("T4d_enmap", daily.by_enmap.sum()),
                            ("S", raw.shared.sum())):
            np.testing.assert_array_equal(checks.loc[totals.index, col], totals)
        for col in ["T1", "T2", "T3", "T1_enmap", "T2_enmap", "T3_enmap", "X"]:
            totals = daily[col].sum()
            np.testing.assert_array_equal(checks.loc[totals.index, col], totals)
        if (i + 1) % 40 == 0:
            print(f"verified {i+1}/{source.num_row_groups} scene batches", flush=True)
    if seen != set(segments.index):
        raise ValueError("not all segments recovered")
    index = list(counts[["tile_id", "year", "scene"]].itertuples(index=False, name=None))
    for expected, key in ((valid, "n_valid"), (first, "n_first")):
        np.testing.assert_array_equal(counts[key], [expected[k] for k in index])
    if outputs:
        import pyarrow as pa
        schema = pa.Schema.from_pandas(outputs[0], preserve_index=False)
        temp = target.with_suffix(".partial")
        with pq.ParquetWriter(temp, schema, compression="zstd") as writer:
            for data in outputs:
                writer.write_table(pa.Table.from_pandas(data, schema=schema, preserve_index=False))
        temp.replace(target)
    print(f"Verified {len(segments):,} segments, {counts.scene.nunique():,} granules, "
          f"{sum(first.values()):,} segment-dates and {len(calendar)} shared selections.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-selections", action="store_true")
    args = parser.parse_args()
    check_spatial()
    check_membership(args.save_selections)
