"""Reconcile EE granules, distinct dates and the actual tile-shared images.

Run after the scene exports, not on monthly composites. Each segment is in
one batch. Original CSV order determines equal-day ties in the fitted T1–T3
models. Preserve it and record the chosen IDs rather than sorting by outcome.
"""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from agrihsi.density_audit import T4, clear_rows, scene_id
from agrihsi.temporal_density import S2_BANDS

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs" / "temporal_density"
AUDIT = OUT / "audit"


def segment_index():
    segments = pd.read_parquet(OUT / "segment_geometries.parquet",
                               columns=["segment_id", "window", "tile_id", "year", "level2", "cache_row", "enmap_date"])
    segments = segments.reset_index(drop=True)
    manifest = pd.read_csv(PROJECT / "outputs/revision/spatial_fold_manifest.csv")
    segments["fold"] = segments.tile_id.map(manifest.set_index("tile").fold).astype(int)
    if not segments.segment_id.is_unique or not segments.cache_row.is_unique:
        raise ValueError("duplicate segment identifiers")
    if (OUT / "segment_observation_counts.parquet").exists():
        counts = pd.read_parquet(OUT / "segment_observation_counts.parquet")
        for col in ("segment_id", "fold", "level2", "tile_id"):
            np.testing.assert_array_equal(segments[col], counts[col], err_msg=col)
    return segments


def restore_order(frame, reference):
    """Recover valid record order after a fresh export without changing eligibility."""
    valid = clear_rows(frame)
    keys = ["row", "scene"]
    old = pd.MultiIndex.from_frame(reference[keys])
    new = pd.MultiIndex.from_frame(valid[keys])
    if len(new) != len(old) or not old.is_unique or not new.is_unique:
        raise ValueError("changed or duplicate segment–granule membership")
    order = new.get_indexer(old)
    if (order < 0).any():
        raise ValueError("a frozen image is absent; check the exports and collection version")
    matched = valid.iloc[order]
    day_order = matched.groupby(["row", "s2_date"], sort=False).cumcount()
    np.testing.assert_array_equal(day_order, reference.day_order)
    if matched.index.equals(valid.index):
        return frame
    # Keep failed rows: they contribute to the shared-calendar denominator
    # and distinguish an invalid measurement from an absent footprint.
    return pd.concat([frame.loc[matched.index], frame[~frame.index.isin(valid.index)]], ignore_index=True)


def batches(files, segments):
    row_of = pd.Series(segments.index, index=segments.segment_id)
    ref = AUDIT / "valid_scene_membership.parquet"
    reference = pq.ParquetFile(ref) if ref.exists() else None
    if reference is not None and len(files) != reference.num_row_groups:
        raise ValueError("the set of exported batches is incomplete")
    for i, path in enumerate(files):
        frame = pd.read_csv(path)
        frame["s2_date"] = frame.s2_date.astype(str).str[:10]
        frame = frame.drop_duplicates(["segment_id", "image_id", "s2_date"]).copy()
        frame["row"] = frame.segment_id.map(row_of).astype("int32")
        if reference is not None:
            frame = restore_order(frame, reference.read_row_group(i).to_pandas())
        yield path, frame


def export_records(segments, verify=False):
    files = sorted((OUT / "s2_tables").glob("H2CropS2_full_*.csv"))
    calendar = pd.read_parquet(OUT / "t5_scene_manifest.parquet")
    shared = defaultdict(set)
    for item in calendar.itertuples():
        shared[(item.tile_id, item.year)].add(scene_id(item.image_id))
    if calendar.duplicated(["tile_id", "year", "s2_date"]).any():
        raise ValueError("repeated tile-day in shared calendar")
    seen = set()
    totals = []
    writers, frozen = {}, {}
    for name in ("valid_scene_membership", "daily_inputs"):
        path = AUDIT / f"{name}.parquet"
        if path.exists() or verify:
            frozen[name] = pq.ParquetFile(path)
    with TemporaryDirectory(dir=AUDIT) as temp, ExitStack() as stack:
        def append(name, data):
            if name in frozen:
                pd.testing.assert_frame_equal(frozen[name].read_row_group(number - 1).to_pandas(),
                                              data.reset_index(drop=True), check_exact=True)
                return
            table = pa.Table.from_pandas(data, preserve_index=False)
            if name not in writers:
                writers[name] = stack.enter_context(pq.ParquetWriter(
                    Path(temp) / f"{name}.parquet", table.schema, compression="zstd"))
            writers[name].write_table(table)

        for number, (path, frame) in enumerate(batches(files, segments), start=1):
            ids = set(frame.segment_id)
            if seen & ids or len(frame[["tile_id", "year"]].drop_duplicates()) != 1:
                raise ValueError(f"overlapping or mixed batches: {path.name}")
            seen.update(ids)
            tile, year = frame.tile_id.iat[0], int(frame.year.iat[0])
            loc = frame.row.to_numpy()
            if not (np.all(segments.tile_id.to_numpy()[loc] == tile)
                    and np.all(segments.year.to_numpy()[loc] == year)
                    and np.array_equal(segments.cache_row.to_numpy()[loc], frame.cache_row)
                    and frame.s2_date.str[:4].eq(str(year)).all()):
                raise ValueError(f"inconsistent export identifiers: {path.name}")
            valid = clear_rows(frame)
            valid["shared"] = valid.scene.isin(shared[(tile, year)])
            valid["by_enmap"] = valid.s2_date.str.replace("-", "", regex=False).astype(int) <= valid.enmap_date
            valid["day_order"] = valid.groupby(["row", "s2_date"], sort=False).cumcount().astype("int16")
            append("valid_scene_membership", valid[["row", "scene", "day_order", "shared", "by_enmap"]])
            # A clear granule on the same day as a shared image is NOT sufficient.
            actual = valid.loc[valid.shared, ["row", "s2_date", "scene"]].rename(columns={"scene": "shared_scene"})
            day = valid.loc[valid.first_on_date, ["row", "s2_date", "scene", "by_enmap", *S2_BANDS]]
            day = day.merge(actual, on=["row", "s2_date"], how="left", validate="one_to_one")
            if day.shared_scene.notna().sum() != len(actual):
                raise ValueError("shared image missing from date support")
            day["shared_scene"] = day.shared_scene.fillna("").astype(str)
            append("daily_inputs", day.sort_values(["row", "s2_date"]))

            group = frame.groupby(["tile_id", "year", "s2_date", "image_id"], as_index=False).agg(
                n_intersecting=("row", "size"), n_clear_fraction=("valid_fraction", lambda v: v.ge(.80).sum()))
            group["n_valid"] = group.image_id.map(valid.image_id.value_counts()).fillna(0).astype(int)
            group["n_first"] = group.image_id.map(day.scene.value_counts().rename(
                index={scene_id(s): s for s in group.image_id})).fillna(0).astype(int)
            totals.append(group)
            if number % 25 == 0:
                print(f"granule audit {number}/{len(files)} batches", flush=True)
        if seen != set(segments.segment_id):
            raise ValueError("missing or extra segment IDs in exports")
        table = pd.concat(totals).groupby(["tile_id", "year", "s2_date", "image_id"], as_index=False).sum()
        table["scene"] = table.image_id.map(scene_id)
        table["shared_calendar"] = [s in shared[(tile, year)] for tile, year, s in
                                    zip(table.tile_id, table.year, table.scene)]
        if table.shared_calendar.sum() != len(calendar):
            raise ValueError("incomplete shared calendar")
        stack.close()
        source = AUDIT if "daily_inputs" in frozen else Path(temp)
        if table.n_first.sum() != pq.read_metadata(source / "daily_inputs.parquet").num_rows:
            raise ValueError("daily scene membership totals disagree")
        manifest_path = AUDIT / "scene_manifest.csv"
        manifest = table.rename(columns={"image_id": "joined_id"})
        if manifest_path.exists() or verify:
            pd.testing.assert_frame_equal(pd.read_csv(manifest_path), manifest, check_dtype=False)
        else:
            manifest.to_csv(manifest_path, index=False)
        for name in writers:
            (Path(temp) / f"{name}.parquet").replace(AUDIT / f"{name}.parquet")
    print(f"{len(files)} batches, {table.scene.nunique()} unique granules, "
          f"{table.n_valid.sum()} clear granule rows, {table.n_first.sum()} segment dates", flush=True)


def support_counts(segments, verify=False):
    day = pd.read_parquet(AUDIT / "daily_inputs.parquet", columns=["row", "s2_date", "shared_scene", "by_enmap"])
    membership = pd.read_parquet(AUDIT / "valid_scene_membership.parquet", columns=["row", "by_enmap"])
    result = segments[["segment_id", "tile_id", "year", "fold", "level2"]].copy()
    for label, block in (("granules", membership), ("dates", day), ("shared", day[day.shared_scene != ""])):
        result[label] = block.groupby("row").size().reindex(result.index, fill_value=0)
        if label != "shared":
            result[label + "_enmap"] = block.groupby("row").by_enmap.sum().reindex(result.index, fill_value=0)
        else:
            result["shared_months"] = block.s2_date.str[:7].groupby(block.row).nunique().reindex(result.index, fill_value=0)
    if (OUT / "scene_features.npz").exists():
        with np.load(OUT / "scene_features.npz") as saved:
            for mode, suffix in (("annual", ""), ("enmap", "_enmap")):
                np.testing.assert_array_equal(saved[f"{mode}|{T4}"][:, -1], result["granules" + suffix])
    if (OUT / "segment_observation_counts.parquet").exists():
        counts = pd.read_parquet(OUT / "segment_observation_counts.parquet")
        np.testing.assert_array_equal(result.dates, counts.n_t4)
        np.testing.assert_array_equal(result.dates_enmap, counts.n_t4_enmap)
    output = AUDIT / "support.parquet"
    if output.exists() or verify:
        pd.testing.assert_frame_equal(pd.read_parquet(output), result, check_index_type=False)
    else:
        result.to_parquet(output, index=False)
    print(result.iloc[:, 5:].describe().round(3).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Require and check all existing outputs.")
    args = parser.parse_args()
    AUDIT.mkdir(exist_ok=True)
    index = segment_index()
    key = AUDIT / "segment_index.parquet"
    if key.exists() or args.verify:
        pd.testing.assert_frame_equal(pd.read_parquet(key), index, check_index_type=False)
    export_records(index, args.verify)
    support_counts(index, args.verify)
    if not key.exists():
        index.to_parquet(key, index=True)
