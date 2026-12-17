"""Audit qualifying segment–granule support. Offline by default.

--build uses local segment polygons/scene exports and reads only public Sentinel-2
metadata from Earth Engine. Neither label polygons nor predictions are uploaded.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from agrihsi.density_audit import clear_rows, month_bin
from agrihsi.sampling import area_fraction, day_flags, effective
from prepare_density_audit import AUDIT, OUT, batches

R4 = OUT / "r4"
FRACTIONS = "coverage_fractions.parquet"
TABLES = ("coverage_summary.csv", "coverage_by_segment.parquet", "slot_placement.csv")


def footprints(scenes, cache):
    """SCL supplies the left-hand operand of the unmasked quality indicator."""
    import ee
    from shapely.geometry import shape

    ready = False
    cache.mkdir(exist_ok=True, parents=True)
    product = "COPERNICUS/S2_SR_HARMONIZED"

    def metadata(obj):
        im = ee.Image(obj)
        footprint = im.select("SCL").geometry()
        geometry = footprint.transform("EPSG:3035", .05)
        return ee.Dictionary({"scene": im.get("system:index"), "mgrs": im.get("MGRS_TILE"),
                              "equal": ee.Algorithms.IsEqual(footprint, im.geometry()),
                              "type": geometry.type(), "xy": geometry.coordinates()})

    result = {}
    for start in range(0, len(scenes), 250):
        ids = scenes[start:start + 250]
        path = cache / f"epsg3035_{start:04d}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
        else:
            if not ready:
                ee.Initialize(project=os.environ["AGRIHSI_EE_PROJECT"])
                ready = True
            subset = ee.ImageCollection(product).filter(ee.Filter.inList("system:index", ids))
            data = subset.toList(len(ids)).map(metadata).getInfo()
        if sorted(r["scene"] for r in data) != ids:
            raise ValueError(f"Missing or changed scene identities in {path.name}")
        for r in data:
            key = r["scene"]
            poly = shape({"type": r["type"], "coordinates": r["xy"]})
            if (not r["equal"] or not key.endswith("_T" + r["mgrs"]) or not poly.is_valid
                    or poly.is_empty or poly.area <= 0):
                raise ValueError(f"Unexpected geometry or MGRS identifier for {key}")
            result[key] = poly
        if not path.exists():
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(path)
        print("Verified footprints:", len(result), flush=True)
    return result


def measure(index, members):
    import geopandas as gpd
    import shapely

    segments = gpd.read_parquet(OUT / "segment_geometries.parquet").to_crs(3035)
    np.testing.assert_array_equal(index.segment_id, segments.segment_id)
    polygons = segments.geometry.to_numpy()
    if not (shapely.is_valid(polygons) & (shapely.area(polygons) > 0)).all():
        raise ValueError("invalid segment geometry")
    codes, scenes = pd.factorize(members.scene)
    source = footprints(sorted(scenes), R4 / "private" / "footprints")
    boundaries = np.array([source[s] for s in scenes])
    shapely.prepare(boundaries)
    r = members.row.to_numpy()
    c = np.empty(len(r))
    for j in range(0, len(r), 200000):
        block = slice(j, j + 200000)
        c[block] = area_fraction(polygons[r[block]], boundaries[codes[block]])
    q = np.full(len(r), np.nan)
    files = sorted((OUT / "s2_tables").glob("H2CropS2_full_*.csv"))
    offset = 0
    for i, (_, table) in enumerate(batches(files, index), 1):
        valid = clear_rows(table)
        block = slice(offset, offset + len(valid))
        np.testing.assert_array_equal(valid.row, r[block])
        np.testing.assert_array_equal(valid.scene, members.scene.iloc[block])
        np.testing.assert_array_equal("T" + valid.mgrs_tile, valid.scene.str[-6:])
        q[block] = valid.valid_fraction.to_numpy()
        offset += len(valid)
        if i % 30 == 0:
            print(f"Verified Q in {i}/{len(files)} batches", flush=True)
    if offset != len(r):
        raise ValueError("incomplete scene support")
    effective(c, q)
    # Sparse storage: retain the exact row key for all non-unit pairs.
    keep = (c != 1) | (q != 1)
    data = members.loc[keep, ["row", "scene"]].copy()
    data.insert(0, "member", np.flatnonzero(keep).astype(np.int32))
    data["C"], data["Q"] = c[keep], q[keep]
    return data.reset_index(drop=True)


def expand(members, data):
    i = data.member.to_numpy()
    if len(i) and (i.min() < 0 or i.max() >= len(members) or np.any(np.diff(i) <= 0)):
        raise ValueError("invalid coverage index")
    for key in ("row", "scene"):
        np.testing.assert_array_equal(data[key], members[key].to_numpy()[i])
    c, q = np.ones((2, len(members)))
    c[i], q[i] = data.C, data.Q
    return c, q, effective(c, q)


def describe(index, members, fractions):
    c, q, v = expand(members, fractions)
    r = members.row.to_numpy()
    info = day_flags(members, index.tile_id.to_numpy(), c)
    first, multi, same = (info[k] for k in ("first", "multiday", "same"))
    selected = pd.read_parquet(AUDIT / "selected_dates.parquet",
                               columns=["row", "scene", "T1", "T3", "T1_enmap", "T3_enmap"])
    # Match first records in export order to the distinct dates in segment order.
    first_index = np.flatnonzero(first)
    codes, ids = pd.factorize(members.scene)
    day = np.array([int(s[:8]) for s in ids])[codes]
    def key(rows, dates):
        return np.asarray(rows, np.int64) * 100000000 + dates
    selected_codes, names = pd.factorize(selected.scene)
    selected_dates = np.array([int(s[:8]) for s in names])[selected_codes]
    loc = pd.Index(key(r[first], day[first])).get_indexer(key(selected.row, selected_dates))
    if len(loc) != len(first_index) or (loc < 0).any() or len(np.unique(loc)) != len(loc):
        raise ValueError("inconsistent T4d membership")
    take = first_index[loc]
    np.testing.assert_array_equal(members.scene.to_numpy()[take], selected.scene)
    result = index[["segment_id", "tile_id", "fold"]].copy()
    summary, slots = [], []
    for period, suffix, scope in (("annual", "", np.ones(len(r), bool)),
                                  ("enmap", "_enmap", members.by_enmap.to_numpy())):
        types = {"T4g": scope, "T4d": first, "extra": ~first, "native": same, "other": ~same,
                 "single": ~multi, "multiple": multi, "first_multi": first & multi,
                 "cross_first": first & info["cross_tile"]}
        for protocol in ("T1", "T3"):
            keep = np.zeros(len(members), bool)
            keep[take[selected[protocol + suffix].to_numpy()]] = True
            if (keep & ~scope).any():
                raise ValueError("selection past cutoff")
            types[protocol] = keep
        for label, pick in types.items():
            mask = pick & scope
            partial = mask & (c < 1 - 1e-6)
            low = mask & (c < .90)
            inadequate = mask & (v < .80)
            summary.append(dict(cutoff=period, subset=label, n=int(mask.sum()), segments=len(np.unique(r[mask])),
                                native=int((mask & same).sum()), partial=int(partial.sum()),
                                partial_segments=len(np.unique(r[partial])), below90=int(low.sum()),
                                below90_segments=len(np.unique(r[low])), below50=int((mask & (c < .5)).sum()),
                                v_below80=int(inadequate.sum()), v_below80_segments=len(np.unique(r[inadequate])),
                                smaller_first=int((mask & info["smaller"]).sum()),
                                better90=int((mask & info["better90"]).sum()),
                                mean_C=c[mask].mean(), mean_Q=q[mask].mean(), mean_V=v[mask].mean(),
                                min_C=c[mask].min(), min_V=v[mask].min()))
        for var, vals in (("C", c), ("V", v)):
            minimum = np.ones(len(index))
            np.minimum.at(minimum, r[scope], vals[scope])
            result[f"{period}_min_{var}"] = minimum
        days = selected.loc[selected["T3" + suffix], ["row", "scene"]].sort_values(["row", "scene"])
        units, keys = pd.factorize(days.scene)
        dates = pd.to_datetime(keys.str[:8], format="%Y%m%d").strftime("%Y-%m-%d")
        fixed = np.array([month_bin(s) for s in dates])[units]
        packed = 4 * (fixed // 4) + days.groupby(["row", fixed // 4]).cumcount().to_numpy()
        displaced = packed != fixed
        slots.append(dict(cutoff=period, dates=len(fixed), moved=int(displaced.sum()),
                          segments=int(days.row[displaced].nunique())))
    return pd.DataFrame(summary), result, pd.DataFrame(slots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Use local exports, geometries and public metadata.")
    args = parser.parse_args()
    index = pd.read_parquet(AUDIT / "segment_index.parquet")
    members = pd.read_parquet(AUDIT / "valid_scene_membership.parquet")
    if pq.read_metadata(AUDIT / "valid_scene_membership.parquet").num_rows != 5292568:
        raise ValueError("unexpected record count")
    reference = AUDIT if not args.build and (AUDIT / FRACTIONS).exists() else R4
    directory = R4 if args.build else reference / "recomputed"
    directory.mkdir(parents=True, exist_ok=True)
    path = reference / FRACTIONS
    if args.build:
        data = measure(index, members)
        if path.exists():
            pd.testing.assert_frame_equal(data, pd.read_parquet(path), check_exact=True)
        else:
            temp = path.with_suffix(".tmp")
            data.to_parquet(temp, compression="zstd", index=False)
            temp.replace(path)
    tables = describe(index, members, pd.read_parquet(path))
    for name, table in zip(TABLES, tables, strict=True):
        dest = directory / name
        if name.endswith(".csv"):
            if not args.build or dest.exists():
                pd.testing.assert_frame_equal(table, pd.read_csv(reference / name), atol=1e-12, rtol=0)
            table.to_csv(dest, index=False)
        else:
            if not args.build or dest.exists():
                pd.testing.assert_frame_equal(table, pd.read_parquet(reference / name), check_exact=True)
            table.to_parquet(dest, index=False, compression="zstd")
    print(tables[0].to_string(index=False))
    print(tables[2].to_string(index=False))
    print("Coverage and slot audit complete.")


if __name__ == "__main__":
    main()
