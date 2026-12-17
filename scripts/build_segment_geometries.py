"""Build one polygon per primary-analysis segment from a verified window origin.

The polygon uses the same 4-connected level-2 components as the cached table.
Windows without a verified origin are omitted and listed, not assigned a guessed
coordinate.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import wkb
from shapely.ops import transform

from agrihsi.cache import discover_h5, read_window
from agrihsi.round3 import primary_mask
from agrihsi.temporal_density import segment_polygons, window_rectangle

PROJECT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))
ORIGINS = PROJECT / "outputs" / "temporal_density" / "window_origins.parquet"
OUT = PROJECT / "outputs" / "temporal_density" / "segment_geometries.parquet"


def _build(job: dict) -> dict:
    cube = read_window(Path(job["path"]))
    rectangle = window_rectangle(job["origin_x"], job["origin_y"], job["x"], job["y"])
    polygons = segment_polygons(cube, rectangle)
    built = [int(item["area_pixels"]) for item in polygons]
    if built != job["areas"]:
        return {"window": job["window"], "error": "area_mismatch", "built": built, "cached": job["areas"]}
    transformer = Transformer.from_crs(f"EPSG:{job['epsg']}", "EPSG:4326", always_xy=True)
    records = []
    for item, cache_row in zip(polygons, job["cache_rows"]):
        geometry = transform(transformer.transform, item["geometry"])
        if geometry.is_empty:
            return {"window": job["window"], "error": "empty_geometry"}
        records.append({
            "segment_id": f"{job['window']}:{item['local_index']}",
            "cache_row": int(cache_row),
            "window": job["window"],
            "tile_id": job["tile"],
            "year": int(job["year"]),
            "enmap_date": int(job["date"]),
            "level2": int(item["level2"]),
            "area_pixels": int(item["area_pixels"]),
            "geometry": geometry.wkb_hex,
        })
    return {"window": job["window"], "records": records}


def main() -> None:
    origins = pd.read_parquet(ORIGINS).set_index("window")
    cache = np.load(DATA_ROOT / "cache" / "parcels.npz", mmap_mode="r")
    names = np.asarray(cache["window"]).astype(str)
    primary, _kept = primary_mask(names)
    areas = np.asarray(cache["area"])
    rows_of: dict[str, list[int]] = {}
    for row, name, keep in zip(range(len(names)), names, primary):
        if keep:
            rows_of.setdefault(name, []).append(row)
    files = discover_h5(DATA_ROOT / "h5")
    jobs = []
    missing_origin = []
    missing_file = []
    for window, cache_rows in rows_of.items():
        if window not in origins.index or not bool(origins.at[window, "usable"]):
            missing_origin.append(window)
            continue
        path = files.get(window)
        if path is None:
            missing_file.append(window)
            continue
        info = origins.loc[window]
        jobs.append({
            "window": window,
            "path": str(path),
            "origin_x": float(info["origin_x"]),
            "origin_y": float(info["origin_y"]),
            "x": int(info["x"]),
            "y": int(info["y"]),
            "year": int(info["year"]),
            "date": int(info["date"]),
            "tile": str(info["tile"]),
            "epsg": 32600 + int(info["utm_zone"]),
            "areas": [int(areas[row]) for row in cache_rows],
            "cache_rows": cache_rows,
        })
    if not jobs:
        raise RuntimeError("no primary window has a verified origin")
    first = _build(jobs[0])
    if "error" in first:
        raise RuntimeError(f"first window failed: {first}")
    records = list(first["records"])
    print(f"checked {jobs[0]['window']} segments {len(records)}", flush=True)
    workers = min(8, max(1, os.cpu_count() or 1))
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_build, job): job["window"] for job in jobs[1:]}
        done = 1
        for future in as_completed(pending):
            result = future.result()
            done += 1
            if "error" in result:
                failures.append(result)
                print(f"failed {result['window']} {result['error']}", flush=True)
                continue
            records.extend(result["records"])
            if done % 100 == 0:
                print(f"windows {done}/{len(jobs)} segments {len(records)}", flush=True)
    if failures:
        pd.DataFrame(failures).to_csv(OUT.with_name("geometry_failures.csv"), index=False)
        raise RuntimeError(f"{len(failures)} windows did not match the cached segments")
    # Future completion order is not a prediction key. Replay the released row
    # order for batching, fold-wise subsampling and cached prediction alignment.
    reference = OUT.parent / "audit" / "segment_index.parquet"
    if reference.is_file():
        order = pd.read_parquet(reference, columns=["segment_id", "cache_row"])
        lookup = {row["segment_id"]: row for row in records}
        if len(lookup) != len(records) or set(lookup) != set(order.segment_id):
            raise ValueError("rebuilt segment identities differ from the frozen analysis panel")
        records = [lookup[sid] for sid in order.segment_id]
        np.testing.assert_array_equal([item["cache_row"] for item in records], order.cache_row)
    else:
        records.sort(key=lambda row: row["cache_row"])
    geometries = [wkb.loads(bytes.fromhex(row.pop("geometry"))) for row in records]
    frame = gpd.GeoDataFrame(records, geometry=geometries, crs="EPSG:4326")
    omitted = pd.DataFrame({"window": missing_origin + missing_file, "reason": ["no_verified_origin"] * len(missing_origin) + ["hdf5_missing"] * len(missing_file)})
    omitted.to_csv(OUT.with_name("windows_not_georeferenced.csv"), index=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT)
    print(f"wrote {len(frame)} segments from {len(jobs)} windows; omitted {len(omitted)}", flush=True)


if __name__ == "__main__":
    main()
