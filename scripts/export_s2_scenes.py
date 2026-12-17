"""Export per-segment Sentinel-2 scene means for located segments.

Each task is one tile, one year, and a batch of segments small enough to send
with the computation. Reflectance is the mean of clear 10 m pixels. The same
clear mask is retained as valid_fraction so later sampling can reject a scene
without inventing a replacement date.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

from agrihsi.density_audit import calendar_from_counts, scene_id
from agrihsi.temporal_density import S2_BANDS

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs" / "temporal_density"
TASKS = OUT / "s2_export_tasks.json"
DONE = OUT / "export_submission_complete.txt"
DRIVE_FOLDER = "H2Crop_temporal_density"
BATCH_FEATURES = 400


def _recorded() -> dict[str, dict]:
    if not TASKS.exists():
        return {}
    return {row["description"]: row for row in json.loads(TASKS.read_text(encoding="utf-8"))}


def _store(tasks: dict[str, dict]) -> None:
    TASKS.parent.mkdir(parents=True, exist_ok=True)
    TASKS.write_text(json.dumps(list(tasks.values()), indent=2), encoding="utf-8")


def initialize() -> None:
    project = os.environ.get("AGRIHSI_EE_PROJECT")
    if not project:
        raise SystemExit("Set AGRIHSI_EE_PROJECT to your Earth Engine-enabled Cloud project.")
    ee.Initialize(project=project)


def _start_with_retry(task) -> None:
    delay = 8
    for attempt in range(8):
        try:
            task.start()
            return
        except Exception as error:
            transient = any(token in f"{type(error).__name__} {error}" for token in ("SSL", "EOF", "Connection", "Timeout", "timeout", "Transport"))
            if attempt == 7 or not transient:
                raise
            print(f"retry {attempt + 1} after {type(error).__name__}", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 90)


def _keep(description: str, task: dict) -> None:
    current = _recorded()
    current[description] = task
    _store(current)


def _prepare(image):
    image = ee.Image(image)
    scl = image.select("SCL")
    clear = (
        scl.neq(0).And(scl.neq(1)).And(scl.neq(3)).And(scl.neq(7))
        .And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        .And(image.select("cs").gte(0.60))
    )
    reflectance = image.select(list(S2_BANDS)).multiply(0.0001)
    clear = clear.And(reflectance.mask().reduce(ee.Reducer.min()))
    valid = clear.unmask(0).rename("valid_fraction")
    return reflectance.updateMask(clear).addBands(valid).copyProperties(image, ["system:time_start", "system:index", "MGRS_TILE"])


def _link(year: int, region):
    start = ee.Date.fromYMD(year, 1, 1)
    end = start.advance(1, "year")
    sentinel = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
    )
    clouds = (
        ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
    )
    joined = ee.Join.inner().apply(
        sentinel,
        clouds,
        ee.Filter.equals(leftField="system:index", rightField="system:index"),
    )

    def merge(feature):
        primary = ee.Image(feature.get("primary"))
        score = ee.Image(feature.get("secondary")).select("cs")
        return primary.addBands(score)

    return ee.ImageCollection(joined.map(merge)).map(_prepare)


def _table(images, segments, crs: str):
    def one(image):
        image = ee.Image(image)
        intersecting = segments.filterBounds(image.geometry())
        reduced = image.reduceRegions(collection=intersecting, reducer=ee.Reducer.mean(), scale=10, crs=crs, tileScale=4)
        return reduced.map(lambda feature: feature.set({
            "s2_date": image.date().format("YYYY-MM-dd"),
            "image_id": image.get("system:index"),
            "mgrs_tile": image.get("MGRS_TILE"),
        }))

    return images.map(one).flatten()


def _feature(row) -> ee.Feature:
    return ee.Feature(ee.Geometry(row.geometry.__geo_interface__), {
        "segment_id": str(row.segment_id),
        "cache_row": int(row.cache_row),
        "enmap_date": int(row.enmap_date),
        "year": int(row.year),
        "tile_id": str(row.tile_id),
    })


def start_exports(path: Path, years: list[int] | None = None, tag: str = "full") -> list[dict]:
    initialize()
    frame = gpd.read_parquet(path) if path.suffix == ".parquet" else gpd.read_file(path)
    frame = frame.to_crs(4326)
    tasks = []
    grouped = frame.groupby(["tile_id", "year"], sort=True)
    for (tile, year), block in grouped:
        year = int(year)
        if years is not None and year not in years:
            continue
        zone = 32600 + int(str(tile)[1:3])
        crs = f"EPSG:{zone}"
        records = list(block.itertuples(index=False))
        for batch_index in range(0, len(records), BATCH_FEATURES):
            batch = records[batch_index:batch_index + BATCH_FEATURES]
            description = f"H2CropS2_{tag}_{tile}_{year}_{batch_index:04d}"
            if description in _recorded():
                print(f"already submitted {description}", flush=True)
                continue
            collection = ee.FeatureCollection([_feature(row) for row in batch])
            images = _link(year, collection.geometry())
            task = ee.batch.Export.table.toDrive(
                collection=_table(images, collection, crs),
                description=description,
                folder=DRIVE_FOLDER,
                fileNamePrefix=description,
                fileFormat="CSV",
                selectors=[
                    "segment_id", "cache_row", "enmap_date", "year", "tile_id",
                    "mgrs_tile", "image_id", "s2_date", "valid_fraction", *S2_BANDS,
                ],
            )
            _start_with_retry(task)
            record = {"description": description, "id": task.id, "tile": str(tile), "year": year, "n_segments": len(batch)}
            tasks.append(record)
            _keep(description, record)
            print(f"started {description} {task.id} segments {len(batch)}", flush=True)
    return tasks


def start_monthly_exports(path: Path, years: list[int] | None = None, tag: str = "month") -> list[dict]:
    """Pixel-mean monthly composite, then the segment mean. This is T6."""
    initialize()
    frame = gpd.read_parquet(path) if path.suffix == ".parquet" else gpd.read_file(path)
    frame = frame.to_crs(4326)
    tasks = []
    for (tile, year), block in frame.groupby(["tile_id", "year"], sort=True):
        year = int(year)
        if years is not None and year not in years:
            continue
        crs = f"EPSG:{32600 + int(str(tile)[1:3])}"
        records = list(block.itertuples(index=False))
        for batch_index in range(0, len(records), BATCH_FEATURES):
            batch = records[batch_index:batch_index + BATCH_FEATURES]
            description = f"H2CropS2m_{tag}_{tile}_{year}_{batch_index:04d}"
            if description in _recorded():
                print(f"already submitted {description}", flush=True)
                continue
            collection = ee.FeatureCollection([_feature(row) for row in batch])
            images = _link(year, collection.geometry())

            def month_image(month):
                month = ee.Number(month).toInt()
                subset = images.filter(ee.Filter.calendarRange(month, month, "month"))
                empty = ee.Image.constant([0] * len(S2_BANDS)).rename(list(S2_BANDS)).addBands(
                    ee.Image.constant(0).rename("valid_fraction")
                ).updateMask(ee.Image.constant(0))
                composite = ee.Image(ee.Algorithms.If(subset.size().gt(0), subset.mean(), empty))
                return composite.set({"month": month, "n_images": subset.size()})

            monthly = ee.ImageCollection(ee.List.sequence(1, 12).map(month_image))

            def one(image):
                image = ee.Image(image)
                reduced = image.reduceRegions(collection=collection, reducer=ee.Reducer.mean(), scale=10, crs=crs, tileScale=4)
                return reduced.map(lambda feature: feature.set({"month": image.get("month"), "n_images": image.get("n_images")}))

            task = ee.batch.Export.table.toDrive(
                collection=monthly.map(one).flatten(),
                description=description,
                folder=DRIVE_FOLDER,
                fileNamePrefix=description,
                fileFormat="CSV",
                selectors=[
                    "segment_id", "cache_row", "enmap_date", "year", "tile_id",
                    "month", "n_images", "valid_fraction", *S2_BANDS,
                ],
            )
            _start_with_retry(task)
            record = {"description": description, "id": task.id, "tile": str(tile), "year": year, "n_segments": len(batch), "kind": "monthly"}
            tasks.append(record)
            _keep(description, record)
            print(f"started {description} {task.id} segments {len(batch)}", flush=True)
    return tasks


def clean_image_id(value: str) -> str:
    return scene_id(str(value))


def joined_image_id(value: str) -> str:
    """Index of an image after the inner join used to attach Cloud Score+.

    The join concatenates the two identical scene indexes, so the collection
    no longer answers to the original Sentinel-2 index.
    """
    cleaned = clean_image_id(value)
    return f"{cleaned}_{cleaned}"


def build_t5_manifest(table_dir: Path) -> pd.DataFrame:
    """Select up to four scenes/month after pooling all batches of the same analysis tile."""
    files = sorted(table_dir.glob("H2CropS2_full_*.csv"))
    if not files:
        raise FileNotFoundError("download all scene batches first")
    keys = ["tile_id", "year", "s2_date", "image_id"]
    batches = []
    for path in files:
        scenes = pd.read_csv(path, usecols=[*keys, "segment_id", "valid_fraction"])
        scenes = scenes.drop_duplicates(["segment_id", "image_id", "s2_date"])
        scenes["s2_date"] = scenes.s2_date.astype(str).str[:10]
        scenes["clear"] = scenes.valid_fraction.ge(.8)
        batches.append(scenes.groupby(keys).clear.agg(n_intersecting="size", n_clear_fraction="sum"))
    return calendar_from_counts(pd.concat(batches).groupby(level=keys).sum().reset_index())


def start_selected_composites(path: Path, manifest, tag: str = "full") -> list[dict]:
    """Pixel mean of a preselected set of scene ids, then the segment mean.

    The manifest lists the scene ids that the four-per-month rule kept for each
    tile and month. T5 therefore uses the same scenes as that rule.
    """
    initialize()
    frame = gpd.read_parquet(path) if path.suffix == ".parquet" else gpd.read_file(path)
    frame = frame.to_crs(4326)
    tasks = []
    for (tile, year), block in frame.groupby(["tile_id", "year"], sort=True):
        year = int(year)
        chosen = manifest[(manifest["tile_id"] == tile) & (manifest["year"] == year)]
        if chosen.empty:
            continue
        crs = f"EPSG:{32600 + int(str(tile)[1:3])}"
        records = list(block.itertuples(index=False))
        by_month = {
            int(month): [joined_image_id(image_id) for image_id in rows["image_id"]]
            for month, rows in chosen.groupby("month")
        }
        empty = ee.Image.constant([0] * len(S2_BANDS)).rename(list(S2_BANDS)).addBands(
            ee.Image.constant(0).rename("valid_fraction")
        ).updateMask(ee.Image.constant(0))
        for batch_index in range(0, len(records), BATCH_FEATURES):
            batch = records[batch_index:batch_index + BATCH_FEATURES]
            collection = ee.FeatureCollection([_feature(row) for row in batch])
            images = _link(year, collection.geometry())
            composites = []
            for month, identifiers in by_month.items():
                subset = images.filter(ee.Filter.inList("system:index", identifiers))
                composite = ee.Image(ee.Algorithms.If(subset.size().gt(0), subset.mean(), empty))
                composite = composite.set({"month": month, "n_images": subset.size()})
                composites.append(composite)
            monthly = ee.ImageCollection(composites)

            def one(image):
                image = ee.Image(image)
                reduced = image.reduceRegions(collection=collection, reducer=ee.Reducer.mean(), scale=10, crs=crs, tileScale=4)
                return reduced.map(lambda feature: feature.set({"month": image.get("month"), "n_images": image.get("n_images")}))

            description = f"H2CropS2t5_{tag}_{tile}_{year}_{batch_index:04d}"
            task = ee.batch.Export.table.toDrive(
                collection=monthly.map(one).flatten(),
                description=description,
                folder=DRIVE_FOLDER,
                fileNamePrefix=description,
                fileFormat="CSV",
                selectors=["segment_id", "cache_row", "enmap_date", "year", "tile_id", "month", "n_images", "valid_fraction", *S2_BANDS],
            )
            if description in _recorded():
                print(f"already submitted {description}", flush=True)
                continue
            _start_with_retry(task)
            record = {"description": description, "id": task.id, "tile": str(tile), "year": year, "n_segments": len(batch), "kind": "t5"}
            tasks.append(record)
            _keep(description, record)
            print(f"started {description} {task.id} segments {len(batch)}", flush=True)
    return tasks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("scenes", "monthly", "manifest", "shared"))
    stage = parser.parse_args().stage
    target = PROJECT / "outputs" / "temporal_density" / "segment_geometries.parquet"
    manifest = OUT / "t5_scene_manifest.parquet"
    if stage == "manifest":
        table = build_t5_manifest(OUT / "s2_tables")
        if manifest.exists():
            pd.testing.assert_frame_equal(table, pd.read_parquet(manifest), check_dtype=False)
            print("The reconstructed shared calendar matches the existing manifest.")
        else:
            table.to_parquet(manifest, index=False)
    elif not target.exists():
        raise SystemExit(f"segment geometries are not ready: {target}")
    elif stage == "scenes":
        start_exports(target, tag="full")
    elif stage == "monthly":
        start_monthly_exports(target, tag="full")
    else:
        start_selected_composites(target, pd.read_parquet(manifest))
