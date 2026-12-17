"""Export one clear scene at 0 and at 10, 20 and 30 m shifts.

The sample is the frozen, stratified window and image manifest. Set
AGRIHSI_EE_PROJECT before requesting exports.
Each window keeps at most eight segments. Shifts are applied in the tile UTM
zone. A zero shift is included so the best match can be identified later.
"""

from __future__ import annotations

from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd
from shapely import wkb
from shapely.affinity import translate

from export_s2_scenes import (
    DRIVE_FOLDER,
    S2_BANDS,
    _keep,
    _link,
    _recorded,
    _start_with_retry,
    initialize,
    joined_image_id,
)

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs" / "temporal_density"
SAMPLE = OUT / "georeference_validation_sample.csv"
OFFSETS = {
    "zero": (0.0, 0.0),
    "E10": (10.0, 0.0), "E20": (20.0, 0.0), "E30": (30.0, 0.0),
    "W10": (-10.0, 0.0), "W20": (-20.0, 0.0), "W30": (-30.0, 0.0),
    "N10": (0.0, 10.0), "N20": (0.0, 20.0), "N30": (0.0, 30.0),
    "S10": (0.0, -10.0), "S20": (0.0, -20.0), "S30": (0.0, -30.0),
}


def _sample_features(sample: pd.DataFrame) -> gpd.GeoDataFrame:
    geometries = pd.read_parquet(OUT / "segment_geometries.parquet")
    chosen = []
    for row in sample.itertuples(index=False):
        block = geometries[geometries["window"] == row.window].sort_values("area_pixels", ascending=False).head(8)
        for item in block.itertuples(index=False):
            raw = item.geometry
            polygon = wkb.loads(bytes.fromhex(raw) if isinstance(raw, str) else raw)
            chosen.append({
                "segment_id": item.segment_id,
                "window": item.window,
                "tile_id": item.tile_id,
                "year": int(item.year),
                "target_date": str(row.s2_date)[:10],
                "image_id": joined_image_id(str(row.image_id)),
                "geometry": polygon,
            })
    frame = gpd.GeoDataFrame(chosen, geometry="geometry", crs="EPSG:4326")
    shifted = []
    for (tile, _year), block in frame.groupby(["tile_id", "year"]):
        zone = 32600 + int(str(tile)[1:3])
        projected = block.to_crs(f"EPSG:{zone}")
        for name, (east, north) in OFFSETS.items():
            moved = projected.copy()
            moved["geometry"] = moved.geometry.apply(lambda geom, east=east, north=north: translate(geom, east, north))
            moved["offset"] = name
            shifted.append(moved.to_crs("EPSG:4326"))
    return pd.concat(shifted, ignore_index=True)


def _feature(row) -> ee.Feature:
    return ee.Feature(ee.Geometry(row.geometry.__geo_interface__), {
        "segment_id": f"{row.segment_id}__{row.offset}",
        "parent_id": str(row.segment_id),
        "offset": str(row.offset),
        "window": str(row.window),
        "tile_id": str(row.tile_id),
        "year": int(row.year),
        "target_date": str(row.target_date),
    })


def main() -> None:
    if not SAMPLE.exists():
        raise SystemExit(f"validation sample is not ready: {SAMPLE}")
    sample = pd.read_csv(SAMPLE)
    features = _sample_features(sample)
    initialize()
    for (tile, year), block in features.groupby(["tile_id", "year"]):
        description = f"H2CropS2shift_{tile}_{int(year)}"
        if description in _recorded():
            print(f"already submitted {description}", flush=True)
            continue
        collection = ee.FeatureCollection([_feature(row) for row in block.itertuples(index=False)])
        images = _link(int(year), collection.geometry())
        wanted = sorted(set(block["image_id"].astype(str)))
        images = images.filter(ee.Filter.inList("system:index", wanted))
        crs = f"EPSG:{32600 + int(str(tile)[1:3])}"

        def one(image):
            image = ee.Image(image)
            reduced = image.reduceRegions(collection=collection.filterBounds(image.geometry()), reducer=ee.Reducer.mean(), scale=10, crs=crs, tileScale=4)
            return reduced.map(lambda feature: feature.set({
                "s2_date": image.date().format("YYYY-MM-dd"),
                "image_id": image.get("system:index"),
            }))

        task = ee.batch.Export.table.toDrive(
            collection=images.map(one).flatten(),
            description=description,
            folder=DRIVE_FOLDER,
            fileNamePrefix=description,
            fileFormat="CSV",
            selectors=["segment_id", "parent_id", "offset", "window", "tile_id", "year", "target_date", "s2_date", "image_id", "valid_fraction", *S2_BANDS],
        )
        _start_with_retry(task)
        _keep(description, {"description": description, "id": task.id, "tile": str(tile), "year": int(year), "n_segments": int(block["segment_id"].nunique()), "kind": "shift"})
        print(f"started {description} {task.id} segments {block['segment_id'].nunique()} offsets {block['offset'].nunique()}", flush=True)


if __name__ == "__main__":
    main()
