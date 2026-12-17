"""Estimate one map origin per H2Crop acquisition from parcel-shapefile headers.

A window is usable only when its acquisition has a full-edge parcel envelope and
that window's own envelope falls inside the predicted 1920 m rectangle.
"""

from __future__ import annotations

import os
import struct
import tempfile
import time
from pathlib import Path

import pandas as pd
import py7zr

from agrihsi.splits import parse_window
from agrihsi.temporal_density import (
    FULL_EDGE_TOLERANCE_M,
    acquisition_key,
    calibrate_acquisition,
    is_full_edge,
    window_rectangle,
)

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop")) / "label_parcels.7z"
OUT = PROJECT / "outputs" / "temporal_density" / "window_origins.parquet"


def extract_shapefiles(destination: Path) -> None:
    started = time.time()
    with py7zr.SevenZipFile(ARCHIVE, "r") as archive:
        names = [name for name in archive.getnames() if name.lower().endswith(".shp")]
        print(f"extracting {len(names)} shapefiles", flush=True)
        archive.extract(path=destination, targets=names)
    print(f"extracted in {time.time() - started:.0f}s", flush=True)


def header_bounds(path: Path) -> tuple[float, float, float, float]:
    with path.open("rb") as handle:
        raw = handle.read(100)
    if len(raw) < 100 or int.from_bytes(raw[:4], "big") != 9994:
        raise RuntimeError(f"not a shapefile header: {path}")
    return struct.unpack("<4d", raw[36:68])


def main() -> None:
    rows = []
    with tempfile.TemporaryDirectory(prefix="h2crop_headers_") as folder:
        extract_shapefiles(Path(folder))
        for path in sorted(Path(folder).rglob("*.shp")):
            parsed = parse_window(path.stem)
            if parsed is None:
                continue
            xmin, ymin, xmax, ymax = header_bounds(path)
            parsed.update({"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax})
            rows.append(parsed)
    if not rows:
        raise ValueError("no window headers found in label_parcels")
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault(acquisition_key(row["window"]), []).append(row)
    origin_of = {}
    outside = set()
    rejected = []
    for key, members in grouped.items():
        result = calibrate_acquisition(members)
        if not result["accepted"]:
            rejected.append({"date": key[0], "clock": key[1], "scene": key[2], "tile": key[3], "reason": result["reason"], "n_windows": result["n_windows"]})
            continue
        origin_of[key] = (result["origin_x"], result["origin_y"])
        outside.update(result["outside_windows"])
    records = []
    for row in rows:
        key = acquisition_key(row["window"])
        origin = origin_of.get(key)
        if origin is None:
            usable = False
            origin_x = origin_y = float("nan")
            predicted = (float("nan"),) * 4
        else:
            origin_x, origin_y = origin
            predicted = window_rectangle(origin_x, origin_y, row["x"], row["y"])
            usable = row["window"] not in outside
        records.append({
            "window": row["window"],
            "date": row["date"],
            "year": row["year"],
            "tile": row["tile"],
            "x": row["x"],
            "y": row["y"],
            "utm_zone": row["utm_zone"],
            "xmin": row["xmin"],
            "ymin": row["ymin"],
            "xmax": row["xmax"],
            "ymax": row["ymax"],
            "full_edge": bool(is_full_edge(row["xmin"], row["ymin"], row["xmax"], row["ymax"])),
            "origin_x": origin_x,
            "origin_y": origin_y,
            "usable": bool(usable),
            "rect_xmin": predicted[0],
            "rect_ymin": predicted[1],
            "rect_xmax": predicted[2],
            "rect_ymax": predicted[3],
        })
    frame = pd.DataFrame(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT, index=False)
    print(
        f"windows {len(frame)} usable {int(frame['usable'].sum())} "
        f"acquisitions {len(origin_of)} rejected {len(rejected)}",
        flush=True,
    )
    if rejected:
        pd.DataFrame(rejected).to_csv(OUT.with_name("rejected_acquisitions.csv"), index=False)


if __name__ == "__main__":
    main()
