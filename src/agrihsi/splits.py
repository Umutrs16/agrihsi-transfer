"""Window identifiers, spatial overlap, and the pre-specified tile split.

The split rule is fixed before any model is fit:

- 10 or more Sentinel-2 tiles: shuffle tiles with seed 20261210 and hold out
  15% for validation and 15% for testing. Every window and year from a tile
  stays in that tile's split.
- Fewer than 10 tiles: leave-one-tile-out. Predictions are pooled across folds.

This uses the tile identifier only. It does not use crop labels, and it does
not assume that the x/y offsets share an origin across dates. Overlap statistics
under that extra assumption are reported separately and are not used to move
windows between splits.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np

WINDOW_RE = re.compile(
    r"^(?P<date>\d{8})T(?P<clock>\d{6})Z_(?P<scene>\d+)_x(?P<x>\d+)_y(?P<y>\d+)_(?P<tile>T\d{2}[A-Z]{3})$"
)
WINDOW_SIZE = 192
SWIR_CHANGE_DATE = 20230705
SPLIT_SEED = 20261210


def parse_window(name: str) -> dict | None:
    text = name.strip().replace("\\", "/").split("/")[-1]
    if text.endswith(".h5"):
        text = text[:-3]
    match = WINDOW_RE.match(text)
    if match is None:
        return None
    date = int(match.group("date"))
    tile = match.group("tile")
    return {
        "window": text,
        "date": date,
        "year": date // 10000,
        "month": (date // 100) % 100,
        "clock": match.group("clock"),
        "scene": int(match.group("scene")),
        "x": int(match.group("x")),
        "y": int(match.group("y")),
        "tile": tile,
        "utm_zone": int(tile[1:3]),
        "latitude_band": tile[3],
        "after_swir_change": date >= SWIR_CHANGE_DATE,
    }


def load_split_list(path, split_name: str) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = parse_window(line)
        if parsed is None:
            raise ValueError(f"unrecognised window id in {path}: {line}")
        parsed["official_split"] = split_name
        rows.append(parsed)
    return rows


def assign_tiles(tiles: list[str], seed: int = SPLIT_SEED) -> dict:
    ordered = np.array(sorted(set(tiles)))
    rng = np.random.default_rng(seed)
    shuffled = ordered.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    if n < 10:
        return {
            "mode": "leave_one_tile_out",
            "seed": seed,
            "train": [],
            "val": [],
            "test": [],
            "folds": {tile: [tile] for tile in ordered.tolist()},
            "n_tiles": n,
        }
    n_test = max(1, int(round(n * 0.15)))
    n_val = max(1, int(round(n * 0.15)))
    if n_test + n_val >= n:
        n_test = max(1, n // 5)
        n_val = max(1, n // 5)
    test = shuffled[:n_test].tolist()
    val = shuffled[n_test : n_test + n_val].tolist()
    train = shuffled[n_test + n_val :].tolist()
    return {
        "mode": "grouped_holdout",
        "seed": seed,
        "fractions": {"test": 0.15, "val": 0.15, "train": "remainder"},
        "train": sorted(train),
        "val": sorted(val),
        "test": sorted(test),
        "n_tiles": n,
    }


def overlap_count(rows: list[dict], split_a: str, split_b: str, same_acquisition: bool) -> dict:
    """Count windows in split_b whose 192-pixel box intersects a window in split_a.

    Intersection is evaluated inside a Sentinel-2 tile. same_acquisition also
    requires the same date, clock and scene, so it does not depend on x/y being
    comparable across overflights.
    """
    grouped = defaultdict(list)
    for row in rows:
        key = (row["tile"], row["date"], row["scene"]) if same_acquisition else (row["tile"],)
        grouped[key].append(row)
    flagged = 0
    considered = 0
    for group in grouped.values():
        left = [row for row in group if row["official_split"] == split_a]
        right = [row for row in group if row["official_split"] == split_b]
        considered += len(right)
        if not left or not right:
            continue
        for candidate in right:
            for other in left:
                if abs(candidate["x"] - other["x"]) < WINDOW_SIZE and abs(candidate["y"] - other["y"]) < WINDOW_SIZE:
                    flagged += 1
                    break
    return {
        "same_acquisition": same_acquisition,
        "split_a": split_a,
        "split_b": split_b,
        "n_b": considered,
        "n_overlap": flagged,
        "fraction": float(flagged / considered) if considered else float("nan"),
    }


def design_summary(rows: list[dict]) -> dict:
    tiles = sorted({row["tile"] for row in rows})
    assignment = assign_tiles(tiles)
    zones = defaultdict(int)
    years = defaultdict(int)
    months = defaultdict(int)
    for row in rows:
        zones[str(row["utm_zone"])] += 1
        years[str(row["year"])] += 1
        months[str(row["month"])] += 1
    repeated = defaultdict(set)
    for row in rows:
        repeated[(row["tile"], row["x"], row["y"])].add(row["year"])
    multi_year_locations = sum(1 for years_here in repeated.values() if len(years_here) > 1)
    after = sum(1 for row in rows if row["after_swir_change"])
    return {
        "n_windows": len(rows),
        "n_tiles": len(tiles),
        "n_acquisitions": len({(row["date"], row["scene"]) for row in rows}),
        "zones": dict(sorted(zones.items())),
        "years": dict(sorted(years.items())),
        "months": dict(sorted(months.items(), key=lambda item: int(item[0]))),
        "n_after_swir_change": after,
        "swir_change_date": SWIR_CHANGE_DATE,
        "n_locations_in_multiple_years_if_xy_is_stable": multi_year_locations,
        "tile_assignment": assignment,
        "official_overlap_any_date": overlap_count(rows, "train", "test", False),
        "official_overlap_same_acquisition": overlap_count(rows, "train", "test", True),
        "official_counts": {
            name: sum(1 for row in rows if row["official_split"] == name) for name in ("train", "val", "test")
        },
    }

