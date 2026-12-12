"""HCAT hierarchy shipped with H2Crop.

The CSV is the Apache-2.0 label table from the H2Crop code release. Image
labels are the integer ids in that table. Zero is background and is never a
crop class.
"""

from __future__ import annotations

import csv
from pathlib import Path

LEVEL1_NAMES = {
    "arable_crops": "Arable crops",
    "permanent_crops_perennial": "Permanent crops",
    "tree_wood_forest": "Forest and woodland",
    "unmaintained": "Unmaintained land",
    "pasture_meadow_grassland_grass": "Grassland",
    "mushrooms_energy_genetically_modified_crops": "Other crops",
}
LEVEL2_NAMES = {
    "cereal": "Cereals",
    "tree wood forest": "Forest and woodland",
    "nurseries nursery": "Nurseries",
    "fodder roots": "Fodder roots",
    "plants harvested green": "Plants harvested green",
    "nuts": "Nuts",
    "legumes dried pulses protein crops": "Dried pulses",
    "industrial nonfood crops": "Industrial crops",
    "potatoes": "Potatoes",
    "alliums": "Alliums",
    "fallow land not crop": "Fallow land",
    "root vegetables": "Root vegetables",
    "vineyards wine vine rebland grapes": "Vineyards",
    "pseudocereal": "Pseudocereals",
    "soy soybeans": "Soybean",
    "unmaintained": "Unmaintained land",
    "orchards fruits": "Orchards",
    "fresh vegetables": "Fresh vegetables",
    "truffle": "Truffle",
    "pasture meadow grassland grass": "Grassland",
    "brassicaceae cruciferae": "Brassicaceae",
    "cucurbits": "Cucurbits",
}
LEVEL3_NAMES = {
    "tree wood forest": "Forest and woodland", "fodder roots": "Fodder roots", "barley": "Barley", "melon": "Melon",
    "triticale": "Triticale", "brassica oleracea cabbage": "Cabbage", "vineyards wine vine rebland grapes": "Vineyards",
    "poaceae grasses": "Grasses (Poaceae)", "unmaintained": "Unmaintained land", "oats": "Oats", "rye": "Rye",
    "other dry pulses": "Other dried pulses", "grain maize corn popcorn": "Grain maize", "rapeseed rape": "Rapeseed",
    "nurseries nursery": "Nurseries", "temporary grass": "Temporary grassland", "beans": "Beans",
    "buckwheat": "Buckwheat", "pasture meadow grassland grass": "Pasture and meadow", "peas": "Peas",
    "millet sorghum": "Millet and sorghum", "onobrychis sainfoins": "Sainfoin",
    "unspecified orchards fruits": "Orchards, unspecified", "potatoes": "Potatoes", "walnuts": "Walnuts",
    "fallow land not crop": "Fallow land", "soy soybeans": "Soybean", "common soft wheat": "Soft wheat",
    "flax linseed": "Flax", "legumes harvested green": "Legumes harvested green", "fresh vegetables": "Fresh vegetables",
    "durum hard wheat": "Durum wheat", "beetroot beets": "Beet", "pumpkin squash gourd": "Pumpkin and squash",
    "green silo maize": "Silage maize", "aromatic medicinal culinary plants spices herbs": "Aromatic and medicinal plants",
    "truffle": "Truffle", "unspecified cereals": "Cereals, unspecified", "sunflower": "Sunflower",
    "chickpeas": "Chickpeas",
}


class Hierarchy:
    def __init__(self, names: dict[int, dict[int, str]]):
        self.names = names

    def name(self, level: int, class_id: int) -> str:
        return self.names[level].get(int(class_id), str(int(class_id))).replace("_", " ")

    def ids(self, level: int) -> list[int]:
        return sorted(self.names[level])


def load_hierarchy(path: Path) -> Hierarchy:
    names: dict[int, dict[int, str]] = {1: {}, 2: {}, 3: {}, 4: {}}
    seen = {}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ids = {level: int(row[f"level{level}_id"]) for level in (1, 2, 3, 4)}
            if ids[4] in seen and seen[ids[4]] != ids:
                raise ValueError(f"level-4 id {ids[4]} maps to two parents")
            seen[ids[4]] = ids
            for level in (1, 2, 3, 4):
                names[level][ids[level]] = row[f"level{level}_name"].strip()
    for level, expected in ((1, 6), (2, 36), (3, 82), (4, 101)):
        if len(names[level]) != expected:
            raise ValueError(f"level {level} has {len(names[level])} classes, expected {expected}")
        if min(names[level]) < 1 or max(names[level]) > expected:
            raise ValueError(f"level {level} ids are outside 1..{expected}")
    return Hierarchy(names)


def season_ids(hierarchy: Hierarchy) -> dict[str, list[int]]:
    winter, spring = [], []
    for class_id, raw in hierarchy.names[4].items():
        text = raw.lower()
        if "winter" in text:
            winter.append(class_id)
        elif "spring" in text:
            spring.append(class_id)
    return {"winter": sorted(winter), "spring": sorted(spring)}
