"""Copy the nominal EnMAP L2A band table out of the saved DLR tutorial text."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

SOURCE_NOTE = (
    "Nominal EnMAP L2A band centres and FWHM taken from the first STAC "
    "eo:bands list in the public DLR ukis EnMAP tutorial. They are not "
    "the per-scene metadata of H2Crop."
)


def main() -> None:
    src = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    text = src.read_text(encoding="utf-8")
    pairs = re.findall(
        r"'center_wavelength': ([0-9.]+), 'full_width_half_max': ([0-9.]+)",
        text,
    )
    if len(pairs) < 224:
        raise SystemExit(f"expected at least 224 bands, found {len(pairs)}")
    first = pairs[:224]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["band", "center_nm", "fwhm_nm"])
        for index, (center, fwhm) in enumerate(first, start=1):
            writer.writerow([index, center, fwhm])
    meta = {
        "source": "https://raw.githubusercontent.com/dlr-eoc/ukis-data-tutorials/main/enmap/enmap_datasets.ipynb",
        "description": SOURCE_NOTE,
        "gain_reflectance_per_dn": 0.0001,
        "n_bands": 224,
        "first_center_nm": float(first[0][0]),
        "last_center_nm": float(first[-1][0]),
    }
    dest.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {dest} n={len(first)} last={first[-1][0]}")


if __name__ == "__main__":
    main()
