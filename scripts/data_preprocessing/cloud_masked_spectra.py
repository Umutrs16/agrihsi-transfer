"""Segment spectra recomputed from pixels without a cloud flag."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi.round3 import cloud_spectra  # noqa: E402

if __name__ == "__main__":
    print(cloud_spectra(ROOT, DATA))
