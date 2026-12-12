"""The one-based reading of the deleted bands (W8) and the five-fold reflectance shift."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi.round5 import run  # noqa: E402

if __name__ == "__main__":
    run(ROOT, DATA)
