"""Out-of-fold predictions of the primary classifier for every input in the acquisition-blocked design."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi.revision import run_revision  # noqa: E402

if __name__ == "__main__":
    run_revision(ROOT, DATA)
