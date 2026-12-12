"""Contrasts computed from stored predictions: temporal interaction, slices, level-3 crops, reflectance audit,
class support and the Czech identifier audit."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi import round3, round4, round6  # noqa: E402

if __name__ == "__main__":
    round3.analyze_existing(ROOT, DATA)
    round3.audit_raw_files(ROOT, DATA)
    round4.reconcile(ROOT)
    round6.run(ROOT, DATA)
