"""Recompute the common-test and Czech predictions and write predictions/ and metadata/.

A file is written only when every recomputed macro-F1 matches the stored score.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi.prediction_export import publish  # noqa: E402

if __name__ == "__main__":
    print(publish(ROOT, DATA, ROOT))
