"""Wavelength assignments, completed months, crop history, early-stopped boosting, CatBoost, the cloud mask,
the evaluation-protocol ladder and the models trained without the largest acquisition group."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi import round3  # noqa: E402

if __name__ == "__main__":
    round3.fit_models(ROOT, DATA)
    round3.score_models(ROOT)
    round3.fit_without_largest(ROOT, DATA)
    round3.cloud_refit(ROOT, DATA)
    round3.protocol_ladder(ROOT, DATA)
