"""Principal-component inputs, the common test set of protocols A-D and the fold-0 shift diagnostic."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi import round4  # noqa: E402

if __name__ == "__main__":
    round4.pca_fusion(ROOT, DATA)
    round4.protocol_common(ROOT, DATA)
    round4.shift_stability(ROOT, DATA)
