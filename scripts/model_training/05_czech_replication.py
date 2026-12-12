"""Land-user-grouped and date-withheld evaluations of the Czech EnMAP table, and the PRISMA comparison.

AGRIHSI_EO4AMS is the folder with the extracted files of the Czech release.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi.external_validation import run  # noqa: E402

if __name__ == "__main__":
    run(ROOT)
