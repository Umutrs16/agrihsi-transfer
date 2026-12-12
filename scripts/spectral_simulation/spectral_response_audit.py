"""Sentinel-2A weights on the stored EnMAP bands for both readings of the deleted bands, and the agreement between
simulated and stored Sentinel-2 reflectance for every wavelength assignment."""

import json

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

from agrihsi.revision import _jsonable  # noqa: E402
from agrihsi.round3 import agreement_scenarios, assemble  # noqa: E402
from agrihsi.round6 import srf_matrices  # noqa: E402

if __name__ == "__main__":
    print(srf_matrices(ROOT, ROOT / "outputs" / "revision6")["max_abs_difference"])
    out = ROOT / "outputs" / "revision3"
    out.mkdir(parents=True, exist_ok=True)
    agreement = agreement_scenarios(assemble(ROOT, DATA), out / "STATUS.txt")
    (out / "agreement.json").write_text(json.dumps(_jsonable(agreement), indent=2), encoding="utf-8")
