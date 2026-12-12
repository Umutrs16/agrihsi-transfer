"""Recompute the main French contrasts from predictions/french_oof_predictions.csv alone.

Each contrast is the difference in macro-F1 over the 22 primary classes, with a 95% interval from 1,000 tile
resamples (seed 20261210). The printed values are compared with results/main_results.csv.
"""

import csv

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
DATA = Path(os.environ.get("AGRIHSI_H2CROP", r"J:\AgriHSI-Data\H2Crop"))

import numpy as np  # noqa: E402

from agrihsi.metrics import paired_delta_bootstrap  # noqa: E402

CONTRASTS = (
    ("G_spectral, measured Sentinel-2A", "pred_H", "pred_M_S2A"),
    ("G_conditional(T^annual)", "pred_Tannual_plus_H", "pred_Tannual_plus_M"),
    ("G_total(T^annual)", "pred_Tannual_plus_H", "pred_Tannual"),
    ("G_conditional(T^lim)", "pred_Tlim_plus_H", "pred_Tlim_plus_M"),
    ("G_40(T^annual)", "pred_Tannual_plus_P40", "pred_Tannual_plus_M"),
    ("G_40(T^lim)", "pred_Tlim_plus_P40", "pred_Tlim_plus_M"),
)


def main() -> None:
    with (ROOT / "predictions" / "french_oof_predictions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    y = np.asarray([int(row["label_level2"]) for row in rows])
    tiles = np.asarray([row["tile"] for row in rows])
    labels = np.unique(y[np.asarray([row["primary_class"] == "1" for row in rows])])
    with (ROOT / "results" / "main_results.csv").open(encoding="utf-8", newline="") as handle:
        stored = {row["quantity"]: row for row in csv.DictReader(handle) if row["section"] != "Czech replication"}
    for name, left, right in CONTRASTS:
        a = np.asarray([int(row[left]) for row in rows])
        b = np.asarray([int(row[right]) for row in rows])
        valid = (a >= 0) & (b >= 0)
        block = paired_delta_bootstrap(y[valid], a[valid], b[valid], tiles[valid], labels, 1000, 20261210)
        estimate, (low, high) = 100 * block["estimate"], [100 * value for value in block["ci95"]]
        reference = stored[name]
        same = all(reference[key] == f"{value:.4f}" for key, value in
                   (("estimate_pp", estimate), ("ci95_low_pp", low), ("ci95_high_pp", high)))
        verdict = "matches results/main_results.csv" if same else "DIFFERS from results/main_results.csv"
        print(f"{name:34s} {estimate:6.2f} pp ({low:.2f} to {high:.2f})  {verdict}")


if __name__ == "__main__":
    main()
