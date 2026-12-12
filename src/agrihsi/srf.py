"""Gaussian approximations of sensor spectral response functions.

The primary Sentinel-2A centres are the spectral-response characterisation
published with the Sentinel-2 product specification (the 492.4 nm series),
not the rounded mission-requirement centres. Bandwidths are the paired
full widths at half maximum from that same characterisation. A second,
nominal user-guide series is kept only for a sensitivity check.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

# name, centre nm, FWHM nm
S2A_CHARACTERISATION = (
    ("B02", 492.4, 66.0),
    ("B03", 559.8, 36.0),
    ("B04", 664.6, 31.0),
    ("B05", 704.1, 15.0),
    ("B06", 740.5, 15.0),
    ("B07", 782.8, 20.0),
    ("B08", 832.8, 106.0),
    ("B8A", 864.7, 21.0),
    ("B11", 1613.7, 91.0),
    ("B12", 2202.4, 175.0),
)

S2A_NOMINAL_HANDBOOK = (
    ("B02", 496.6, 65.0),
    ("B03", 560.0, 35.0),
    ("B04", 664.5, 30.0),
    ("B05", 703.9, 15.0),
    ("B06", 740.2, 15.0),
    ("B07", 782.5, 20.0),
    ("B08", 835.1, 115.0),
    ("B8A", 864.8, 20.0),
    ("B11", 1613.7, 90.0),
    ("B12", 2202.4, 180.0),
)

# H2Crop stores 10 Sentinel-2 bands. Their published channel means rise from
# the red edge into the near infrared and then fall in the shortwave infrared,
# which matches this order and not an order that inserts the coastal or
# water-vapour bands.
S2_BAND_ORDER = tuple(name for name, _, _ in S2A_CHARACTERISATION)
# Codes of the candidate placements in candidate_index_maps; W8 is the one-based reading of the published bands
# 130-135, built separately.
ASSIGNMENT_CODES = (
    ("W1", "drop_water_both", "Bands nearest both water-vapour windows (primary assignment)"),
    ("W2", "drop_water_1400", "Bands nearest 1400 nm"),
    ("W3", "drop_water_1900", "Bands nearest 1900 nm"),
    ("W4", "drop_overlap_alternate", "Alternate bands in the spectrometer overlap"),
    ("W5", "drop_ends", "Three bands at each end"),
    ("W6", "drop_last", "Last six mission bands"),
    ("W7", "drop_first", "First six mission bands"),
)


def load_enmap_nominal_bands(path: Path) -> tuple[np.ndarray, np.ndarray]:
    centres = []
    fwhm = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            centres.append(float(row["center_nm"]))
            fwhm.append(float(row["fwhm_nm"]))
    if len(centres) != 224:
        raise ValueError(f"expected 224 EnMAP bands, found {len(centres)}")
    return np.asarray(centres, dtype=np.float64), np.asarray(fwhm, dtype=np.float64)


def gaussian_srf(wavelengths_nm: np.ndarray, bands=S2A_CHARACTERISATION) -> tuple[np.ndarray, np.ndarray]:
    """Return weights (n_msi, n_hsi) and the Gaussian mass covered by the wavelength span.

    Each row sums to one over the supplied wavelengths. Coverage is the analytic
    Gaussian mass lying inside the observed wavelength span, before that
    renormalisation. A low coverage means the sensor band is not actually
    observed and must not be treated as measured.
    """
    wavelengths = np.asarray(wavelengths_nm, dtype=np.float64)
    if wavelengths.ndim != 1 or wavelengths.size < 2:
        raise ValueError("wavelengths must be a 1-D vector")
    if np.any(np.diff(wavelengths) <= 0):
        raise ValueError("wavelengths must be strictly increasing")
    rows = []
    coverage = []
    lo = float(wavelengths[0])
    hi = float(wavelengths[-1])
    for _, centre, fwhm in bands:
        sigma = float(fwhm) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        weights = np.exp(-0.5 * ((wavelengths - centre) / sigma) ** 2)
        total = float(weights.sum())
        if total <= 0:
            raise ValueError(f"empty SRF at {centre} nm")
        rows.append(weights / total)
        coverage.append(_gaussian_mass(lo, hi, centre, sigma))
    return np.vstack(rows), np.asarray(coverage, dtype=np.float64)


def apply_srf(spectra: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """spectra (..., n_hsi), weights (n_msi, n_hsi) -> (..., n_msi)."""
    spectra = np.asarray(spectra, dtype=np.float64)
    if spectra.shape[-1] != weights.shape[1]:
        raise ValueError(f"spectral length {spectra.shape[-1]} != {weights.shape[1]}")
    return spectra @ weights.T


def _gaussian_mass(lo: float, hi: float, centre: float, sigma: float) -> float:
    scale = sigma * math.sqrt(2.0)
    return 0.5 * (math.erf((hi - centre) / scale) - math.erf((lo - centre) / scale))


def candidate_index_maps(centres_224: np.ndarray, n_target: int) -> dict[str, np.ndarray]:
    """Pre-specified ways to place n_target stored bands onto the 224-band grid.

    H2Crop publishes 218 EnMAP channels. The mission product has 224. Which six
    channels were removed is not in the release, so several removals are scored
    later by agreement with real Sentinel-2, not by classification accuracy.
    """
    centres = np.asarray(centres_224, dtype=np.float64)
    n = int(centres.size)
    if n_target > n:
        raise ValueError("target has more bands than the reference grid")
    if n_target == n:
        return {"identity": np.arange(n, dtype=int)}
    drop_n = n - n_target

    def without(drop_idx: np.ndarray) -> np.ndarray:
        drop = set(int(i) for i in np.asarray(drop_idx).tolist())
        kept = np.array([i for i in range(n) if i not in drop], dtype=int)
        if kept.size != n_target:
            raise RuntimeError("candidate did not keep the requested band count")
        return kept

    def nearest(target_nm: float, count: int) -> np.ndarray:
        order = np.argsort(np.abs(centres - target_nm))
        return order[:count]

    maps = {
        "drop_first": without(np.arange(drop_n)),
        "drop_last": without(np.arange(n - drop_n, n)),
        "drop_ends": without(np.concatenate([np.arange(drop_n // 2), np.arange(n - (drop_n - drop_n // 2), n)])),
        "drop_water_1400": without(nearest(1400.0, drop_n)),
        "drop_water_1900": without(nearest(1900.0, drop_n)),
    }
    water = []
    for target in (1400.0, 1900.0):
        for index in nearest(target, drop_n):
            if int(index) not in water:
                water.append(int(index))
            if len(water) == drop_n:
                break
        if len(water) == drop_n:
            break
    maps["drop_water_both"] = without(np.asarray(water))
    overlap = np.where((centres >= 890.0) & (centres <= 1020.0))[0]
    # Interleaved VNIR/SWIR overlap: drop alternate channels, which is one
    # documented way to suppress the duplicate spectrometer.
    if overlap.size >= drop_n:
        maps["drop_overlap_alternate"] = without(overlap[1::2][:drop_n])
    return maps


def band_groups(wavelengths_nm: np.ndarray) -> dict[str, np.ndarray]:
    """Contiguous groups used for the ablation. Shortwave infrared is not invented."""
    wavelengths = np.asarray(wavelengths_nm, dtype=np.float64)
    groups = {
        "VIS": np.where(wavelengths < 700.0)[0],
        "red_edge": np.where((wavelengths >= 700.0) & (wavelengths < 750.0))[0],
        "NIR": np.where((wavelengths >= 750.0) & (wavelengths < 1000.0))[0],
        "SWIR1": np.where((wavelengths >= 1000.0) & (wavelengths < 1800.0))[0],
        "SWIR2": np.where(wavelengths >= 1800.0)[0],
    }
    return {name: idx for name, idx in groups.items() if idx.size > 0}
