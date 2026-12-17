# Public data sources

All inputs are public. Nothing below is redistributed in this package; the folder names are the defaults read by the
scripts and can be changed with the environment variables shown.

## French H2Crop archive (Li et al., 2026, Remote Sensing of Environment, doi:10.1016/j.rse.2026.115525)

Download directory: https://glass.hku.hk/casual/H2Crop/

| File | Use | Expected SHA-256 (`configs/default.json`) |
|---|---|---|
| `h5_data.7z` | EnMAP windows (64 × 64 pixels at 30 m, 218 bands), Sentinel-2 monthly composites, labels | `h5_sha256` |
| `data_list/train.txt`, `val.txt`, `test.txt` | window lists of the release | — |
| `H2Crop.sha256` | published checksums | — |
| `label_parcels.7z` | projected window envelopes from `.shp` headers for the individual-observation analysis | `label_parcels_sha256` |
| `prior_parcels.7z` | checksum only | `prior_parcels_sha256` |

Place the files in one folder and set `AGRIHSI_H2CROP` to it (default `J:\AgriHSI-Data\H2Crop`). Then run
`scripts/data_preprocessing/prepare_h2crop.py`, which verifies the checksums, extracts the archive with 7-Zip and
writes the segment cache `cache/parcels.npz` in the same folder. The class hierarchy is the Apache-2.0 table
`resources/cascade_labels.csv` of https://github.com/flyakon/H2Crop.

The archive evaluation has 68,009 reference-defined segments in 2,510 selected windows of 34 Sentinel-2 tiles.
Segments are connected regions of one reference class in the 10 m label raster, not cadastral parcels.
The coordinate reconstruction retained 2,457 windows and 66,981 segments across 31 tiles. The shapefiles
are part of the same release, not independent survey control.

## Sentinel-2 surface reflectance and pixel quality

- [COPERNICUS/S2_SR_HARMONIZED](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)
  (contains modified Copernicus Sentinel data, 2022–2023).
- [GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_CLOUD_SCORE_PLUS_V1_S2_HARMONIZED)
  (Google, Cloud Score+ for Sentinel-2; band `cs`, not `cs_cdf`).

The analysis joins the collections on `system:index`. Image identifiers, dates and inclusion flags are in
`outputs/temporal_density/audit/`; source images, per-segment reflectance, vector files and account data are not
included. Re-export requires the user's own Earth Engine access and Google Drive. See
[the reproduction guide](temporal_density.md) for the query, quality filters and selections.

## Czech EnMAP table (Lukeš, 2024, doi:10.5281/zenodo.14160887)

Record: https://zenodo.org/records/14160887 (file `EO4AMS.ZIP`). Extract it and set `AGRIHSI_EO4AMS` to the folder that
contains `03_Plodiny2023_2024_EnMAP.csv` (default `J:\AgriHSI-Data\external\eo4ams\extracted`). The PRISMA and
Sentinel-2 comparison reads the paired PRISMA–Sentinel-2 table of the same release. Records are crop records of LPIS
land-parcel parts (DPB). The grouping key `ID_UZ` is the LPIS land-user identifier; its meaning is documented in the
public LPIS attribute description of the Czech Ministry of Agriculture
(https://agrigis.gov.cz/portal/sharing/rest/content/items/44182e9fe18b44d5a71f928bd3aa8086/data).

## Sentinel-2 spectral response functions

ESA document COPE-GSEG-EOPG-TN-15-0007, version 4.0 (Sentinel-2 Spectral Response Functions 2024), from
https://sentiwiki.copernicus.eu/__attachments/a_ece6183b6698587e7ecd9804974bece3d82e39e151aa5aeca9d8fd95e1f1558c/COPE-GSEG-EOPG-TN-15-0007%20-%20Sentinel-2%20Spectral%20Response%20Functions%202024%20-%204.0.xlsx
Save it as `resources/S2_SRF_v4.xlsx`. The weights on the stored EnMAP bands are already in
`metadata/spectral_response_weights.csv`.

## Nominal EnMAP band table

`resources/enmap_l2a_nominal_bands.csv` (included) was transcribed with
`scripts/data_preprocessing/extract_enmap_wavelengths.py` from the DLR tutorial notebook
https://github.com/dlr-eoc/ukis-data-tutorials/blob/main/enmap/enmap_datasets.ipynb. The H2Crop files have no band
table; `metadata/wavelength_assignments.csv` gives the eight assignments of the 218 stored bands to mission bands.
