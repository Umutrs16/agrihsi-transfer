# The conditional value of imaging spectroscopy for crop mapping: Spectral representation, temporal information and evaluation design

Analysis code, spectral metadata, out-of-fold predictions and result tables for this study.
Repository: https://github.com/Umutrs16/agrihsi-transfer

Input data are public and are downloaded from their original sources (`data_access/public_data_sources.md`).

## Contents

```
├── README.md
├── LICENSE                        MIT licence; copyright Umut Hasan
├── NOTICE.md                      third-party files
├── environment.yml                software versions used for the results
├── configs/default.json           archive URL and checksums of H2Crop, classifier settings
├── data_access/public_data_sources.md
├── metadata/
│   ├── wavelength_assignments.csv        mission band and centre of each stored band under W1-W8
│   ├── wavelength_assignment_codes.csv   definition of W1-W8
│   ├── spectral_response_weights.csv     Sentinel-2A weights on the 218 stored bands, both band readings
│   ├── class_dictionary.csv              French level-2 and level-3 classes, Czech crop groups
│   └── spatial_fold_manifest.csv         tile, acquisition-linked group and segment counts
├── predictions/                   Parquet and CSV versions of each file; columns.csv describes every column
│   ├── french_oof_predictions     68,009 segments, 123 columns
│   ├── common_test_predictions    5,791 segments of the common test set, protocols A-D
│   └── czech_predictions          13,491 Czech spectra
├── results/
│   ├── main_results.csv           paired contrasts with unrounded values
│   ├── sensitivity_analysis.csv   classifier, wavelength, shift, cloud, protocol, group and class-support analyses
│   └── supplementary_results.csv  supplementary tables in long format
├── scripts/
│   ├── data_preprocessing/        checksum, extraction, segment cache, cloud-masked spectra, band table
│   ├── spectral_simulation/       response weights and simulated-versus-stored agreement
│   ├── model_training/            out-of-fold fits (French design and Czech replication)
│   └── statistical_analysis/      contrasts from stored predictions; intervals; prediction export
├── src/agrihsi/                   analysis package
├── resources/                     class hierarchy and nominal EnMAP bands
└── outputs/                       stored scores and predictions used by the scripts
```

## Environment

```
conda env create -f environment.yml
conda activate agrihsi-transfer
```

The results were produced with Python 3.13.5 on Windows. CatBoost uses a GPU when one is available.

## Reproducing the results

1. Download the inputs (`data_access/public_data_sources.md`) and set `AGRIHSI_H2CROP` and `AGRIHSI_EO4AMS`.
2. `python scripts/data_preprocessing/prepare_h2crop.py` and `python scripts/data_preprocessing/cloud_masked_spectra.py`.
3. `python scripts/spectral_simulation/spectral_response_audit.py`.
4. The five scripts in `scripts/model_training/`, in numerical order.
5. `python scripts/statistical_analysis/saved_prediction_analyses.py`.
6. `python scripts/statistical_analysis/export_predictions.py` rewrites `predictions/` and `metadata/` after checking
   the recomputed macro-F1 values against `outputs/`.

Each stage writes under `outputs/` and reuses a stored file when it is present; delete a file to recompute it.

`python scripts/statistical_analysis/intervals_from_predictions.py` recomputes the main French contrasts and their
95% tile-resampling intervals from `predictions/french_oof_predictions.csv` alone and compares them with
`results/main_results.csv`.

## Design

- Unit of analysis: reference-defined map segments, i.e. connected regions of one level-2 class with at least 25 label
  pixels at 10 m, summarised by area-weighted means of the 30 m EnMAP pixels. Segments are not cadastral parcels.
- Outer folds: five acquisition-linked groups of Sentinel-2 tiles that share EnMAP acquisitions
  (`metadata/spatial_fold_manifest.csv`). Every model is fitted on four groups and predicts the fifth.
- Primary classifier: histogram-based gradient boosting (learning rate 0.08, 31 leaves, L2 penalty 0.1, 60
  iterations, no early stopping, class weights inversely proportional to training frequency), at least 50 training
  segments per class, at most 2,500 per class, seed 20261210.
- Macro-F1 is computed over the 22 primary level-2 classes. Intervals are 95% percentile intervals from 1,000 tile
  resamples of the paired out-of-fold predictions (land users for the Czech table); they are conditional on the fitted
  models.
- Czech folds keep all records of one LPIS land user together; the evaluation is land-user-grouped, not field-
  independent.

## Notes

- The early-stopped gradient-boosting and CatBoost fits did not store the selected number of iterations, so these
  counts are not reported.
- Predictions of protocols A and B on the common test set and of the Czech replication were recomputed for this
  package with the stored seeds; every macro-F1 equals the value stored by the original analysis.
- Prediction value -1 means that the model was not fitted for that segment (for example, models trained without
  acquisition group 3 do not predict group 3).
- Results of 40 principal components are exploratory.

## Citation

Umut Hasan. The conditional value of imaging spectroscopy for crop mapping: Spectral representation, temporal information and evaluation design. Analysis code and derived predictions: https://github.com/Umutrs16/agrihsi-transfer
