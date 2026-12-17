# The conditional value of imaging spectroscopy for crop mapping: Spectral representation, temporal sampling and evaluation design

Analysis code, spectral metadata, out-of-fold predictions and result tables for this study.
Repository: https://github.com/Umutrs16/agrihsi-transfer

Input data are public and are downloaded from their original sources (`data_access/public_data_sources.md`).

**Individual Sentinel-2 observations.** See [the reproduction guide](data_access/temporal_density.md)
and [data dictionary](data_access/density_dictionary.md). The 66,981-segment panel is a subset with reconstructed
coordinates, not a second independent sample or a validation of absolute positional accuracy. The archived
68,009-segment predictions and the Czech replication are separate analyses. `outputs/temporal_density/r4/`
adds the completed four-date Transformer, the fixed calendar-slot control, coverage rescoring and label-set gains.

## Contents

```
├── README.md
├── LICENSE                        MIT licence; copyright Umut Hasan
├── NOTICE.md                      third-party files
├── environment.yml                software versions used for the results
├── configs/default.json           archive URL and checksums of H2Crop, classifier settings
├── data_access/public_data_sources.md
├── data_access/temporal_density.md        scene exports, archive inputs and fitting order
├── data_access/density_dictionary.md      keys, observation units and paired contrasts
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
│   └── supplementary_results.csv  archive and Czech supplementary results in long format
├── scripts/
│   ├── *.py                       individual observations, coordinate checks and re-scoring
│   ├── data_preprocessing/        checksum, extraction, segment cache, cloud-masked spectra, band table
│   ├── spectral_simulation/       response weights and simulated-versus-stored agreement
│   ├── model_training/            out-of-fold fits (French design and Czech replication)
│   └── statistical_analysis/      contrasts from stored predictions; intervals; prediction export
├── src/agrihsi/                   analysis package
├── resources/                     class hierarchy and nominal EnMAP bands
└── outputs/                       stored scores and predictions used by the scripts
    ├── temporal_density/audit/    scene IDs, selections, spatial audits and paired predictions
    └── temporal_density/r4/       fixed-slot and completed four-date predictions, coverage and label-set scores
```

## Environment

```
conda env create -f environment.yml
conda activate agrihsi-transfer
```

The results were produced with Python 3.13.5 on Windows. CatBoost uses a GPU when one is available.

### Offline checks for individual observations

From the repository root (PowerShell; on Unix use `export PYTHONPATH=src`):

```powershell
$env:PYTHONPATH='src'
python scripts/verify_density_data.py
python scripts/score_density_audit.py --from-panel
python scripts/score_sampling.py
python scripts/score_support_gains.py
python scripts/audit_scene_coverage.py
```

These commands need no imagery, account or model fitting. The first reconstructs the sample, date choices
and shared calendar from derived records and checks spatial summaries. The second checks the original paired
estimates, seed SDs, 2,000-draw intervals and fold scores. `score_sampling.py` replays the completed four-date
Transformer, the fixed-slot control, coverage restrictions and acquisition-group omissions.
`score_support_gains.py` recomputes conditional gains on the 22-, 13-, 12-, 11- and 18-class sets.
`audit_scene_coverage.py` rebuilds the coverage and slot-placement summaries from the stored fractions.
Replay output is written only under `recomputed/` directories.

## Reproducing the results

1. Download the inputs (`data_access/public_data_sources.md`) and set `AGRIHSI_H2CROP` and `AGRIHSI_EO4AMS`.
2. `python scripts/data_preprocessing/prepare_h2crop.py` and `python scripts/data_preprocessing/cloud_masked_spectra.py`.
3. `python scripts/spectral_simulation/spectral_response_audit.py`.
4. The five scripts in `scripts/model_training/`, in numerical order.
5. `python scripts/statistical_analysis/saved_prediction_analyses.py`.
6. `python scripts/statistical_analysis/export_predictions.py` rewrites `predictions/` and `metadata/` after checking
   the recomputed macro-F1 values against `outputs/`.

These steps concern the archive and Czech analyses. Work in a separate copy when refitting: some steps reuse
cached outputs and others replace them. Keep the frozen identifiers for the scene-level checks.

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
- French macro-F1 uses 22 evaluation classes. The primary analyses use 1,000 paired resamples of tiles
  (land users for the Czech table). The individual-observation study uses 2,000 common tile draws, averaging
  within-seed contrasts in each draw. These intervals condition on the fits and do not measure training variation.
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

Umut Hasan. The conditional value of imaging spectroscopy for crop mapping: Spectral representation, temporal sampling and evaluation design. Analysis code and derived predictions: https://github.com/Umutrs16/agrihsi-transfer
