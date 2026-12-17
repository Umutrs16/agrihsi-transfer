# Reproducing the French individual-observation analysis

The entry points below use the repository root as working directory. On PowerShell set
`$env:PYTHONPATH='src'`; on Unix use `export PYTHONPATH=src`. See `environment.yml` for package versions.
The [data dictionary](density_dictionary.md) explains the files, protocol codes and signs.

## 1. Verify the released data without network access

Python with NumPy, SciPy, pandas and PyArrow suffices for these two commands:

```powershell
python scripts/verify_density_data.py
python scripts/score_density_audit.py --from-panel
```

The first command checks counts, dates, the scheduled granules, composition, header residuals, offset
ranks and same-day summaries. It reconstructs the T1–T3 and X selections from valid image membership.
The second starts from the frozen class predictions (not rounded published scores), checks the folds and
uses the same 2,000 tile draws for all inputs and seeds. Its output is compared with the distributed
tables and written only under `outputs/temporal_density/audit/recomputed/`. These checks do not prove
absolute position, re-extract spectra or train models. With the full environment,
`python -m pytest -q tests/test_density_audit.py` tests the selection and scoring rules on small arrays.

## 2. Optional: regenerate the inputs

Use a **separate copy** for the remaining steps. Some commands write over derived files and reuse completed
fits. Preserve the distributed `audit/segment_index.parquet`, `audit/valid_scene_membership.parquet`,
`georeference_validation_sample.csv` and `t5_scene_manifest.parquet` under `outputs/temporal_density/`.
They fix batch order, same-day ties and targets. A new collection version can change scene eligibility;
do not silently replace a missing image or combine runs from different source versions.

Download the French inputs, including `label_parcels.7z`, and the spectral response workbook as described
in [public data sources](public_data_sources.md). Install 7-Zip. `AGRIHSI_H2CROP` points to the folder
containing `h5_data.7z`, `data_list/` and `label_parcels.7z`. The packaged files under `outputs/revision/`
supply the original window dates, 22 evaluation labels and outer fold manifest.

```powershell
$env:AGRIHSI_H2CROP='D:\data\H2Crop'  # replace with the input directory
python scripts/data_preprocessing/prepare_h2crop.py
python scripts/calibrate_window_origins.py
python scripts/build_segment_geometries.py
```

The projected bounds of each window's label shapefile are read from its header. A 1,920 m square determines
the upper-left origin `(xmin − 30x, ymax + 30y)` of the date/time/scene/tile group. Both axes must agree
within 0.05 m. Partial envelopes are not used for inference and must fit inside the predicted window.
This is a numerical agreement test within the release, not a geolocation accuracy specification. The
10 m reference components are transformed from UTM zones 30–32 north to EPSG:4326 for export. Their
order is matched to the released segment IDs, not to the order in which parallel jobs finish.

### Earth Engine and Drive

Only the export commands submit tasks. Use your own authorised Earth Engine account, Cloud project with
Earth Engine enabled, available quota and Drive space. Authenticate locally following the
[Earth Engine Python guide](https://developers.google.com/earth-engine/guides/auth).
Do not add credentials, task records, source tables or geometries to the repository.

```powershell
$env:AGRIHSI_EE_PROJECT='your-earth-engine-project'
python scripts/export_s2_scenes.py scenes
python scripts/export_s2_scenes.py monthly
```

Wait for the tasks to finish. Manually copy the CSV files from Drive folder `H2Crop_temporal_density`
to `outputs/temporal_density/s2_tables/`, keeping the export names. The study had 186
`H2CropS2_full_*.csv` and 186 `H2CropS2m_full_*.csv` files. The local `s2_export_tasks.json` is a submission
record, not a guarantee of task success. Resolve failed exports in Earth Engine before continuing.

```powershell
python scripts/export_s2_scenes.py manifest
python scripts/export_s2_scenes.py shared
python scripts/export_georeference_shifts.py
```

`manifest` is local. It reconstructs the calendar from all scene batches and checks it against the
distributed 957 tile–date–image choices. `shared` exports monthly pixel composites of these images;
the shift script uses the frozen target keys. Copy the resulting 186 `H2CropS2t5_full_*.csv` and 33
`H2CropS2shift_*.csv` files to the same local folder. Keep one copy per batch. Do not rename files
to change sort order. Predicted classes and model scores are not used in any query.

### Query and selection details

- Query the full footprint of each batch of at most 400 segments from one analysis tile and year.
  The time ranges are `[2022-01-01, 2023-01-01)` and `[2023-01-01, 2024-01-01)`. The surface
  reflectance and Cloud Score+ collections are inner-joined by `system:index`. Adjacent footprints
  are included. A scene's native tile may differ from the segment's tile.
- At 10 m in the analysis tile's UTM CRS, require `cs >= 0.60`, SCL not in
  `{0, 1, 3, 7, 8, 9, 10, 11}` and valid masks for B2, B3, B4, B5, B6, B7, B8, B8A, B11 and B12.
  Scale by 0.0001. Take band means over clear pixels; a valid segment–granule needs ten finite
  band means and `valid_fraction >= 0.80`. Keep the first row per segment/image/date. No interpolation.
- For retrospective series select records on or before the EnMAP acquisition before deriving any slots,
  averages or summaries. Month length `D` gives four bins with edges `1 + kD/4`, `k = 0,...,4`;
  boundary days go to the later bin. T3 chooses the valid observation nearest the midpoint in each
  non-empty bin. T1 chooses the T3 date nearest day 15.5. T2 adds the T3 date farthest from T1 if
  possible. Ties use the earlier date, then the first eligible record in the stored order. This is
  not a ranking by reflectance or crop. T4g retains all valid records; T4d keeps the first per day.
- For S, pool batches of a tile–year. Rank candidates by the proportion of their intersecting rows
  with `valid_fraction >= 0.80`, requiring at least 0.50. Take the highest proportion per day,
  breaking ties by ascending joined ID. Apply the T3 bin rule to those dates. Check each segment
  on the exact image, not any image on the scheduled day. X takes that segment's T3 selection in
  precisely the bins occupied by S. T5 and T6 average clear pixels across a month before the segment
  mean and do not apply the scene-level segment threshold. These four protocols are annual only.
- For the shift check use up to three distinct windows per tile–year ranked by descending same-day
  segment support then earlier date, and the eight largest available components per window. The
  exported image ID and date in the frozen sample specify the exact target. Compare positions on
  identical rows passing all thirteen translations. Do not optimise the coordinates on this check.

## 3. Optional: rebuild and refit

Run the following in order in the separate copy. `prepare_density_audit.py` restores within-day
export order from the compact membership file and fails if eligibility has changed. It builds a local
spectral input not included here. `--verify` instead compares an existing reconstruction row by row.

```powershell
python scripts/prepare_density_audit.py
python scripts/audit_spatial_support.py
python scripts/train_temporal_density.py
python scripts/train_phenology_hgb.py
python scripts/train_temporal_transformer.py
python scripts/fit_density_controls.py hgb
python scripts/fit_density_controls.py transformer
python scripts/diagnose_temporal_support.py
python scripts/verify_density_data.py
python scripts/score_density_audit.py
python scripts/score_density_audit.py --from-panel
```

The original T4 fits retain valid granules. `fit_density_controls.py` adds the one-record-per-date
T4d sensitivity with the same two model families and verifies the S replay before fitting X.
The HGB controls used `OMP_NUM_THREADS=5`, `MKL_NUM_THREADS=2`; the date-level Transformer used 2 and 2.
The Transformer uses PyTorch 2.11.0 with CUDA when available. Random seeds are fixed, but independent
fits need not be bit-identical across devices or package builds. The archived prediction panel is the
reference for reproducing the reported statistics. To repeat that check against the original rather than
a freshly fitted panel, use an untouched distribution as in step 1.

## 4. Fixed slots, completed four-date sequences and coverage

These checks use the same segments and do not replace the original panel. T3 keeps at most four dates
in each month. That selection tests observation density; it does not reconstruct the compositing rules
of the source archive. T3f writes those same HGB observations into fixed calendar bins. The Transformer
T3 sequence uses seeds 42, 123 and 2026 and includes the simulated multispectral control. The original
seed-42 T and TH predictions are reused.

Offline, from the released files:

```powershell
python scripts/score_sampling.py
python scripts/score_support_gains.py
python scripts/audit_scene_coverage.py
```

`score_sampling.py` replays paired estimates, seasonal-extent contrasts, coverage restrictions and
acquisition-group omissions. Omitting group 3 resamples the 17 remaining tiles. `score_support_gains.py`
recomputes conditional gains on the label sets in `r4/evaluation_sets.csv`. `audit_scene_coverage.py`
rebuilds coverage and slot-placement summaries from `r4/coverage_fractions.parquet`. Each command
writes only under a `recomputed/` directory.

Optional refitting belongs in a separate copy that already has `scene_features.npz`, the daily inputs
and the original T3 predictions. It does not upload labels or predictions.

```powershell
python scripts/fit_sampling_controls.py hgb
python scripts/fit_sampling_controls.py transformer
python scripts/audit_scene_coverage.py --build
python scripts/score_sampling.py --build
```

`--build` for coverage reads local segment polygons and scene exports, and public scene footprints
from Earth Engine. The cached footprints and raw exports are not part of this repository.
