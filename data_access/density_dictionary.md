# Supplementary data: individual Sentinel-2 observations in France

This dictionary applies to Tables S23–S41 and Figs. 9, 10, S3 and S4. Paths below are relative to
`outputs/temporal_density/` in the analysis package, or to the top-level supplementary data directory.
CSV files are UTF-8; Parquet files can be opened with `pandas.read_parquet`. Missing statistics denote
unavailable or unestimated quantities, not zero. All files contain derived data or identifiers, not image data.

## Keys and observation units

- `audit/segment_index.parquet`: each zero-based row identifies one reference-defined segment.
  `segment_id` combines a window ID and a within-window component index. `cache_row` indexes the original
  H2Crop cache instead; it is **not** the row identifier used below. `level2` is the reference label.
  `tile_id` is the analysis tile, `fold` is its acquisition-linked test group and `enmap_date` is YYYYMMDD.
  The 66,981 rows are retained from 68,009; the other 1,028 are not part of any scene-level fit.
- `audit/scene_manifest.csv`: one analysis tile–year–image per row (18,848 rows, 4,632 distinct native
  granules). Concatenate `COPERNICUS/S2_SR_HARMONIZED/` with `scene` for the Earth Engine asset ID.
  `joined_id` is the repeated index produced by the Cloud Score+ inner join, not two observations.
  `s2_date` is the acquisition date. The native MGRS tile suffix can differ from `tile_id`.
  `n_intersecting` is the number of intersecting segment rows; `n_clear_fraction` counts those at least
  80% clear. `n_valid` also requires ten finite band means. `n_first` counts the first valid record on
  each segment–date. `shared_calendar` marks an image scheduled for that tile, not universal coverage.
- `t5_scene_manifest.parquet`: 957 scheduled tile–date–image combinations used by S and T5.
  `image_id` uses the joined ID. `month` is one-based.
- `audit/valid_scene_membership.parquet`: 5,292,568 valid segment–granule records. `row` points to
  `segment_index`, `scene` to the native image index. Join via the segment's analysis tile and year
  as well as `scene`. `day_order` is zero-based within a segment–date in frozen export order.
  `shared` requires the scheduled image itself; `by_enmap` includes the EnMAP date. Each of the 186
  Parquet row groups preserves one lexicographically ordered source batch.
- `audit/selected_dates.parquet`: 3,445,604 segment–dates (T4d). `scene` is the granule with `day_order=0`.
  A nonempty `scheduled` gives the valid S granule, which can differ from `scene`. T1/T2/T3 and X
  booleans apply to `scene`. `_enmap` suffixes indicate that selection was repeated after truncation.
- `audit/support.parquet`, `audit/observation_counts.parquet` and `audit/matched_support.parquet`:
  per-segment counts in the index order. `scheduled` here is a count; `S` counts only valid scheduled
  observations. `no_intersection` identifies wholly missing S and X vectors. `different_spectra` compares
  their reflectance slots before imputation. Gaps are days between distinct dates or from the latest
  preceding or coincident valid date to EnMAP. `audit/observation_protocol_summary.csv`,
  `audit/support_summary.json` and `audit/acquisition_group_coverage.csv` give the corresponding summaries.

## Protocols and predictive contrasts

`annual` uses the calendar year; `enmap` is retrospective through the acquisition date. T0 is the
archive monthly series, truncated by its reference dates where applicable. T1/T2/T3 select up to
one/two/four dates per month. T4g includes all valid granules; T4d uses one record per distinct date.
HGB averages T4g or T4d inside 48 fixed bins. The Transformer retains individual granule or date tokens.
S is the tile-shared calendar. X uses segment-specific choices matched to the occupied bins of S.
T5 and T6 are full-month pixel means of scheduled and all linked images, respectively, then segment
means. Ph denotes 121 summaries of all qualifying granules (Table S31).

- `audit/oof_panel.parquet`: one row per segment. Prediction columns have the form
  `<model>_<cutoff>_<protocol>_<input>_<seed>`; values are predicted class IDs. `T` is Sentinel-2,
  `TM` adds ten bands simulated from the same EnMAP observation, `TH` adds all 218 EnMAP bands and
  `TPCA` adds 40 components. `audit/labels.json` contains the 22 evaluation classes. Other reference
  labels still contribute false positives. A class without true support in a fold or draw is omitted
  from that macro-average.
- `audit/estimates.csv`: one row per model, cutoff, protocol (or ordered contrast) and measure.
  `estimate`, `lo`, `hi` and `sd` are in **raw macro-F1 units**. Multiply differences and their
  intervals or SDs by 100 for percentage points. Absolute scores are not percentages. `view` = TM − T;
  `conditional` = TH − TM; `total` = TH − T; `pc40_vs_M` = TPCA − TM. `temporal` and
  `conditional_change` compare the T score and conditional gain in the indicated first-minus-second
  order. `I_density` uses T1 minus T4g or T4d; `I_composite` uses T5 minus S.
- `audit/transformer_by_seed.csv`: pooled held-out scores and contrasts by training seed.
  `audit/transformer_folds.csv`: test segment count `n`, present evaluation classes `n_labels`, scores
  and paired differences for each seed and fold. Pooled macro-F1 is not the mean of the fold scores.
  In this original panel, T3 has only seed 42 and no TM control. The completed three-seed T3
  panel, including TM, is in `r4/` and is not part of these original tables.
- `audit/hgb_leave_group.csv`: annual T4g − T1 for T after omitting predictions from the specified
  group, with no refitting. `audit/hgb_class_gains.csv`: exploratory class-level TH − TM.

Differences pair the same held-out subjects, folds and, where relevant, training seed. The resampling
unit is the analysis tile, including all its years and segments. Each draw samples 31 tiles with
replacement (fewer for group omissions), using NumPy `default_rng(20261210)` and sorted unique tile
IDs. The bounds are the 2.5th and 97.5th percentiles of 2,000 draws. Within each draw we compute the
paired difference for each seed, then average the three differences (42, 123, 2026). `sd` is the
sample SD of the three observed estimates, not their standard error. The interval holds the fitted
models fixed; it does not account for random training variation, other acquisition groups or multiplicity.

## Spatial and radiometric diagnostics

- `audit/acquisition_origins.csv`: 217 date–time–scene–tile groups. `n_headers` and `n_full` count
  window shapefile headers and 1,920 m squares. Origins and spreads are in tile UTM metres.
  `audit/held_out_headers.csv` gives the largest absolute axis residual predicted from the other full
  headers at 10 and 30 m per filename index unit. `audit/origin_tolerances.csv` compares acceptance
  rules. These are internal consistency checks, not independent survey errors.
- `audit/window_centres_lambert93.csv`: retained window centres in **kilometres** (EPSG:2154).
  `audit/excluded_windows.csv` and `audit/excluded_groups.csv`: primary windows and grouped losses;
  `no_edge`, `conflict`, `outside` mean no full header, inconsistent origins and failed containment.
  `audit/composition_{year,tile,fold,level2,joint}.csv` compare all, retained and omitted reference labels.
  Shares use their own column populations; `retention` is the within-row retained fraction.
- `georeference_validation_sample.csv`: 94 fixed window, date and joined-image keys.
  `audit/offset_windows.csv` gives the unrounded correlations at zero and E/W/N/S 10, 20 and 30 m.
  `date_only` reproduces the earlier finite-spectra comparison by date; `target_image` fixes the planned image
  and the same segments passing the quality rule at all 13 positions. In the latter, `min_n=max_n=8`
  identifies the 90 complete windows. Smaller sets are descriptive. `zero_rank` is one plus the count
  of strictly higher correlations. Positive `zero_minus_best_shift` favours zero.
  `audit/offset_membership.csv` lists the 744 segment IDs shared by all translations within each window.
  `audit/offset_pairs.csv` lists all 94 × 13 position comparisons: `delta` is the plotted difference
  `r(shift) − r(0)`, so a positive value favours the shift. `audit/offset_by_tile_year.csv` and
  `audit/offset_summary.json` aggregate these rows. No position was selected by maximising correlation.
- `audit/same_day_windows.csv`: one row per window–date. `n` counts segment–date pairs. For each pair,
  `bias` is the median band difference (harmonized minus stored), `rmse` the root mean squared band
  difference and `sam` the spectral angle in degrees. The file reports their segment medians.
  `r` is the median over variable bands of across-segment Pearson correlations for at least eight
  segments. `audit/radiometry.json` summarises window–date medians before and from 25 January 2022.
  `shifted_bias` subtracts 0.1 from the stored values only for a diagnostic. No correction was fitted.

## Completed four-date, fixed-slot and coverage results

`r4/` keeps the original 66,981 segments and adds vectors that were not in the first scene-level panel.
No class was relabelled and no low-coverage record was removed before fitting.

- `r4/predictions/`: held-out class IDs for the additional fits. Transformer T3 uses seeds 42, 123 and 2026
  for T, TM and TH, annually and through the EnMAP date. The original seed-42 T and TH vectors stay in
  `audit/oof_panel.parquet` and are not repeated here. HGB T3f uses seed 20261210. Each `.json` stores the
  SHA-256 and macro-F1 of the adjacent `.npy`. `*_inputs.json` stores hashes of the spectral inputs used
  for those fits; the spectra themselves are not included.
- `r4/oof_panel.parquet`: the original panel plus the 20 additional prediction columns.
- `r4/estimates.csv`, `transformer_by_seed.csv` and `transformer_folds.csv`: the same measures as the
  original tables, now including T3f and the completed T3 conditional gain. T3f uses the same dates,
  images and spectra as packed T3, written into fixed calendar bins.
- `r4/extent.csv`: conditional gain through the EnMAP date minus the annual conditional gain.
- `r4/coverage_fractions.parquet`: segment–granule records whose footprint coverage C or clear fraction Q
  is not 1. Missing records in this sparse file are exactly 1. `coverage_summary.csv` and
  `coverage_by_segment.parquet` are the aggregates. `slot_placement.csv` counts T3 dates that move when
  packed positions are replaced by calendar bins.
- `r4/sampling_influence.csv` and `coverage_gains.csv`: rescoring of stored predictions. `omit3` draws
  the 17 tiles that remain after acquisition group 3 is removed. It does not draw from the original 31
  and does not refit the models.
- `r4/evaluation_sets.csv` and `support_by_fold.csv`: label sets defined from training support before
  looking at scores. `label_scores.csv` gives absolute scores. `support_gains.csv` gives T, TM, TH and
  the conditional gain for the annual and date-limited Transformer on those sets. The 11-class set requires
  at least 50 fitting segments in every located fold after the monitoring tile is removed.

T3 selects at most four dates in a month. That selection tests observation density. It does not
reconstruct the compositing rules of the H2Crop archive.

Source products: H2Crop (Li et al., doi:10.1016/j.rse.2026.115525); modified Copernicus Sentinel
data (2022–2023) and Google Cloud Score+ for Sentinel-2 via Earth Engine. The source products and
credentials are not included. The associated analysis package provides the scripts for reproduction.
