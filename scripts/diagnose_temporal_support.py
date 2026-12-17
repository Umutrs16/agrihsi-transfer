"""Observation support on the exact fitted segment and image IDs.

Does not select new validation windows or recompute the saved test predictions.
Use audit_spatial_support.py for radiometry and score_density_audit.py for S30.
"""

import json
import numpy as np
import pandas as pd

from agrihsi.density_audit import T1, T2, T3, T4
from agrihsi.temporal_density import S2_BANDS
from prepare_density_audit import AUDIT, OUT, PROJECT
from train_temporal_density import _read_composite


def slot_support(matrix, capacity):
    slots = 12 * capacity
    if matrix.shape[1] != slots * (len(S2_BANDS) + 1) + 3:
        raise ValueError("unexpected feature dimension")
    flags = matrix[:, slots * len(S2_BANDS):-3].reshape(-1, 12, capacity)
    if not np.isin(flags, (0, 1)).all():
        raise ValueError("invalid slot status")
    return (flags.sum((1, 2)).astype(int), flags.any(axis=2).sum(axis=1),
            matrix[:, -1].astype(int))


def summarize_counts(detail, specs):
    rows = []
    for key, name, target in specs:
        v = detail[key]
        q1, med, q3 = v.quantile([.25, .5, .75])
        rows.append(dict(code=key, protocol=name, target_observations=target,
                         n_segments=v.count(), n_zero=v.eq(0).sum(), median=med,
                         q25=q1, q75=q3, mean=v.mean(),
                         median_missing_fraction_vs_target=1 - med / target if target else None))
    return pd.DataFrame(rows)


def _group_rows(frame: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    published = manifest.groupby("fold", as_index=False)["n_segments"].sum()
    published_tiles = manifest.groupby("fold")["tile"].nunique()
    rows = []
    for fold, block in frame.groupby("fold"):
        published_n = int(published.loc[published["fold"] == fold, "n_segments"].iloc[0])
        rows.append({
            "acquisition_group": int(fold),
            "published_segments": published_n,
            "located_segments": int(len(block)),
            "retention": round(len(block) / published_n, 4),
            "published_tiles": int(published_tiles.loc[fold]),
            "located_tiles": int(block["tile_id"].nunique()),
            "n_2022": int((block["year"] == 2022).sum()),
            "n_2023": int((block["year"] == 2023).sum()),
        })
    return pd.DataFrame(rows).sort_values("acquisition_group")


def observations():
    index = pd.read_parquet(AUDIT / "segment_index.parquet")
    support = pd.read_parquet(AUDIT / "support.parquet")
    match = pd.read_parquet(AUDIT / "matched_support.parquet")
    for frame in (support, match):
        np.testing.assert_array_equal(index.segment_id, frame.segment_id)
    np.testing.assert_array_equal(match.n_matched, support.shared)
    np.testing.assert_array_equal(match.months, support.shared_months)
    detail = index.drop(columns="cache_row").copy()
    with np.load(OUT / "scene_features.npz") as saved:
        for mode, suffix in (("annual", ""), ("enmap", "_enmap")):
            for code, key, capacity in (("T1", T1, 1), ("T2", T2, 2), ("T3", T3, 4), ("T4g", T4, 4)):
                matrix = saved[f"{mode}|{key}"]
                slots, months, count = slot_support(matrix, capacity)
                detail[code + suffix] = count
                if key == T4:
                    detail["bins" + suffix] = slots
                    detail["T4d" + suffix] = support["dates" + suffix]
                    np.testing.assert_array_equal(slots, detail["T3" + suffix])
                    np.testing.assert_array_equal(count, support["granules" + suffix])
                else:
                    np.testing.assert_array_equal(slots, count)
                np.testing.assert_array_equal(months, detail["T1" + suffix])
    detail["S"] = support.shared
    detail["S_months"] = support.shared_months
    detail["X"] = match.n_matched
    detail["no_intersection"] = match.no_intersection
    detail["different_spectra"] = match.different_spectra
    if detail.loc[detail.no_intersection, ["S", "X"]].to_numpy().any():
        raise ValueError("a segment outside all shared footprints cannot have a matched date")
    calendar = pd.read_parquet(OUT / "t5_scene_manifest.parquet").groupby(["tile_id", "year"]).size()
    detail["scheduled"] = calendar.reindex(pd.MultiIndex.from_frame(index[["tile_id", "year"]])).to_numpy()
    for key, prefix in (("T5", "t5"), ("T6", "m")):
        composite = _read_composite(f"H2CropS2{prefix}_full_*.csv")
        if composite is None or set(composite.segment_id) != set(index.segment_id):
            raise ValueError(f"incomplete {key} input")
        finite = composite.month.notna() & np.isfinite(composite[list(S2_BANDS)]).all(axis=1)
        by_id = composite[finite].groupby("segment_id").month.nunique()
        detail[key] = by_id.reindex(index.segment_id, fill_value=0).to_numpy()
    days = pd.read_parquet(AUDIT / "daily_inputs.parquet", columns=["row", "s2_date", "by_enmap"])
    days["day"] = pd.to_datetime(days.s2_date, format="%Y-%m-%d")
    before = days[days.by_enmap].groupby("row").day.max()
    detail["gap_before_enmap_days"] = (pd.to_datetime(index.enmap_date, format="%Y%m%d") - before).dt.days
    gaps = days.groupby("row").day.diff().dt.days
    if (gaps <= 0).any() or not detail.gap_before_enmap_days.ge(0).all():
        raise ValueError("non-chronological sequence or incorrect EnMAP cutoff")
    detail["max_gap_t4"] = gaps.groupby(days.row).max()
    detail["mean_gap_t4"] = gaps.groupby(days.row).mean()
    detail["n_archive_months"] = 12
    # Keep the original dated counts as explicit aliases for the preparation checks.
    for code in ("T1", "T2", "T3", "T4d"):
        for suffix in ("", "_enmap"):
            detail["n_" + code[:2].lower() + suffix] = detail[code + suffix]
    detail["n_shared"] = detail.S
    detail["n_shared_months"] = detail.S_months
    detail["n_t3_months"] = detail.T1
    detail["n_shared_calendar"] = detail.scheduled
    for keys in (["T1", "T2", "T3", "T4d", "T4g"], ["S", "T3"], ["S_months", "T1"]):
        if not (np.diff(detail[keys].to_numpy(), axis=1) >= 0).all():
            raise ValueError("non-nested supports")
    return detail


def main():
    detail = observations()
    specs = [
        ("n_archive_months", "T0: stored months", 12),
        ("T1", "T1: one per month", 12), ("T2", "T2: two per month", 24),
        ("T3", "T3: four per month", 48), ("T4g", "T4g: valid granules", None),
        ("T4d", "T4d: distinct dates", None), ("bins", "T4g/d: occupied HGB bins", 48),
        ("scheduled", "Shared: scheduled images", 48), ("S", "S: valid scheduled images", 48),
        ("S_months", "S and X: occupied months", 12), ("X", "X: matched selections", 48),
        ("T5", "T5: finite composite months", 12), ("T6", "T6: finite composite months", 12),
        ("T1_enmap", "T1: one per month", None), ("T2_enmap", "T2: two per month", None),
        ("T3_enmap", "T3: four per month", None), ("T4g_enmap", "T4g: valid granules", None),
        ("T4d_enmap", "T4d: distinct dates", None), ("bins_enmap", "T4g/d: occupied HGB bins", None),
        ("max_gap_t4", "Maximum annual gap (days)", None),
        ("gap_before_enmap_days", "Gap to EnMAP (days)", None),
    ]
    summary = summarize_counts(detail, specs)
    groups = _group_rows(detail, pd.read_csv(PROJECT / "outputs/revision/spatial_fold_manifest.csv"))
    for folder in (OUT, AUDIT):
        summary.to_csv(folder / "observation_protocol_summary.csv", index=False)
        groups.to_csv(folder / "acquisition_group_coverage.csv", index=False)
    detail.to_parquet(OUT / "segment_observation_counts.parquet", index=False, compression="zstd")
    detail[[key for key, _, _ in specs]].to_parquet(AUDIT / "observation_counts.parquet", index=True)
    for col, name in (("level2", "class"), ("tile_id", "tile"), ("year", "year")):
        by = detail.groupby(col)
        table = by[[key for key, _, _ in specs]].median()
        table.insert(0, "n", by.size())
        table.to_csv(OUT / f"observation_by_{name}.csv")
    info = dict(n_segments=len(detail), granules=int(detail.T4g.sum()), dates=int(detail.T4d.sum()),
                annual_duplicates=int((detail.T4g > detail.T4d).sum()),
                cutoff_duplicates=int((detail.T4g_enmap > detail.T4d_enmap).sum()),
                shared=int(detail.S.sum()), no_valid_shared=int(detail.S.eq(0).sum()),
                no_intersection=int(detail.no_intersection.sum()),
                different_spectra=int(detail.different_spectra.sum()),
                same_day_enmap=int(detail.gap_before_enmap_days.eq(0).sum()))
    print(summary[["protocol", "median", "q25", "q75", "n_zero"]].to_string(index=False))
    print(info)
    (AUDIT / "support_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    # Refresh legacy local readers without modifying the frozen validation sample.
    old = OUT / "temporal_support_diagnostics.json"
    if old.exists() and (AUDIT / "radiometry.json").exists():
        previous = json.loads(old.read_text(encoding="utf-8"))
        previous["shared_versus_per_segment"] = dict(
            median_per_segment_four_per_month=float(detail.T3.median()),
            median_shared_valid_scenes=float(detail.S.median()),
            median_shared_calendar=float(detail.scheduled.median()),
            median_scenes_lost=float((detail.T3 - detail.S).median()),
            fraction_shared_below_24=float(detail.S.lt(24).mean()),
            median_shared_months=float(detail.S_months.median()),
            median_per_segment_t3_months=float(detail.T1.median()))
        same = json.loads((AUDIT / "radiometry.json").read_text(encoding="utf-8"))["all"]
        previous.update(same_day_pairs=same["pairs"], same_day_windows=same["windows"],
                        same_day_correlation_median=same["r"], same_day_bias_median=same["bias"],
                        same_day_rmse_median=same["rmse"], same_day_sam_median=same["sam"],
                        same_day_bias_after_minus_0p1=same["shifted_bias"])
        previous["definitions"]["shared_calendar"] = (
            "Exact scheduled image required; eligible when at least half the intersecting rows are 80% clear.")
        old.write_text(json.dumps(previous, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
