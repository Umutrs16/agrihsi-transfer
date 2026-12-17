"""Invariants for the temporal-density analysis, independent of the French data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]

from agrihsi import temporal_density as td
from agrihsi.metrics import macro_f1


def audit():
    from importlib.util import find_spec

    assert find_spec("agrihsi.density_audit") is not None, "density audit not implemented"
    from agrihsi import density_audit
    return density_audit


def test_one_token_per_day_preserves_first_valid_row_not_first_cloudy_row():
    frame = pd.DataFrame({
        "segment_id": ["a", "a", "a", "a", "b", "b"],
        "image_id": ["x_x", "y_y", "z_z", "w_w", "u_u", "v_v"],
        "s2_date": ["2022-01-01"] * 3 + ["2022-01-02"] * 3,
        "valid_fraction": [.79, .8, .99, .9, 1, 1],
        **{band: np.ones(6) for band in td.S2_BANDS},
    })
    frame.loc[4, "B12"] = np.nan
    valid = audit().clear_rows(frame)
    assert valid.image_id.tolist() == ["y_y", "z_z", "w_w", "v_v"]
    assert valid[valid.first_on_date].image_id.tolist() == ["y_y", "w_w", "v_v"]
    assert valid.loc[1, "scene"] == "y"


def test_matched_selection_honours_image_ids_month_counts_and_bin_boundaries():
    dates = ["2022-02-04", "2022-02-08", "2022-02-10", "2022-02-24", "2022-03-02"]
    shared = ["2022-02-08", "2022-02-24"]
    indices = audit().matched_indices(dates, shared)
    assert indices == [2, 3]
    with pytest.raises(ValueError):
        audit().matched_indices(dates, ["2022-02-08", "2022-02-10"])
    with pytest.raises(ValueError):
        audit().matched_indices(dates, ["2022-01-01"])


def test_offset_support_requires_exact_image_and_all_offsets():
    mod = audit()
    wanted = pd.DataFrame([dict(window="w", image_id="A_A", s2_date="2023-02-02")])
    rows = [dict(window="w", parent_id=key, offset=offset, target_date="2023-02-02",
                 s2_date="2023-02-02", image_id=image, valid_fraction=1.0,
                 **{band: .2 for band in td.S2_BANDS})
            for key in ["a", "b"] for image in ["A_A", "B_B"] for offset in mod.OFFSETS]
    rows[0]["valid_fraction"] = .7
    result = mod.paired_offsets(pd.DataFrame(rows), wanted)
    assert len(result) == 13
    assert set(result.parent_id) == {"b"}
    assert set(result.image_id) == {"A_A"}
    with pytest.raises(ValueError):
        mod.paired_offsets(pd.DataFrame(rows + [rows[-14]]), wanted)


def test_offset_ranks_use_full_precision_and_distinguish_ties():
    m = audit()
    matrix = pd.DataFrame(.8, index=["a", "b", "c"], columns=m.OFFSETS)
    matrix["zero"] = .9
    matrix["E10"] = [.8999999, .9000001, .9]
    rank = m.rank_offsets(matrix)
    assert list(rank.zero_rank) == [1, 2, 1]
    assert list(rank.tie_at_zero) == [False, False, True]
    np.testing.assert_allclose(rank.zero_minus_best_shift, [1e-7, -1e-7, 0], atol=1e-12)
    with pytest.raises(ValueError):
        m.rank_offsets(matrix.drop(columns="W30"))


def test_tile_draws_match_direct_resampling_with_false_positives_and_absent_class():
    labels = np.array([2, 6, 10])
    truth = np.array([2, 6, 2, 3, 6, 10, 6])
    pred = np.array([2, 2, 6, 2, 6, 10, 3])
    tile = np.array(["a", "b", "b", "b", "a", "c", "a"])
    draws = audit().TileDraws(truth, tile, labels, n_boot=35, seed=42)
    result = draws.score(pred)
    direct = [macro_f1(truth, pred, labels)]
    rng = np.random.default_rng(42)
    for _ in range(35):
        sampled = rng.integers(0, 3, size=3)
        index = np.concatenate([np.flatnonzero(tile == t) for t in np.unique(tile)[sampled]])
        direct.append(macro_f1(truth[index], pred[index], labels))
    np.testing.assert_allclose(result, direct)
    with pytest.raises(ValueError):
        draws.score(pred[:-1])
    with pytest.raises(ValueError):
        draws.score(np.full(len(truth), -1))


def test_intervals_use_paired_mean_in_each_draw_and_sample_sd():
    first = np.array([.04, .01, .03, .02])
    stats = audit().summarize(np.stack([first, -first, np.zeros(4)]))
    assert stats["estimate"] == 0
    assert stats["sd"] == pytest.approx(.04)
    assert stats["lo"] == 0 and stats["hi"] == 0
    assert stats["n_seeds"] == 3


def test_distinct_day_inputs_keep_row_order_and_cutoff():
    from importlib.util import find_spec

    assert find_spec("fit_density_controls") is not None
    from fit_density_controls import date_series
    frame = pd.DataFrame({
        "row": [1, 0, 0], "s2_date": ["2022-03-03", "2022-03-04", "2022-03-01"],
        "by_enmap": [True, False, True],
        **{band: [1., 2., 3.] for band in td.S2_BANDS},
    })
    index = pd.DataFrame({"enmap_date": [20220301, 20220303], "year": [2022, 2022]})
    assert date_series(frame, index, "enmap")[0][1].tolist() == [60]
    assert date_series(frame, index, "annual")[0][0][:, 0].tolist() == [3., 2.]
    with pytest.raises(ValueError):
        date_series(pd.concat([frame, frame]), index, "annual")
    with pytest.raises(ValueError):
        date_series(frame.assign(by_enmap=True), index, "enmap")


def test_count_matching_reproduces_missing_slots_and_keeps_real_spectrum():
    from importlib.util import find_spec

    assert find_spec("fit_density_controls") is not None
    from fit_density_controls import matched_vector
    days = ["2022-01-01", "2022-01-05", "2022-01-17", "2022-02-16"]
    spectra = np.repeat(np.arange(4.)[:, None], 10, axis=1)
    v = matched_vector(days, spectra, ["2022-01-01", "2022-02-16"], True)
    assert v.shape == (531,) and v[-1] == 2 and v[0] == 1 and v[40] == 3
    assert v[480:528].sum() == 2 and v[-2] == 42
    assert np.isnan(matched_vector(days, spectra, [], False)).all()
    assert matched_vector(days, spectra, [], True)[-1] == 0


def test_origins_distinguish_misaligned_empty_and_partial_headers():
    from importlib.util import find_spec

    assert find_spec("audit_spatial_support") is not None
    from audit_spatial_support import origin_audit
    records = []
    for i, (scene, x, left, width) in enumerate([
            (1, 0, 400000, 1920), (1, 64, 401920, 1920), (1, 128, 0, 0),
            (2, 0, 400000, 1920), (2, 64, 401950, 1920), (3, 0, 400000, 1600)]):
        records.append(dict(window=f"20220616T110224Z_{scene:03d}_x{x}_y0_T31TFJ",
                            x=x, y=0, xmin=left, xmax=left + width, ymin=0, ymax=1920 if width else 0))
    frame, by_acquisition = origin_audit(pd.DataFrame(records), .05)
    assert frame.reason.tolist() == ["retained", "retained", "outside", "conflict", "conflict", "no_edge"]
    assert by_acquisition.n_full.tolist() == [2, 2, 0]
    assert by_acquisition.spread_x.iloc[1] == 30
    assert np.isnan(by_acquisition.spread_y.iloc[2])


def test_summary_does_not_silently_revert_to_seed_42():
    mod = audit()
    assert hasattr(mod, "transformer_means")
    base = pd.DataFrame({
        "cutoff": "annual", "protocol": mod.T4, "representation": "T+H",
        "model": "masked_temporal_transformer", "label_set": "published_well_supported",
        "seed": [123, 2026, 42], "macro_f1": [.2, .1, .3], "n": 30,
    })
    result = mod.transformer_means(base)
    assert result.macro_f1.iat[0] == pytest.approx(.2)
    assert result.n_seeds.iat[0] == 3
    with pytest.raises(ValueError):
        mod.transformer_means(base.iloc[2:])
    with pytest.raises(ValueError):
        mod.transformer_means(base.assign(seed=42))
    assert mod.transformer_means(base.iloc[2:].assign(protocol=mod.T3)).n_seeds.iat[0] == 1


def test_nested_contrast_sign_and_input_pairing():
    from importlib.util import find_spec

    assert find_spec("score_density_audit") is not None
    from score_density_audit import contrasts
    p = {}
    for level, gain in enumerate([.1, -.2, .3, -.4], 1):
        name = f"T{level}" if level < 4 else "T4g"
        for rep, value in (("T", .4 + .02 * level), ("TM", .5), ("TH", .5 + gain)):
            p[name, rep] = np.full((1, 12), value)
    derived = contrasts(p)
    np.testing.assert_allclose(derived["T1-T4g", "I_density"], .5)
    np.testing.assert_allclose(derived["T2-T1", "conditional_change"], -.3)
    np.testing.assert_allclose(derived["T4g-T3", "temporal"], .02)
    np.testing.assert_allclose(derived["T4g", "view"] + derived["T4g", "conditional"], derived["T4g", "total"])
    with pytest.raises(ValueError):
        contrasts({**p, ("T1", "TH"): np.ones((2, 12))})


def test_shared_calendar_ranks_clear_share_then_id_not_footprint_size():
    mod = audit()
    assert hasattr(mod, "calendar_from_counts")
    candidates = pd.DataFrame({
        "tile_id": "T31TFK", "year": 2022,
        "s2_date": ["2022-01-05"] * 3 + ["2022-01-12"] * 2 + ["2022-01-25"],
        "image_id": ["c", "b", "a", "e", "d", "f"],
        "n_intersecting": [100, 10, 20, 52, 4, 10],
        "n_clear_fraction": [89, 9, 18, 25, 2, 3],
    })
    assert mod.calendar_from_counts(candidates).image_id.tolist() == ["a", "d"]


def test_public_export_has_no_run_on_import_or_personal_project():
    source = (PROJECT / "scripts/export_s2_scenes.py").read_text(encoding="utf-8")
    assert "AGRIHSI_EE_PROJECT" in source
    assert "PREVIOUS_LOG" not in source
    assert "AGRIHSI_EE_PROJECT" in (PROJECT / "scripts/export_georeference_shifts.py").read_text(encoding="utf-8")
    from export_s2_scenes import joined_image_id
    assert joined_image_id("image_image") == "image_image"
    assert joined_image_id("image") == "image_image"


def test_monthly_pixel_products_are_not_date_limited_inputs():
    from train_temporal_density import _t6_features
    with pytest.raises(ValueError, match="annual"):
        _t6_features(pd.DataFrame({"segment_id": []}), pd.DataFrame(), {}, "enmap")


def test_support_uses_fitted_flags_and_counts_not_equal_dates():
    from diagnose_temporal_support import slot_support
    matrix = np.zeros((2, 531), np.float32)
    matrix[0, [480, 481, 485]] = 1
    matrix[1, 480] = 1
    matrix[:, -1] = [5, 1]
    slots, months, observations = slot_support(matrix, 4)
    np.testing.assert_array_equal(slots, [3, 1])
    np.testing.assert_array_equal(months, [2, 1])
    np.testing.assert_array_equal(observations, [5, 1])
    with pytest.raises(ValueError):
        slot_support(matrix, 2)


def test_matched_counts_summary_handles_zero_coverage():
    from diagnose_temporal_support import summarize_counts
    summary = summarize_counts(pd.DataFrame({"S": [0, 6, 12], "T4g": [17, 20, 34]}),
                               [("S", "Shared images", 48), ("T4g", "Granules", None)])
    assert summary.loc[0, "median_missing_fraction_vs_target"] == .875
    assert summary.loc[0, "n_segments"] == 3 and summary.loc[0, "n_zero"] == 1
    assert pd.isna(summary.loc[1, "median_missing_fraction_vs_target"])


def test_header_check_does_not_use_held_out_header_or_hide_conflicts():
    from audit_spatial_support import held_out_edges
    headers = pd.DataFrame({
        "key": ["a", "a", "b", "b", "b", "c"], "window": list("ABCDEF"),
        "full": [True, True, True, True, False, True],
        "xmin": [100, 190, 200, 350, 0, 0], "ymax": [500, 470, 420, 420, 0, 0],
        "x": [0, 3, 0, 4, 1, 0], "y": [0, 1, 0, 0, 1, 1],
    })
    checks = held_out_edges(headers)
    assert checks.window.tolist() == list("ABCD")
    assert checks.error_30_m.tolist() == [0, 0, 30, 30]
    assert checks.error_10_m.tolist()[:2] == [60, 60]


def test_export_replay_recovers_frozen_clear_order_and_rejects_changed_membership():
    mod = audit()
    from prepare_density_audit import restore_order
    data = pd.DataFrame({"row": [0, 0, 0], "segment_id": "a", "image_id": ["B_B", "Z_Z", "A_A"],
                         "s2_date": "2022-05-05", "valid_fraction": [.81, .2, .82],
                         **{k: [.35, .01, .42] for k in mod.S2_BANDS}})
    reference = pd.DataFrame({"row": [0, 0], "scene": ["A", "B"], "day_order": [0, 1]})
    replay = restore_order(data, reference)
    assert mod.clear_rows(replay).scene.tolist() == ["A", "B"]
    assert set(replay.image_id) == {"Z_Z", "A_A", "B_B"}
    with pytest.raises(ValueError):
        restore_order(data, reference.iloc[:1])
    with pytest.raises(ValueError):
        restore_order(data, reference.assign(scene=["A", "C"]))


def test_shared_manifest_can_be_validated_from_non_spectral_metadata():
    from verify_density_data import validate_shared
    counts = pd.DataFrame({"tile_id": ["T30UXU"] * 2, "year": [2022] * 2,
                           "s2_date": ["2022-06-16"] * 2, "joined_id": ["A_A", "B_B"],
                           "scene": ["A", "B"], "n_intersecting": [100, 5], "n_clear_fraction": [78, 4],
                           "shared_calendar": [False, True]})
    selection = validate_shared(counts)
    assert selection.image_id.tolist() == ["B_B"]
    with pytest.raises(ValueError):
        validate_shared(counts.assign(shared_calendar=[True, False]))


def test_public_support_rejects_swapped_ids_and_substitution_of_a_date_for_an_image():
    from verify_density_data import validate_counts
    ids = pd.DataFrame(dict(segment_id=["a", "b"], tile_id="T31TFJ", year=2022, fold=3, level2=2))
    support = ids.assign(granules=[5, 2], dates=[4, 1], shared=[2, 0], shared_months=[1, 0],
                         granules_enmap=[3, 2], dates_enmap=[2, 1])
    match = pd.DataFrame(dict(segment_id=ids.segment_id, n_shared=[2, 0], n_matched=[2, 0], months=[1, 0]))
    counts = pd.DataFrame(dict(T4g=[5, 2], T4d=[4, 1], T4g_enmap=[3, 2], T4d_enmap=[2, 1],
                               S=[2, 0], S_months=[1, 0], X=[2, 0], bins=[3, 1], bins_enmap=[2, 1],
                               T3=[3, 1], T3_enmap=[2, 1]))
    validate_counts(ids, support, counts, match)
    with pytest.raises(AssertionError):
        validate_counts(ids, support, counts, match.iloc[::-1])
    with pytest.raises(AssertionError):
        validate_counts(ids, support, counts.assign(S=[2, 1]), match)
    with pytest.raises(AssertionError):
        validate_counts(ids, support.assign(dates=[5, 2]), counts, match)


def test_public_window_selection_uses_count_then_earlier_date_without_repeating_a_window():
    from verify_density_data import selected_windows
    records = pd.DataFrame(dict(window=list("ABCBD"), tile_id="T30TXR", year=2022,
                                s2_date=["2022-01-04", "2022-01-13", "2022-01-18", "2022-01-01", "2022-01-02"],
                                n=[23, 40, 8, 40, 9]))
    chosen = selected_windows(records)
    assert list(chosen.window) == ["B", "A", "D"]
    assert chosen.s2_date.iloc[0] == "2022-01-01"


def test_published_shift_differences_pair_by_window_and_use_shift_minus_zero():
    from audit_spatial_support import translation_differences
    table = pd.DataFrame({"window": ["a", "b"], "tile_id": "T31TFJ", "year": 2022,
                          "analysis": "target_image", "min_n": [8, 7], "max_n": [8, 7],
                          **{key: [.70, .81] for key in audit().OFFSETS}})
    table["zero"] = [.75, .79]
    result = translation_differences(table)
    assert len(result) == 26 and not result.duplicated(["window", "offset"]).any()
    np.testing.assert_allclose(result[result.offset == "zero"].delta, 0)
    np.testing.assert_allclose(result[result.offset == "E10"].delta, [-.05, .02])
    with pytest.raises(ValueError):
        translation_differences(table.assign(max_n=8))
