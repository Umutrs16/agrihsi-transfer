"""Test the new contrasts without raw spectra, network access or training."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]

from agrihsi.temporal_density import S2_BANDS


def api():
    from importlib.util import find_spec

    assert find_spec("agrihsi.sampling") is not None, "sampling checks are missing"
    from agrihsi import sampling
    return sampling


def february():
    chosen = pd.DataFrame({"row": [0, 0], "s2_date": ["2022-02-08", "2022-02-22"],
                           **{band: [.25, .75] for band in S2_BANDS}})
    old = np.full((1, 531), np.nan, np.float32)
    old[0, 40:50] = .25
    old[0, 50:60] = .75
    old[0, 480:528] = 0
    old[0, 484:486] = 1
    old[0, -3:] = [14, 14, 2]
    return chosen, old


def test_fixed_slots_and_transformer_use_exactly_the_packed_observations():
    chosen, old = february()
    before = old.copy()
    series, fixed = api().t3_design(chosen.iloc[::-1], old)
    np.testing.assert_array_equal(before, old)
    np.testing.assert_array_equal(np.flatnonzero(fixed[0, 480:528]), [5, 7])
    np.testing.assert_array_equal(series[0][1], [39, 53])
    np.testing.assert_array_equal(fixed[0, :480].reshape(-1, 10)[[5, 7]], series[0][0])
    np.testing.assert_array_equal(fixed[0, -3:], old[0, -3:])
    assert np.isnan(fixed[0, :50]).all() and np.isnan(fixed[0, 60:70]).all()


def test_fixed_slots_reject_collisions_or_changed_source():
    chosen, old = february()
    with pytest.raises(ValueError, match="bin"):
        api().t3_design(chosen.assign(s2_date=["2022-02-08", "2022-02-12"]), old)
    old[0, 40] = .9
    with pytest.raises(ValueError, match="spectra"):
        api().t3_design(chosen, old)


def test_only_missing_input_combinations_are_requested():
    jobs = api().t3_jobs()
    assert len(jobs) == len(set(jobs)) == 14
    for cut in ("annual", "enmap"):
        assert {(seed, rep) for m, seed, rep in jobs if m == cut} == {
            (42, "TM"), *((seed, x) for seed in (123, 2026) for x in ("T", "TM", "TH"))}


def test_footprint_denominator_is_not_its_clear_fraction():
    from shapely import box
    segment = np.array([box(0, 0, 20, 20)] * 3)
    images = np.array([box(0, 0, 5, 20), box(0, 0, 18, 20), box(-1, -1, 21, 21)])
    c = api().area_fraction(segment, images)
    np.testing.assert_allclose(c, [.25, .90, 1])
    values = api().effective(c, np.array([1, .80, .80]))
    np.testing.assert_allclose(values, [.25, .72, .80])
    with pytest.raises(ValueError, match="quality"):
        api().effective(c, [.79, 1, 1])


def test_same_day_smaller_first_and_native_are_distinct_checks():
    x, y = "T30TXR", "T30TXS"
    records = pd.DataFrame({"row": [0, 1, 0, 1], "day_order": [1, 0, 0, 0],
                            "scene": [f"20220501T000000_{x}", f"20220501T000000_{x}",
                                      f"20220501T000000_{y}", f"20220502T000000_{y}"]})
    diag = api().day_flags(records, np.array([x, y]), np.array([1, .5, .3, 1]))
    assert diag["multiday"].tolist() == [True, False, True, False]
    assert diag["cross_tile"].tolist() == [True, False, True, False]
    assert diag["same"].tolist() == [True, False, False, True]
    assert diag["better90"].tolist() == [False, False, True, False]
    assert diag["smaller"].tolist() == [False, False, True, False]
    with pytest.raises(ValueError, match="order"):
        api().day_flags(records.assign(day_order=0), np.array([x, y]), np.ones(4))


def test_every_test_row_counts_but_support_must_exclude_the_early_stopping_tile():
    # Two folds: remove the largest training tile, choosing the first tile ID on a tie.
    data = pd.DataFrame({"fold": [0]*4 + [1]*4, "tile_id": list("aabbccdd"),
                         "level2": [2, 2, 2, 3, 2, 2, 2, 2]})
    summary = api().support_counts(data, [2, 3])
    assert list(summary.monitor.unique()) == ["c", "a"]
    assert summary.query("label==2").fit.tolist() == [2, 1]
    assert summary.query("label==2").outer.tolist() == [4, 3]
    assert summary.query("label==3").test.tolist() == [1, 0]
    # A false positive on a reference class outside the evaluation set must not disappear.
    m = api().metrics([2, 2, 3], [2, 2, 2], {"reference": [2]})
    assert m["reference"] == pytest.approx(.8)
    assert m["overall_accuracy"] == pytest.approx(2/3)


def test_joint_effects_subtract_before_resampling_or_averaging():
    left = {"TH": np.array([[.3, .5, .2], [.25, .6, .45]]), "TM": np.full((2, 3), .2)}
    right = {"TH": np.array([[.22, .3, .21], [.32, .55, .27]]), "TM": np.full((2, 3), .1)}
    effect = api().gain_shift(left, right)
    np.testing.assert_allclose(effect, [[-.02, .1, -.11], [-.17, -.05, .08]])
    with pytest.raises(ValueError, match="pair"):
        api().gain_shift(left, {k: v[:1] for k, v in right.items()})


def test_full_panel_does_not_apply_the_old_t3_exemption():
    from score_density_audit import specifications
    jobs = list(specifications(True, complete=True))
    full = {(m, t, p): (seeds, reps) for m, t, p, seeds, reps in jobs}
    assert len(full) == len(jobs)
    for cut in ("annual", "enmap"):
        assert full["Transformer", cut, "T3"] == ((42, 123, 2026), ("T", "TM", "TH"))
        assert full["HGB", cut, "T3f"] == ((20261210,), ("T", "TM", "TH"))


def test_adjacent_changes_telescope_within_draw():
    from score_density_audit import contrasts
    rng = np.random.default_rng(7)
    for names, n, path in [(("T1", "T2", "T3", "T3f", "T4g", "T4d"), 1, ("T3", "T3f", "T4d")),
                           (("T1", "T3", "T4g", "T4d"), 3, ("T1", "T3", "T4d"))]:
        scores = {(p, k): rng.random((n, 20)) for p in names for k in ("T", "TM", "TH")}
        calc = contrasts(scores)
        a, b, c = path
        for measure, single in [("temporal", "T"), ("conditional_change", "conditional")]:
            np.testing.assert_allclose(calc[f"{c}-{b}", measure] + calc[f"{b}-{a}", measure],
                                       calc[c, single] - calc[a, single], atol=1e-14)


def test_sparse_quality_values_remain_bound_to_segment_and_image():
    from audit_scene_coverage import expand
    members = pd.DataFrame({"row": [0, 1, 2], "scene": ["a", "b", "c"]})
    sparse = pd.DataFrame({"member": [1], "row": [1], "scene": ["b"], "C": [.72], "Q": [.9]})
    _, _, v = expand(members, sparse)
    np.testing.assert_allclose(v, [1, .648, 1])
    with pytest.raises(AssertionError):
        expand(members, sparse.assign(scene="a"))


def test_tile_mean_is_a_mean_of_local_scores_not_a_pooled_score():
    from importlib.util import find_spec
    assert find_spec("score_sampling") is not None
    from score_sampling import evaluate_scope

    data = pd.DataFrame({"tile_id": list("aaab"), "level2": [1, 1, 1, 2]})
    for p in ("T4g", "T4d"):
        for rep in ("T", "TH", "TM"):
            data[f"HGB_annual_{p}_{rep}_20261210"] = (
                [1, 1, 1, 2] if (p, rep) == ("T4d", "TH") else [1, 1, 1, 1])
    result = evaluate_scope(data, [1, 2], "HGB", "annual", "equal31", equal=True)
    assert result["estimate"] == pytest.approx(.5)
    assert result["n"] == 4 and result["tiles"] == 2
    assert np.isnan(result["lo"]) and np.isnan(result["hi"])
    direct = evaluate_scope(data, [1, 2], "HGB", "annual", "pooled")
    assert direct["estimate"] == pytest.approx(1-3/7)
    assert direct["temporal"] == 0


def test_extent_subtracts_annual_from_limited_on_identical_draws():
    from importlib.util import find_spec
    assert find_spec("score_sampling") is not None
    from score_sampling import extent
    from agrihsi.density_audit import TileDraws
    scores = pd.DataFrame({"tile_id": list("aabb"), "level2": [1, 1, 2, 2]})
    for cut in ("annual", "enmap"):
        for rep in ("T", "TM", "TH"):
            scores[f"HGB_{cut}_T1_{rep}_20261210"] = (
                [1, 1, 2, 2] if (cut, rep) == ("enmap", "TH") else [2, 2, 1, 1])
    stat = extent(scores, TileDraws(scores.level2, scores.tile_id, [1, 2], n_boot=50), "HGB", "T1")
    assert stat["estimate"] == stat["lo"] == stat["hi"] == 1
