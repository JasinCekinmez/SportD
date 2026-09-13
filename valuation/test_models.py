import numpy as np
import pandas as pd
import pytest

import models as M
import counterfactual as CF
from pipeline import SP_X


def _ff(actor, teammates, keepers=()):
    tm = np.asarray(teammates, float).reshape((-1, 2))
    return {"actor": np.asarray(actor, float), "teammates": tm,
            "opponents": np.empty((0, 2)),
            "tm_keepers": np.asarray(keepers, float).reshape((-1, 2)),
            "op_keepers": np.empty((0, 2)), "mirrored": False}


def test_impute_failed_pass_end_picks_nearest_teammate():
    ff = _ff([50.0, 34.0], [[50.0, 34.0], [70.0, 30.0], [20.0, 34.0]])
    action = pd.Series(dict(end_x=72.0, end_y=31.0, result_name="fail"))
    end = M.impute_failed_pass_end(action, ff)
    assert end == pytest.approx([70.0, 30.0])


def test_impute_failed_pass_end_keeps_success_and_excludes_actor():
    ff = _ff([50.0, 34.0], [[50.0, 34.0], [70.0, 30.0]])
    ok = pd.Series(dict(end_x=72.0, end_y=31.0, result_name="success"))
    assert M.impute_failed_pass_end(ok, ff) == pytest.approx([72.0, 31.0])
    # nearest dot to the observed end is the actor itself -> must be skipped
    near_actor = pd.Series(dict(end_x=50.5, end_y=34.0, result_name="fail"))
    assert M.impute_failed_pass_end(near_actor, ff) == pytest.approx([70.0, 30.0])


def test_candidate_receivers_excludes_actor_and_keeper():
    ff = _ff([50.0, 34.0], [[50.0, 34.0], [60.0, 30.0], [20.0, 34.0]],
             keepers=[[20.0, 34.0]])
    out = CF.candidate_receivers(ff, None)
    assert len(out) == 1
    assert out[0] == pytest.approx([60.0, 30.0])


def test_build_vfail_tables_bins_in_acting_frame():
    actions = pd.DataFrame(dict(
        type_name=["pass", "pass", "pass", "shot", "shot"],
        result_name=["fail", "fail", "success", "fail", "success"],
        start_x=[5.0, 100.0, 40.0, 100.0, 70.0],
        start_y=[34.0, 34.0, 34.0, 34.0, 34.0],
        end_x=[10.0, 100.0, 50.0, 105.0, 105.0],
        goal_x=[105.0, 0.0, 105.0, 105.0, 105.0],
    ))
    labels = pd.DataFrame(dict(scores=[0.0, 1.0, 1.0, 1.0, 1.0],
                               concedes=[1.0, 0.0, 0.0, 0.0, 0.0]),
                          index=actions.index)
    t = M.build_vfail_tables({1: actions}, {1: labels})
    # row0: attack-right, ends at own 10m -> bin 0, value -1
    # row1: attack-left, ends at x=100 -> acting frame 5m -> also bin 0, value +1
    assert t["counts"][0] == 2
    assert t["values"][0] == pytest.approx(0.0)
    # failed shot from 5m out -> first shot-distance bin, value +1
    assert t["shot_n"] == 1
    assert t["shot_counts"][0] == 1
    assert M.lookup_shot_reset(t, 3.0) == pytest.approx(1.0)


def test_lookup_vfail_bin_selection():
    t = {"edges": [0.0, 15.0, 30.0], "values": [-0.5, -0.1]}
    assert M.lookup_vfail(t, 3.0) == pytest.approx(-0.5)
    assert M.lookup_vfail(t, 15.0) == pytest.approx(-0.1)
    assert M.lookup_vfail(t, 999.0) == pytest.approx(-0.1)
    assert M.lookup_vfail(t, -5.0) == pytest.approx(-0.5)
    with pytest.raises(ValueError):
        M.lookup_vfail(None, 10.0)
