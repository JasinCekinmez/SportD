import numpy as np
import pandas as pd
import pytest

import models as M
from pipeline import SP_X, SP_Y


def _sb_loc(x, y):
    return [float(x) / SP_X * 120.0, 80.0 - float(y) / SP_Y * 80.0]


def _frame(points):
    rows = []
    for role, x, y in points:
        rows.append({
            "location": _sb_loc(x, y),
            "actor": role == "actor",
            "teammate": role in {"actor", "tm"},
            "keeper": role == "keeper",
        })
    return rows


def test_pass_feature_row_matches_after_orientation_reconcile():
    points = [
        ("actor", 20.0, 30.0),
        ("tm", 40.0, 34.0),
        ("tm", 28.0, 48.0),
        ("op", 31.0, 33.0),
        ("op", 45.0, 36.0),
        ("keeper", 7.0, 34.0),
    ]
    raw = _frame(points)
    right = pd.Series(dict(start_x=20.0, start_y=30.0, end_x=40.0, end_y=34.0,
                           result_name="success", bodypart_name="foot"))
    left = pd.Series(dict(start_x=SP_X - 20.0, start_y=SP_Y - 30.0,
                          end_x=SP_X - 40.0, end_y=SP_Y - 34.0,
                          result_name="success", bodypart_name="foot"))

    ff_right = M.parse_freeze(raw, actor_xy=(right.start_x, right.start_y), goal_x=SP_X)
    ff_left = M.parse_freeze(raw, actor_xy=(left.start_x, left.start_y), goal_x=0.0)
    row_right = M.pass_feature_row(right, ff_right, SP_X)
    row_left = M.pass_feature_row(left, ff_left, 0.0)

    assert ff_right["mirrored"] is False
    assert ff_left["mirrored"] is True
    for key in M.PASS_FEATURES:
        assert row_left[key] == pytest.approx(row_right[key])


def test_parse_freeze_requires_orientation_context():
    with pytest.raises(ValueError):
        M.parse_freeze([])
