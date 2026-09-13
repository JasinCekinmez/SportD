"""
xG and pass-success models built on StatsBomb 360 freeze-frames, plus the
geometric helpers the Expected-VAEP counterfactual scorer also reuses.

Design-doc mapping:
  * xG               -> the shot term P(goal | shot)           (design doc 2.3 / 2.4)
  * pass-success     -> P_success(i) consumed by EV(pass->i)   (un-xPass surrogate)

Both models are intentionally small/transparent (gradient-boosted trees on a
handful of interpretable geometric features) so the notebook can explain every
input. The freeze-frame geometry (defenders in the lane, congestion at the
destination, pressure on the passer) is exactly the 360 signal the design doc
says un-xPass consumes and that grounds the counterfactual receiver synthesis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from pipeline import sb_to_spadl_xy, GOAL, SP_X, SP_Y


# --------------------------------------------------------------- attack direction

def attacking_goal_x(actions: pd.DataFrame, return_tiers: bool = False):
    """Per-row x-coordinate (0 or 105) of the goal the acting team attacks.

    socceraction's convert_to_actions keeps each team attacking the SAME end
    for the entire match (verified: 0/127 WC-2022 team-games change direction
    between periods), so direction is inferred per TEAM from shots pooled
    across periods 1-4. Penalty shootouts (period 5) are the exception --
    both teams shoot at one goal -- so period 5 is inferred separately.
    Tiers: 1 = own shots, 2 = from opponent (opposite goal; same goal in a
    shootout), 3 = own action progression.
    """
    goal = pd.Series(np.nan, index=actions.index)
    tier = pd.Series(np.nan, index=actions.index)
    teams = list(actions.team_id.unique())
    has_shootout = bool((actions.period_id == 5).any())

    is_shot = actions.type_name.str.startswith("shot")  # incl. penalty/freekick
    reg_dir, reg_tier = {}, {}
    shots = actions[is_shot & (actions.period_id != 5)]
    for team, grp in shots.groupby("team_id"):
        reg_dir[team] = SP_X if grp.end_x.mean() > SP_X / 2 else 0.0
        reg_tier[team] = 1
    for team in teams:
        if team in reg_dir:
            continue
        known = [reg_dir[t] for t in teams if t in reg_dir]
        if known:
            reg_dir[team] = SP_X - known[0]
            reg_tier[team] = 2
        else:
            grp = actions[(actions.team_id == team) & (actions.period_id != 5)]
            reg_dir[team] = SP_X if (grp.end_x - grp.start_x).mean() >= 0 else 0.0
            reg_tier[team] = 3

    so_dir, so_tier = {}, {}
    if has_shootout:
        so_shots = actions[is_shot & (actions.period_id == 5)]
        for team, grp in so_shots.groupby("team_id"):
            so_dir[team] = SP_X if grp.end_x.mean() > SP_X / 2 else 0.0
            so_tier[team] = 1
        for team in teams:
            if team in so_dir:
                continue
            known = [so_dir[t] for t in teams if t in so_dir]
            so_dir[team] = known[0] if known else reg_dir[team]
            so_tier[team] = 2 if known else 3

    for team in teams:
        mask = (actions.team_id == team) & (actions.period_id != 5)
        goal.loc[mask] = reg_dir[team]
        tier.loc[mask] = reg_tier[team]
        if has_shootout:
            mask5 = (actions.team_id == team) & (actions.period_id == 5)
            goal.loc[mask5] = so_dir[team]
            tier.loc[mask5] = so_tier[team]
    if return_tiers:
        return goal, tier.astype("Int64")
    return goal


# ------------------------------------------------------------------ freeze frames

def _mirror_pts(pts):
    pts = np.asarray(pts, float).copy()
    if pts.size:
        pts[..., 0] = SP_X - pts[..., 0]
        pts[..., 1] = SP_Y - pts[..., 1]
    return pts


def parse_freeze(ff, actor_xy=None, goal_x=None) -> dict:
    """Split a 360 freeze-frame into actor / teammates / opponents in SPADL coords.

    The 'teammate' flag is relative to the actor (the player on the ball), so
    teammates are the acting team and opponents are the defenders.

    StatsBomb 360 frames are oriented "acting team attacks right", but SPADL
    actions live in a fixed pitch frame, so roughly half of all frames arrive
    mirrored relative to the action coordinates. actor_xy (the SPADL action
    start) or goal_x is REQUIRED so the frame is reconciled into the action
    frame: keep whichever orientation puts the frame's actor dot on the action
    start; without an actor dot, mirror whenever the attacked goal is the left
    one. Callers that skip reconciliation get mixed-frame geometry (the 2026-07
    mirror bug), so an unoriented call is an error, not a default.
    """
    if actor_xy is None and goal_x is None:
        raise ValueError("parse_freeze requires actor_xy or goal_x to reconcile "
                         "the freeze-frame orientation with the SPADL frame")
    empty = np.empty((0, 2))
    if not isinstance(ff, list) or len(ff) == 0:
        return {"actor": None, "teammates": empty, "opponents": empty,
                "tm_keepers": empty, "op_keepers": empty, "mirrored": False}
    tm, op, tm_keep, op_keep, actor = [], [], [], [], None
    for p in ff:
        x, y = sb_to_spadl_xy(p["location"][0], p["location"][1])
        if p.get("actor"):
            actor = np.array([x, y])
        if p.get("teammate"):
            tm.append([x, y])
            if p.get("keeper"):
                tm_keep.append([x, y])
        else:
            op.append([x, y])
            if p.get("keeper"):
                op_keep.append([x, y])

    mirror = False
    if actor is not None and actor_xy is not None:
        a = np.asarray(actor_xy, float)
        mirror = bool(np.linalg.norm(actor - a) > np.linalg.norm(_mirror_pts(actor) - a))
    elif goal_x is not None:
        mirror = bool(goal_x < SP_X / 2)

    def arr(rows):
        pts = np.array(rows) if rows else empty
        return _mirror_pts(pts) if mirror else pts

    return {"actor": _mirror_pts(actor) if (mirror and actor is not None) else actor,
            "teammates": arr(tm), "opponents": arr(op),
            "tm_keepers": arr(tm_keep), "op_keepers": arr(op_keep),
            "mirrored": mirror}


def _dist_point_segment(pts, a, b):
    """Perpendicular distance from each point in pts (Nx2) to segment a->b."""
    if len(pts) == 0:
        return np.empty(0)
    ab = b - a
    L2 = ab.dot(ab)
    if L2 < 1e-9:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip((pts - a) @ ab / L2, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(pts - proj, axis=1)


def lane_geometry(start, end, opponents, lane_width=3.0):
    """Counts of defenders threatening a pass start->end, plus destination pressure."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    if len(opponents) == 0:
        return dict(opp_in_lane=0, opp_near_dest=0, dist_nearest_opp_dest=40.0,
                    dist_nearest_opp_start=40.0)
    seg = _dist_point_segment(opponents, start, end)
    # only count defenders that lie *between* passer and target along the pass axis
    ab = end - start
    L2 = max(ab.dot(ab), 1e-9)
    t = (opponents - start) @ ab / L2
    in_lane = int(np.sum((seg <= lane_width) & (t > 0.05) & (t < 0.95)))
    d_dest = np.linalg.norm(opponents - end, axis=1)
    d_start = np.linalg.norm(opponents - start, axis=1)
    return dict(
        opp_in_lane=in_lane,
        opp_near_dest=int(np.sum(d_dest <= 5.0)),
        dist_nearest_opp_dest=float(d_dest.min()),
        dist_nearest_opp_start=float(d_start.min()),
    )


# --------------------------------------------------------------------- xG features

def shot_feature_row(action, goal_x):
    sx, sy = action.start_x, action.start_y
    gx, gy = goal_x, SP_Y / 2.0
    dx, dy = gx - sx, gy - sy
    dist = float(np.hypot(dx, dy))
    # shot angle subtended by the goal mouth (7.32 m)
    post = 7.32 / 2.0
    a = np.hypot(dx, abs(dy) - post) if abs(dy) > post else None
    # robust angle: use the standard "visible goal angle" formula
    g0 = np.array([gx, gy - post]); g1 = np.array([gx, gy + post])
    s = np.array([sx, sy])
    v0, v1 = g0 - s, g1 - s
    cosang = np.clip(v0.dot(v1) / (np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-9), -1, 1)
    angle = float(np.arccos(cosang))
    return dict(dist_to_goal=dist, shot_angle=angle,
                is_header=int(action.bodypart_name == "head"),
                x_to_goal=abs(dx), y_off_center=abs(dy))


def build_xg_dataset(actions, goal_x):
    shots = actions[actions.type_name == "shot"].copy()
    if len(shots) == 0:
        return pd.DataFrame(), pd.Series(dtype=int)
    gx = goal_x.loc[shots.index]
    feats = pd.DataFrame([shot_feature_row(r, gx.loc[i]) for i, r in shots.iterrows()],
                         index=shots.index)
    y = (shots.result_name == "success").astype(int)
    return feats, y


XG_FEATURES = ["dist_to_goal", "shot_angle", "is_header", "x_to_goal", "y_off_center"]


def _statsbomb_xg_by_event(events):
    rows = {}
    for _, e in events[events.type_name == "Shot"].iterrows():
        shot = e.extra.get("shot", {}) if isinstance(e.extra, dict) else {}
        if "statsbomb_xg" in shot:
            rows[e.event_id] = float(shot["statsbomb_xg"])
    return pd.Series(rows, dtype=float)


def build_xg_distill_dataset(actions, events, goal_x):
    """Shot geometry with StatsBomb xG as the distillation target."""
    shots = actions[actions.type_name == "shot"].copy()
    if len(shots) == 0:
        return pd.DataFrame(), pd.Series(dtype=float)
    sbxg = _statsbomb_xg_by_event(events)
    y = shots.original_event_id.map(sbxg).dropna()
    shots = shots.loc[y.index]
    if len(shots) == 0:
        return pd.DataFrame(), pd.Series(dtype=float)
    gx = goal_x.loc[shots.index]
    feats = pd.DataFrame([shot_feature_row(r, gx.loc[i]) for i, r in shots.iterrows()],
                         index=shots.index)
    return feats, y.astype(float)


def train_xg(X, y):
    m = XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.08,
                      subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                      reg_lambda=2.0, min_child_weight=5, random_state=7,
                      n_jobs=1)
    m.fit(X[XG_FEATURES], y)
    return m


class XGDistillModel:
    """Tree distillation with an empirical exponential far tail.

    Boosted trees cannot extrapolate beyond the training support (few shots
    beyond ~30m), so raw tree predictions flatline HIGH at long range, which
    inflates EV(shoot) exactly where misses are also cheapest. Beyond
    blend_lo we fade the tree into a log-linear decay fitted to
    statsbomb_xg on far shots: full tree <= blend_lo, full tail >= blend_hi.
    """

    def __init__(self, tree, tail_a, tail_b, blend_lo=20.0, blend_hi=30.0):
        self.tree = tree
        self.tail_a = float(tail_a)
        self.tail_b = float(tail_b)
        self.blend_lo = float(blend_lo)
        self.blend_hi = float(blend_hi)

    def predict(self, X):
        tree_pred = np.asarray(self.tree.predict(X[XG_FEATURES]), dtype=float)
        d = np.asarray(X["dist_to_goal"], dtype=float)
        tail = np.exp(self.tail_a + self.tail_b * d)
        w = np.clip((self.blend_hi - d) / (self.blend_hi - self.blend_lo), 0.0, 1.0)
        return w * tree_pred + (1.0 - w) * tail


def fit_xg_tail(X, y_sbxg, min_dist=20.0):
    """Log-linear decay log(xg) = a + b*dist fitted to far shots."""
    d = np.asarray(X["dist_to_goal"], dtype=float)
    m = d >= min_dist
    b, a = np.polyfit(d[m], np.log(np.clip(np.asarray(y_sbxg, float)[m], 1e-4, 1.0)), 1)
    return float(a), float(b)


def train_xg_distill(X, y_sbxg, **overrides):
    params = dict(n_estimators=180, max_depth=2, learning_rate=0.03,
                  subsample=0.9, colsample_bytree=0.9, objective="reg:squarederror",
                  eval_metric="rmse", reg_lambda=2.0, min_child_weight=5,
                  random_state=7, n_jobs=1,
                  monotone_constraints=(-1, 1, 0, -1, -1))
    params.update(overrides)
    m = XGBRegressor(**params)
    m.fit(X[XG_FEATURES], y_sbxg)
    return m


def predict_xg(model, X):
    Xf = X[XG_FEATURES]
    if hasattr(model, "predict_proba"):
        pred = model.predict_proba(Xf)[:, 1]
    else:
        pred = model.predict(Xf)
    return np.clip(np.asarray(pred, dtype=float), 0.001, 0.99)


# ------------------------------------------------------------- pass-success features

def impute_failed_pass_end(action, ff_parsed, min_actor_sep=0.5):
    """Use the nearest visible teammate as the intended target for failed passes."""
    observed = np.array([action.end_x, action.end_y], dtype=float)
    if getattr(action, "result_name", None) != "fail":
        return observed
    teammates = np.asarray(ff_parsed["teammates"], dtype=float).reshape((-1, 2))
    actor = ff_parsed.get("actor")
    if len(teammates) == 0:
        return observed
    if actor is not None:
        teammates = teammates[np.linalg.norm(teammates - np.asarray(actor, float), axis=1) > min_actor_sep]
    if len(teammates) == 0:
        return observed
    return teammates[np.argmin(np.linalg.norm(teammates - observed, axis=1))]

def pass_feature_row(action, ff_parsed, goal_x):
    start = np.array([action.start_x, action.start_y])
    end = np.array([action.end_x, action.end_y])
    gx, gy = goal_x, SP_Y / 2.0
    length = float(np.linalg.norm(end - start))
    geo = lane_geometry(start, end, ff_parsed["opponents"])
    end_dist_goal = float(np.hypot(gx - end[0], gy - end[1]))
    start_dist_goal = float(np.hypot(gx - start[0], gy - start[1]))
    # forwardness toward the attacked goal
    toward = (1 if gx > SP_X / 2 else -1)
    progression = float(toward * (end[0] - start[0]))
    n_def_between = 0
    if len(ff_parsed["opponents"]):
        # defenders goalside of the destination (between target and goal)
        opp = ff_parsed["opponents"]
        n_def_between = int(np.sum(toward * (opp[:, 0] - end[0]) > 0))
    return dict(
        length=length,
        progression=progression,
        end_dist_goal=end_dist_goal,
        start_dist_goal=start_dist_goal,
        opp_in_lane=geo["opp_in_lane"],
        opp_near_dest=geo["opp_near_dest"],
        dist_nearest_opp_dest=geo["dist_nearest_opp_dest"],
        dist_nearest_opp_start=geo["dist_nearest_opp_start"],
        n_def_goalside_dest=n_def_between,
    )


PASS_FEATURES = ["length", "progression", "end_dist_goal", "start_dist_goal",
                 "opp_in_lane", "opp_near_dest", "dist_nearest_opp_dest",
                 "dist_nearest_opp_start", "n_def_goalside_dest"]


def build_pass_dataset(actions_with_ff, goal_x):
    """actions_with_ff: SPADL actions merged with a 'freeze_frame_360' column."""
    passes = actions_with_ff[
        (actions_with_ff.type_name == "pass") & actions_with_ff.freeze_frame_360.notna()
    ].copy()
    rows, idx = [], []
    for i, r in passes.iterrows():
        gx = goal_x.loc[i]
        ff = parse_freeze(r.freeze_frame_360, actor_xy=(r.start_x, r.start_y), goal_x=gx)
        rr = r.copy()
        end = impute_failed_pass_end(rr, ff)
        rr["end_x"], rr["end_y"] = float(end[0]), float(end[1])
        rows.append(pass_feature_row(rr, ff, gx))
        idx.append(i)
    X = pd.DataFrame(rows, index=idx)
    y = (passes.result_name == "success").astype(int)
    return X, y


def train_pass(X, y):
    m = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.06,
                      subsample=0.9, colsample_bytree=0.9, eval_metric="logloss",
                      reg_lambda=2.0, min_child_weight=10, random_state=7,
                      n_jobs=1)
    m.fit(X[PASS_FEATURES], y)
    return m


# --------------------------------------------------------------- turnover values

def build_vfail_tables(actions_by_game, labels_by_game):
    """Empirical continuation value of FAILED actions, from their own VAEP labels.

    Each failed open-play pass row's VAEP labels (scores/concedes over the next
    k actions, acting-team perspective) sample E[P_score - P_concede | pass
    failed ending at x] directly -- the exact quantity EV(pass->i) needs for its
    failure branch, in the same currency and horizon as v_succ. Binned by the
    observed end location in the acting team's attack-right frame (the intended
    target used at lookup time is almost always in the same 15 m bin). Failed
    shots are binned by shot distance: what follows a miss differs sharply with
    range (near misses yield corners and rebounds, long misses yield goal
    kicks), and collapsing that to one scalar re-inflates long shots.
    """
    edges = np.arange(0.0, SP_X + 0.1, 15.0)
    sums = np.zeros(len(edges) - 1, dtype=float)
    counts = np.zeros(len(edges) - 1, dtype=int)
    shot_edges = np.array([0.0, 10.0, 20.0, 30.0, 200.0])
    shot_sums = np.zeros(len(shot_edges) - 1, dtype=float)
    shot_counts = np.zeros(len(shot_edges) - 1, dtype=int)
    for gid, actions in actions_by_game.items():
        labels = labels_by_game[gid]
        value = labels["scores"].astype(float) - labels["concedes"].astype(float)
        fp = actions[(actions.type_name == "pass") & (actions.result_name == "fail")]
        if len(fp):
            xn = np.where(fp.goal_x.astype(float).values == SP_X,
                          fp.end_x.astype(float).values,
                          SP_X - fp.end_x.astype(float).values)
            bins = np.searchsorted(edges, np.clip(xn, 0.0, SP_X), side="right") - 1
            bins = np.clip(bins, 0, len(counts) - 1)
            for b, v in zip(bins, value.loc[fp.index]):
                sums[b] += float(v)
                counts[b] += 1
        fs = actions[(actions.type_name == "shot") & (actions.result_name == "fail")]
        if len(fs):
            dist = np.hypot(fs.goal_x.astype(float).values - fs.start_x.astype(float).values,
                            SP_Y / 2.0 - fs.start_y.astype(float).values)
            sbins = np.clip(np.searchsorted(shot_edges, dist, side="right") - 1,
                            0, len(shot_counts) - 1)
            for b, v in zip(sbins, value.loc[fs.index]):
                shot_sums[b] += float(v)
                shot_counts[b] += 1
    values = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    if np.any(counts == 0) and np.any(counts > 0):
        values[counts == 0] = float(values[counts > 0].mean())
    shot_values = np.divide(shot_sums, shot_counts, out=np.zeros_like(shot_sums),
                            where=shot_counts > 0)
    if np.any(shot_counts == 0) and np.any(shot_counts > 0):
        shot_values[shot_counts == 0] = float(shot_values[shot_counts > 0].mean())
    shot_n = int(shot_counts.sum())
    return {
        "edges": edges.tolist(),
        "values": values.tolist(),
        "counts": counts.tolist(),
        "shot_edges": shot_edges.tolist(),
        "shot_values": shot_values.tolist(),
        "shot_counts": shot_counts.tolist(),
        "shot_reset": float(shot_sums.sum() / shot_n) if shot_n else 0.0,
        "shot_n": shot_n,
    }


def lookup_shot_reset(vfail, dist_to_goal):
    """Continuation value after a missed shot from this distance."""
    if vfail is None:
        raise ValueError("lookup_shot_reset requires a vfail table")
    edges = np.asarray(vfail["shot_edges"], dtype=float)
    values = np.asarray(vfail["shot_values"], dtype=float)
    b = np.searchsorted(edges, float(np.clip(dist_to_goal, edges[0], edges[-1])),
                        side="right") - 1
    return float(values[int(np.clip(b, 0, len(values) - 1))])


def lookup_vfail(vfail, x):
    """v_fail at acting-frame x (attack-right). Returns the value itself, no sign flip."""
    if vfail is None:
        raise ValueError("lookup_vfail requires a vfail table")
    edges = np.asarray(vfail["edges"], dtype=float)
    values = np.asarray(vfail["values"], dtype=float)
    b = np.searchsorted(edges, float(np.clip(x, edges[0], edges[-1])), side="right") - 1
    b = int(np.clip(b, 0, len(values) - 1))
    return float(values[b])
