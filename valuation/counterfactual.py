"""
Expected-VAEP counterfactual scorer (design doc sections 2.3-2.5).

For a decision point (a pass or shot), we enumerate the candidate receivers from
the StatsBomb 360 freeze-frame, synthesize the SPADL action that *would* have
happened for each option, score the resulting state with VAEP's raw
P_score / P_concede models, and combine with P_success (pass model) or xG (shot
model) using the EV formulas:

    EV(pass->i) = P_succ(i)*V(state|i receives) + (1-P_succ(i))*V(state|intercept)
    EV(shoot)   = xG*V(goal) + (1-xG)*V(reset)

    a*       = argmax over { EV(pass->i) for all i , EV(shoot) }
    V_human  = EV(action the human actually took)
    Delta    = V_optimal - V_human                            (>= 0 by construction)

All V(.) are in the acting team's P_score - P_concede currency. The turnover
branch can either use the legacy synthesized failed SPADL action or (default in
the pipeline) the empirical VAEP continuation value of real failed passes/shots
from the training games (models.build_vfail_tables). The synthesized state's
quality (real
receiver location from the 360 frame, real preceding actions as context) is what
makes the counterfactual value trustworthy (2.5).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import socceraction.spadl as spadl
from pipeline import spadl_only, SP_X, SP_Y
import models as M

V_GOAL = 1.0          # scoring is worth +1 in the P_score currency


def describe_target(actor_xy, end_xy, goal_x):
    """Human-readable direction/distance/zone for a pass target.

    Used to describe the value-optimal pass a*, whose receiver is a 360
    freeze-frame position and therefore *anonymous* (StatsBomb 360 frames carry
    locations + teammate/opponent flags, not player identities).
    """
    ax, ay = actor_xy
    ex, ey = float(end_xy[0]), float(end_xy[1])
    toward = 1 if goal_x > SP_X / 2 else -1
    fwd = toward * (ex - ax)
    direction = "forward" if fwd > 4 else ("back" if fwd < -4 else "square")
    dist = float(np.hypot(ex - ax, ey - ay))
    return f"{direction} {dist:.0f}m → ({ex:.0f},{ey:.0f})"


def recipient_map(events, short_name):
    """event_id -> short recipient name for completed passes (from extra.pass.recipient)."""
    out = {}
    for _, e in events.iterrows():
        if e.type_name == "Pass" and isinstance(e.extra, dict):
            r = e.extra.get("pass", {}).get("recipient")
            if r and r.get("name"):
                out[e.event_id] = short_name(r["name"])
    return out
PASS_TYPE_ID = spadl.config.actiontypes.index("pass")
SHOT_TYPE_ID = spadl.config.actiontypes.index("shot")
FOOT_ID = spadl.config.bodyparts.index("foot")
SUCCESS_ID = spadl.config.results.index("success")
FAIL_ID = spadl.config.results.index("fail")


# ----------------------------------------------------------- candidate receivers

def candidate_receivers(ff_parsed, action_row, min_sep=2.0, exclude_keeper=True):
    """Teammate positions (SPADL coords) that are plausible pass targets.

    Excludes the actor (the player on the ball) and, by default, the goalkeeper.
    """
    actor = ff_parsed["actor"]
    tms = ff_parsed["teammates"]
    out = []
    keeper_xy = ff_parsed.get("tm_keepers", np.empty((0, 2))) if exclude_keeper else np.empty((0, 2))
    for xy in tms:
        if actor is not None and np.linalg.norm(xy - actor) < min_sep:
            continue  # this is (essentially) the actor
        if len(keeper_xy) and np.any(np.linalg.norm(keeper_xy - xy, axis=1) < 0.5):
            continue
        out.append(xy)
    return out


# --------------------------------------------------------- synthesized state value

def _synth_action(full_actions, k, end_xy, result_id, type_id=PASS_TYPE_ID):
    """Return a copy of full_actions with row k replaced by a synthetic action
    from the actor's current location to end_xy with the given result."""
    mod = full_actions.copy()
    pos = mod.index[k]
    mod.loc[pos, "end_x"] = float(end_xy[0])
    mod.loc[pos, "end_y"] = float(end_xy[1])
    mod.loc[pos, "type_id"] = type_id
    mod.loc[pos, "type_name"] = spadl.config.actiontypes[type_id]
    mod.loc[pos, "result_id"] = result_id
    mod.loc[pos, "result_name"] = spadl.config.results[result_id]
    mod.loc[pos, "bodypart_id"] = FOOT_ID
    mod.loc[pos, "bodypart_name"] = "foot"
    return mod


def state_value(vaep, game_stub, full_actions, k, end_xy, result_id, type_id=PASS_TYPE_ID,
                _feat_cache=None):
    """V(state) = P_score - P_concede for the state ending in the synthesized action k.

    Features at row k depend only on rows <= k (gamestates look backward, goalscore
    and time are cumulative-to-k), so we truncate to the head [0..k] before computing
    features -- identical result, much cheaper than re-featurising the whole game.
    """
    head = full_actions.iloc[: k + 1]
    mod = _synth_action(head, len(head) - 1, end_xy, result_id, type_id)
    feats = vaep.compute_features(game_stub, spadl_only(mod))
    row = feats.iloc[[-1]]
    yhat = vaep._estimate_probabilities(row)
    return float(yhat["scores"].iloc[0] - yhat["concedes"].iloc[0])


# --------------------------------------------------------------- EV per option

def _x_norm_attack_right(x, goal_x):
    return float(x if goal_x > SP_X / 2 else SP_X - x)


def ev_pass(vaep, pass_model, game_stub, full_actions, k, receiver_xy, goal_x,
            ff_parsed, vfail=None):
    """EV(pass->receiver) and its components."""
    actor_row = full_actions.iloc[k]
    # P_success from the pass model on a synthesized successful pass to receiver
    synth = actor_row.copy()
    synth["end_x"], synth["end_y"] = float(receiver_xy[0]), float(receiver_xy[1])
    feat = M.pass_feature_row(synth, ff_parsed, goal_x)
    p_succ = float(pass_model.predict_proba(pd.DataFrame([feat])[M.PASS_FEATURES])[:, 1][0])
    v_succ = state_value(vaep, game_stub, full_actions, k, receiver_xy, SUCCESS_ID)
    if vfail is None:
        v_fail_raw = state_value(vaep, game_stub, full_actions, k, receiver_xy, FAIL_ID)
    else:
        xn = _x_norm_attack_right(float(receiver_xy[0]), goal_x)
        v_fail_raw = M.lookup_vfail(vfail, xn)
    # failing a pass can never be worth more than completing that same pass
    v_fail = min(v_fail_raw, v_succ)
    ev = p_succ * v_succ + (1.0 - p_succ) * v_fail
    return dict(ev=ev, p_succ=p_succ, v_succ=v_succ, v_fail=v_fail,
                v_fail_raw=v_fail_raw,
                end_x=float(receiver_xy[0]), end_y=float(receiver_xy[1]))


def ev_shot(vaep, xg_model, game_stub, full_actions, k, goal_x, vfail=None):
    """EV(shoot) and its components, shooting from the actor's current location."""
    actor_row = full_actions.iloc[k]
    feat = M.shot_feature_row(actor_row, goal_x)
    xg = float(M.predict_xg(xg_model, pd.DataFrame([feat]))[0])
    # reset state = whatever actually follows a failed shot (empirical when vfail given)
    if vfail is None:
        reset_xy = np.array([goal_x, SP_Y / 2.0])
        v_reset = state_value(vaep, game_stub, full_actions, k, reset_xy, FAIL_ID,
                              type_id=SHOT_TYPE_ID)
    else:
        v_reset = M.lookup_shot_reset(vfail, feat["dist_to_goal"])
    ev = xg * V_GOAL + (1.0 - xg) * v_reset
    return dict(ev=ev, xg=xg, v_goal=V_GOAL, v_reset=v_reset)


# ------------------------------------------------------------- full decision

def evaluate_decision(vaep, pass_model, xg_model, game_stub, full_actions, k, goal_x,
                      vfail=None):
    """Return the full Expected-VAEP decision analysis for action index k."""
    actor_row = full_actions.iloc[k]
    ff = M.parse_freeze(actor_row.get("freeze_frame_360"),
                        actor_xy=(actor_row.start_x, actor_row.start_y),
                        goal_x=goal_x)
    receivers = candidate_receivers(ff, actor_row)

    options = []
    for xy in receivers:
        opt = ev_pass(vaep, pass_model, game_stub, full_actions, k, xy, goal_x, ff, vfail)
        opt["type"] = "pass"
        opt["is_human"] = False
        options.append(opt)
    shot = ev_shot(vaep, xg_model, game_stub, full_actions, k, goal_x, vfail)
    shot["type"] = "shot"
    shot["is_human"] = False
    options.append(shot)

    # the human's actual action
    if actor_row.type_name == "shot":
        human = ev_shot(vaep, xg_model, game_stub, full_actions, k, goal_x, vfail)
        human["type"] = "shot"
    else:
        end_xy = M.impute_failed_pass_end(actor_row, ff)
        human = ev_pass(vaep, pass_model, game_stub, full_actions, k,
                        end_xy, goal_x, ff, vfail)
        human["type"] = "pass"
    human["is_human"] = True

    # The argmax must range over the *full* choice set, including the action the
    # human actually took, so that V_optimal >= V_human and Delta >= 0 by
    # construction (design doc 2.3). When the human's action wins, Delta = 0 --
    # a genuine "human played optimally" control case.
    pool = options + [human]
    a_star = max(pool, key=lambda o: o["ev"])
    v_optimal = a_star["ev"]
    v_human = human["ev"]
    delta = max(0.0, v_optimal - v_human)
    return dict(options=options, a_star=a_star, human=human,
                v_optimal=v_optimal, v_human=v_human, delta=delta,
                actor_xy=(float(actor_row.start_x), float(actor_row.start_y)),
                receivers=receivers, ff=ff, goal_x=goal_x)
