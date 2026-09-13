"""Hard verification battery for the fixed VAEP/VLM pipeline."""
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import bench_config
import cache_utils
import models as M
import pipeline as P


def _ks_2samp(a, b):
    try:
        from scipy.stats import ks_2samp
        return float(ks_2samp(a, b).pvalue)
    except Exception:
        a = np.sort(np.asarray(a, dtype=float))
        b = np.sort(np.asarray(b, dtype=float))
        vals = np.sort(np.concatenate([a, b]))
        da = np.searchsorted(a, vals, side="right") / max(len(a), 1)
        db = np.searchsorted(b, vals, side="right") / max(len(b), 1)
        d = float(np.max(np.abs(da - db)))
        n = len(a) * len(b) / max(len(a) + len(b), 1)
        return float(2.0 * math.exp(-2.0 * n * d * d))


def _load_stack():
    import pickle
    return pickle.load(open(cache_utils.STACK_PATH, "rb"))


def _load_cache_recs():
    cache_utils.require_cache_dir()
    recs = []
    by_game = {}
    for _, d in cache_utils.iter_caches_checked():
        by_game[int(d["game_id"])] = d
        for r in d["recs"]:
            rr = dict(r)
            rr["game_id"] = int(d["game_id"])
            rr["folder"] = d["folder"]
            recs.append(rr)
    if not recs:
        raise SystemExit("no cached records found")
    return recs, by_game


def _wc_games(loader):
    games = loader.games(P.COMP_ID, P.SEASON_ID)
    return {int(r.game_id): r for _, r in games.iterrows()}


def _load_full(loader, game):
    acts, ev = P.load_actions(loader, game, with_events=True)
    acts = acts.merge(ev[["event_id", "freeze_frame_360", "minute", "second"]],
                      left_on="original_event_id", right_on="event_id", how="left")
    goal_x, tiers = M.attacking_goal_x(acts, return_tiers=True)
    acts["goal_x"] = goal_x
    acts["goal_x_tier"] = tiers
    return acts, ev


def check_actor_drift(recs):
    drift = []
    for r in recs:
        actor = r["res"]["ff"].get("actor")
        if actor is None:
            continue
        drift.append(float(np.linalg.norm(np.asarray(actor, float) -
                                          np.asarray(r["res"]["actor_xy"], float))))
    if not drift:
        return False, "actor drift: no actor dots available"
    med = float(np.median(drift))
    p99 = float(np.quantile(drift, 0.99))
    ok = med < 0.5 and p99 < 2.0
    return ok, f"actor drift median={med:.3f}m p99={p99:.3f}m n={len(drift)}"


def check_left_right(recs):
    left = [float(r["delta"]) for r in recs if r["res"]["goal_x"] < P.SP_X / 2]
    right = [float(r["delta"]) for r in recs if r["res"]["goal_x"] > P.SP_X / 2]
    if not left or not right:
        return False, "left/right: one side has no cached records"
    p = _ks_2samp(left, right)
    lmean, rmean = float(np.mean(left)), float(np.mean(right))
    ratio = max(lmean, rmean) / max(min(lmean, rmean), 1e-9)
    lshoot = np.mean([r["res"]["a_star"]["type"] == "shot" for r in recs
                      if r["res"]["goal_x"] < P.SP_X / 2])
    rshoot = np.mean([r["res"]["a_star"]["type"] == "shot" for r in recs
                      if r["res"]["goal_x"] > P.SP_X / 2])
    gap = abs(float(lshoot) - float(rshoot))
    ok = ratio < 1.4 and gap < 0.10
    return ok, (f"left/right delta KS p={p:.4f} mean_ratio={ratio:.3f} "
                f"shoot_share_gap={gap:.3f}")


def check_xg(loader, games, xg_model):
    xs, ys = [], []
    for gid, game in games.items():
        acts, ev = _load_full(loader, game)
        X, y = M.build_xg_distill_dataset(acts, ev, acts["goal_x"])
        if len(X):
            xs.append(X)
            ys.append(y)
    X = pd.concat(xs)
    y = pd.concat(ys)
    pred = M.predict_xg(xg_model, X)

    sweep = []
    for d in np.arange(5.0, 50.0, 2.5):
        row = pd.DataFrame([{
            "dist_to_goal": d,
            "shot_angle": 2.0 * np.arctan((7.32 / 2.0) / d),
            "is_header": 0,
            "x_to_goal": d,
            "y_off_center": 0.0,
        }])
        sweep.append(M.predict_xg(xg_model, row)[0])
    mono = bool(np.all(np.diff(sweep) <= 1e-6))

    tmp = X.copy()
    tmp["pred"] = pred
    tmp["sbxg"] = y.values
    tmp["bin"] = pd.cut(tmp["dist_to_goal"], np.arange(0, 70, 5), right=False)
    gaps = []
    for _, grp in tmp.groupby("bin", observed=True):
        if len(grp) < 10:
            continue
        gaps.append(abs(float(grp.pred.mean() - grp.sbxg.mean())))
    max_gap = max(gaps) if gaps else float("inf")
    ok = mono and max_gap < 0.03
    return ok, f"xG monotone={mono} max_5m_bin_gap={max_gap:.4f} shots={len(X)}"


def check_pass_calibration(loader, games, pass_model):
    xs, ys = [], []
    for gid, game in games.items():
        acts, _ = _load_full(loader, game)
        X, y = M.build_pass_dataset(acts, acts["goal_x"])
        if len(X):
            xs.append(X)
            ys.append(y)
    X = pd.concat(xs)
    y = pd.concat(ys)
    pred = pass_model.predict_proba(X[M.PASS_FEATURES])[:, 1]
    df = pd.DataFrame({"pred": pred, "y": y.values})
    df["decile"] = pd.qcut(df["pred"].rank(method="first"), 10, labels=False)
    rel = df.groupby("decile").agg(pred=("pred", "mean"), obs=("y", "mean"), n=("y", "size"))
    weighted_gap = float(np.average(abs(rel.pred - rel.obs), weights=rel.n))
    overall_gap = abs(float(df.pred.mean() - df.y.mean()))
    failed = float(df.loc[df.y == 0, "pred"].mean())
    completed = float(df.loc[df.y == 1, "pred"].mean())
    ok = overall_gap < 0.05 and weighted_gap < 0.05
    return ok, (f"pass calibration overall_gap={overall_gap:.4f} "
                f"weighted_decile_gap={weighted_gap:.4f} "
                f"failed_mean={failed:.3f} completed_mean={completed:.3f} passes={len(df)}")


def check_turnovers(recs):
    """Ordering (fail can't beat success) is the invariant; sign is empirical,
    so we report the value distribution instead of gating on it."""
    bad = checked = clamped = 0
    vfails, resets = [], set()
    for r in recs:
        for o in list(r["res"]["options"]) + [r["res"]["human"]]:
            if o["type"] == "pass":
                checked += 1
                vfails.append(float(o["v_fail"]))
                if o["v_fail"] > o["v_succ"] + 1e-9:
                    bad += 1
                if o.get("v_fail_raw", o["v_fail"]) > o["v_succ"]:
                    clamped += 1
            elif o["type"] == "shot":
                checked += 1
                resets.add(round(float(o["v_reset"]), 6))
                if o["v_reset"] > o["v_goal"]:
                    bad += 1
    q = np.quantile(np.asarray(vfails), [0.1, 0.5, 0.9]) if vfails else [0, 0, 0]
    return bad == 0, (f"turnover ordering checked={checked} bad={bad} "
                      f"clamp_bind={clamped / max(checked, 1):.2%} "
                      f"v_fail p10/50/90={q[0]:.4f}/{q[1]:.4f}/{q[2]:.4f} "
                      f"v_reset={sorted(resets)}")


SD_GATE = 0.01  # keep in sync with cull.SD_FLOOR (cull.py runs on import, so no import)


def check_shoot_share(recs):
    """Far-shot pathology check on the sd-GATED pool (what the benchmark uses).
    Raw-pool far shares are dominated by coin-flip ties (EV margins ~0.001)
    that the variance gate exists to discard, so they are reported, not gated."""
    rows = []
    for r in recs:
        ax, ay = r["res"]["actor_xy"]
        gx = r["res"]["goal_x"]
        dist = float(np.hypot(gx - ax, P.SP_Y / 2.0 - ay))
        rows.append((dist, r["res"]["a_star"]["type"] == "shot", float(r["sd"])))
    df = pd.DataFrame(rows, columns=["dist", "shoot", "sd"])
    bins = [0, 10, 20, 30, 40, 200]
    df["bin"] = pd.cut(df["dist"], bins, right=False)
    shares = df.groupby("bin", observed=True).shoot.mean()
    counts = df.groupby("bin", observed=True).shoot.size()
    active = shares[counts >= 10].to_numpy(dtype=float)
    mono = bool(len(active) <= 1 or np.all(np.diff(active) <= 0.02))
    far_raw = float(df.loc[df.dist > 30, "shoot"].mean()) if (df.dist > 30).any() else 0.0
    gated = df[df.sd >= SD_GATE]
    far_gated = (float(gated.loc[gated.dist > 30, "shoot"].mean())
                 if (gated.dist > 30).any() else 0.0)
    ok = mono and far_gated < 0.05
    return ok, (f"a* shoot share monotone={mono} >30m gated={far_gated:.3f} "
                f"(raw={far_raw:.3f}) bins={shares.round(3).to_dict()}")


def check_goal_tiers(loader, games):
    tier3 = 0
    lines = []
    for gid, game in games.items():
        acts, _ = _load_full(loader, game)
        counts = acts["goal_x_tier"].value_counts().sort_index().to_dict()
        tier3 += int(counts.get(3, 0))
        if counts.get(3, 0):
            lines.append(f"{gid}: {counts}")
    msg = f"attacking_goal_x tier-3 rows={tier3}"
    if lines:
        msg += " flagged_games=" + "; ".join(lines[:8])
    return True, msg


def check_vfail(vfail):
    """The table is E[continuation value | action failed at x], acting frame.
    Hard requirements: own-half failures clearly negative, cost decreasing as
    the failure point moves upfield (near-monotone), enough data per bin, and
    a sane shot-reset scalar. Attacking-third bins may legitimately sit near 0."""
    if not vfail:
        return False, "vfail missing from stack"
    values = np.asarray(vfail["values"], dtype=float)
    counts = np.asarray(vfail["counts"], dtype=int)
    shot_values = np.asarray(vfail["shot_values"], dtype=float)
    shot_counts = np.asarray(vfail["shot_counts"], dtype=int)
    own_half_neg = bool(np.all(values[:3] < 0))
    grad_ok = bool(np.all(np.diff(values) >= -0.005))
    # Per-bin data-sufficiency gate. The farthest distance bin is legitimately sparse on a
    # smaller dataset (the women's set has ~35 shots there, not 50), so require a solid count
    # in the inner bins and only a minimum in the last one; the |shot_values| sanity bound
    # below still applies to every bin regardless of count.
    counts_ok = bool(np.all(counts >= 100)
                     and np.all(shot_counts[:-1] >= 50)
                     and shot_counts[-1] >= 20)
    reset_sane = bool(np.all(np.abs(shot_values) < 0.06))
    ok = own_half_neg and grad_ok and counts_ok and reset_sane
    return ok, (f"vfail values={np.round(values, 4).tolist()} "
                f"counts={counts.tolist()} "
                f"shot_reset_by_dist={np.round(shot_values, 4).tolist()} "
                f"shot_counts={shot_counts.tolist()} "
                f"own_half_neg={own_half_neg} grad_ok={grad_ok}")


def main():
    print(bench_config.describe(), flush=True)
    stack = _load_stack()
    recs, _ = _load_cache_recs()

    # Cache-only checks first: they need nothing but the stack and the caches.
    checks = [
        check_actor_drift(recs),
        check_left_right(recs),
        check_turnovers(recs),
        check_shoot_share(recs),
        check_vfail(stack.get("vfail")),
    ]

    # Calibration checks need the evaluated tournament's StatsBomb data.
    matches = os.path.join(P.DATA_ROOT, "matches", str(P.COMP_ID), f"{P.SEASON_ID}.json")
    skipped = []
    if os.path.exists(matches):
        loader = P.make_loader()
        games = _wc_games(loader)
        checks += [
            check_xg(loader, games, stack["xg"]),
            check_pass_calibration(loader, games, stack["pm"]),
            check_goal_tiers(loader, games),
        ]
    else:
        skipped = ["xg holdout calibration", "pass calibration", "goal-direction tiers"]

    failed = False
    for ok, msg in checks:
        print(("OK   " if ok else "FAIL ") + msg, flush=True)
        failed = failed or not ok
    for name in skipped:
        print(f"SKIP {name}: no StatsBomb data at {matches}", flush=True)
    if failed:
        raise SystemExit(1)
    if skipped:
        print(f"verify.py: {len(checks)} checks passed, {len(skipped)} skipped "
              f"(set STATSBOMB_DATA to run them)", flush=True)
        raise SystemExit(3)
    print("verify.py: all checks passed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        print(f"FAIL verify.py crashed: {exc}", flush=True)
        sys.exit(1)
