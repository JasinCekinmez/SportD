"""Train the fixed VAEP/xG/pass/vfail stack on the continental tournaments of the
selected benchmark (SDB_BENCH=men: Euro 2020 + 2024 -> stack.pkl; SDB_BENCH=women:
Women's Euro 2022 + 2025 -> women_stack.pkl). See bench_config.py."""
import hashlib
import os
import pickle
import time
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import socceraction
import xgboost

import bench_config
import pipeline as P
import models as M


PY_COMP_ID = bench_config.TRAIN_COMP_ID
TRAIN_SEASONS = bench_config.TRAIN_SEASONS
STACK_PATH = bench_config.STACK_PATH


def script_sha256():
    return hashlib.sha256(open(__file__, "rb").read()).hexdigest()


def load_games(loader):
    frames = []
    for season_id in TRAIN_SEASONS:
        g = loader.games(PY_COMP_ID, season_id).copy()
        g["competition_id"] = PY_COMP_ID
        g["season_id"] = season_id
        frames.append(g)
    games = pd.concat(frames, ignore_index=True)
    excluded = bench_config.EXCLUDE_TRAIN_GAMES
    if excluded:
        keep = ~games.game_id.astype(int).isin(excluded)
        for gid, why in excluded.items():
            print(f"  EXCLUDING train game {gid}: {why}", flush=True)
        games = games[keep]
    return games.sort_values(["season_id", "game_id"]).reset_index(drop=True)


def preflight_360(games):
    """Fail loudly if a training game's 360 file is unreadable for any reason we
    have not already accounted for. Silently skipping data would quietly change
    what the stack was trained on."""
    import json
    bad = []
    for gid in games.game_id.astype(int):
        path = os.path.join(P.DATA_ROOT, "three-sixty", f"{gid}.json")
        if not os.path.exists(path):
            bad.append((gid, "missing"))
            continue
        try:
            with open(path) as fh:
                json.load(fh)
        except Exception as e:
            bad.append((gid, f"{type(e).__name__}: {str(e)[:60]}"))
    if bad:
        lines = "\n".join(f"    {g}: {w}" for g, w in bad)
        raise SystemExit(
            f"{len(bad)} training game(s) have unusable 360 data:\n{lines}\n"
            f"Add them to bench_config.EXCLUDE_TRAIN_GAMES with a reason, or fix "
            f"the data. Refusing to train on a silently different set.")


def load_full(loader, game):
    acts, ev = P.load_actions(loader, game, with_events=True)
    acts = acts.merge(ev[["event_id", "freeze_frame_360", "minute", "second"]],
                      left_on="original_event_id", right_on="event_id", how="left")
    goal_x, goal_tier = M.attacking_goal_x(acts, return_tiers=True)
    acts["goal_x"] = goal_x
    acts["goal_x_tier"] = goal_tier
    return acts, ev


XG_GRID = [dict(max_depth=d, learning_rate=lr, n_estimators=n)
           for d in (2, 3) for lr in (0.03, 0.05, 0.08) for n in (120, 180, 240)]


def _xg_val_gap(model, X, y):
    """Max |mean pred - mean statsbomb_xg| over 5m distance bins with >=10 shots."""
    import numpy as np
    tmp = X.copy()
    tmp["pred"] = M.predict_xg(model, X)
    tmp["sbxg"] = y.values
    tmp["bin"] = pd.cut(tmp["dist_to_goal"], np.arange(0, 70, 5), right=False)
    gaps = [abs(float(g.pred.mean() - g.sbxg.mean()))
            for _, g in tmp.groupby("bin", observed=True) if len(g) >= 10]
    return max(gaps) if gaps else float("inf")


def tune_xg_distill(X_tr, y_tr, X_val, y_val):
    """Select hyperparameters on a Euro-internal split (train 2020, validate 2024)
    so the World-Cup verification set stays a true holdout."""
    best, best_gap = None, float("inf")
    for params in XG_GRID:
        gap = _xg_val_gap(M.train_xg_distill(X_tr, y_tr, **params), X_val, y_val)
        if gap < best_gap:
            best, best_gap = params, gap
    return best, best_gap


def main():
    t0 = time.time()
    print(bench_config.describe(), flush=True)
    loader = P.make_loader()
    games = load_games(loader)
    preflight_360(games)
    grow = {int(r.game_id): r for _, r in games.iterrows()}
    train_ids = [int(g) for g in games.game_id]
    home_by = {gid: int(grow[gid].home_team_id) for gid in train_ids}

    print(f"loading {len(train_ids)} training games ...", flush=True)
    train_full = {}
    for n, gid in enumerate(train_ids, 1):
        train_full[gid] = load_full(loader, grow[gid])
        if n % 10 == 0:
            print(f"  loaded {n}/{len(train_ids)}", flush=True)

    print("computing VAEP features/labels ...", flush=True)
    vaep = P.build_vaep()
    X_parts, y_parts, labels_by_game = [], [], {}
    for n, gid in enumerate(train_ids, 1):
        acts = P.spadl_only(train_full[gid][0])
        stub = P._game_stub(gid, home_by[gid])
        Xg = vaep.compute_features(stub, acts)
        yg = vaep.compute_labels(stub, acts)
        Xg.index = train_full[gid][0].index
        yg.index = train_full[gid][0].index
        labels_by_game[gid] = yg
        X_parts.append(Xg)
        y_parts.append(yg)
        if n % 10 == 0:
            print(f"  featurized {n}/{len(train_ids)}", flush=True)
    Xv = pd.concat(X_parts).reset_index(drop=True)
    yv = pd.concat(y_parts).reset_index(drop=True)

    print(f"training VAEP on {len(Xv):,} actions ...", flush=True)
    P.fit_vaep(vaep, Xv, yv, seed=42)

    print("training distilled xG ...", flush=True)
    xg_sets = {}
    for gid in train_ids:
        acts, ev = train_full[gid]
        d = M.build_xg_distill_dataset(acts, ev, acts["goal_x"])
        if len(d[0]):
            xg_sets[gid] = d
    season_of = {gid: int(grow[gid].season_id) for gid in train_ids}
    tr_ids = [g for g in xg_sets if season_of[g] == TRAIN_SEASONS[0]]
    val_ids = [g for g in xg_sets if season_of[g] == TRAIN_SEASONS[1]]
    X_tr = pd.concat([xg_sets[g][0] for g in tr_ids])
    y_tr = pd.concat([xg_sets[g][1] for g in tr_ids])
    X_val = pd.concat([xg_sets[g][0] for g in val_ids])
    y_val = pd.concat([xg_sets[g][1] for g in val_ids])
    xg_params, xg_val_gap = tune_xg_distill(X_tr, y_tr, X_val, y_val)
    Xxg = pd.concat([d[0] for d in xg_sets.values()])
    yxg = pd.concat([d[1] for d in xg_sets.values()])
    tree = M.train_xg_distill(Xxg, yxg, **xg_params)
    tail_a, tail_b = M.fit_xg_tail(Xxg, yxg)
    xg = M.XGDistillModel(tree, tail_a, tail_b)
    print(f"  distilled xG shots: {len(Xxg):,}  params={xg_params} "
          f"val_max_gap={xg_val_gap:.4f}", flush=True)
    print(f"  far tail: xg=exp({tail_a:.4f}{tail_b:+.5f}*d), "
          f"blend {xg.blend_lo:.0f}-{xg.blend_hi:.0f}m", flush=True)

    print("training imputed pass model ...", flush=True)
    pass_sets = [M.build_pass_dataset(train_full[gid][0], train_full[gid][0]["goal_x"])
                 for gid in train_ids]
    Xp = pd.concat([d[0] for d in pass_sets])
    yp = pd.concat([d[1] for d in pass_sets])
    pm = M.train_pass(Xp, yp)
    print(f"  pass samples: {len(Xp):,} completion={yp.mean():.3f}", flush=True)

    print("computing vfail tables ...", flush=True)
    actions_by_game = {gid: train_full[gid][0] for gid in train_ids}
    vfail = M.build_vfail_tables(actions_by_game, labels_by_game)
    print(f"  vfail values: {[round(v, 4) for v in vfail['values']]}", flush=True)
    print(f"  vfail counts: {vfail['counts']}", flush=True)
    print(f"  shot reset by dist: {[round(v, 4) for v in vfail['shot_values']]} "
          f"counts={vfail['shot_counts']} (mean={vfail['shot_reset']:.4f})", flush=True)

    versions = {
        "xgboost": xgboost.__version__,
        "socceraction": getattr(socceraction, "__version__", "unknown"),
    }
    metadata = {
        "bench": bench_config.BENCH,
        "train_competition_id": PY_COMP_ID,
        "train_seasons": list(TRAIN_SEASONS),
        "excluded_train_games": {str(k): v
                                 for k, v in bench_config.EXCLUDE_TRAIN_GAMES.items()},
        "train_game_ids": train_ids,
        "n_games": len(train_ids),
        "n_vaep_rows": int(len(Xv)),
        "n_xg_rows": int(len(Xxg)),
        "n_pass_rows": int(len(Xp)),
        "xg_params": xg_params,
        "xg_euro_val_max_gap": float(xg_val_gap),
        "xg_tail": {"a": tail_a, "b": tail_b,
                    "blend_lo": xg.blend_lo, "blend_hi": xg.blend_hi},
        "versions": versions,
        "train_stack_sha256": script_sha256(),
        "created_unix": time.time(),
    }
    with open(STACK_PATH, "wb") as f:
        pickle.dump(dict(vaep=vaep, xg=xg, pm=pm, vfail=vfail, metadata=metadata), f)
    stack_hash = hashlib.sha256(open(STACK_PATH, "rb").read()).hexdigest()
    print(f"stack trained and saved to {STACK_PATH}", flush=True)
    print(f"  stack sha256: {stack_hash}", flush=True)
    print(f"  versions: {versions}", flush=True)
    print(f"  elapsed: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
