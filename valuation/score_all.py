"""Score EVERY pass/shot-with-360 decision across WC-2022 matches with the
Expected-VAEP scorer, compute the option-EV spread (std = √variance) per decision, and
tally how many scenes clear the variance filter (the "decision-relevant" scenes where
the candidate actions actually disagree in value).

Counting only -- no rendering. Resumable: each match's per-decision table is cached to
<OUT>/<match_id>.pkl and skipped if already present. The value stack (VAEP + xG + pass,
seed 42, Final held out) is trained once and cached to <OUT>/_stack_seed42.pkl so a
Slurm array can reuse it.

Heavy (~1-2 s/decision). Prefer a background job or a Slurm array (one match id/task).

Usage:
    python score_all.py                 # all 64 WC-2022 matches
    python score_all.py 3869685 3869684 # specific matches
    python score_all.py --tally         # just re-tally whatever is already cached
"""
import os
import sys
import time
import pickle
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import pipeline as P
import models as M
import counterfactual as CF
from pipeline import short_name

OUT = os.environ.get("SCORE_OUT", "vaep_scored")
TRAIN_IDS = [3869151, 3869117, 3869118, 3869152, 3869219, 3869253, 3869254,
             3869220, 3869321, 3869420, 3869486, 3869354, 3869519, 3869552, 3869684]
STD_THRESHOLDS = [0.02, 0.05, 0.08]


def load_full(loader, grow, gid):
    acts, ev = P.load_actions(loader, grow[gid], with_events=True)
    acts = acts.merge(ev[["event_id", "freeze_frame_360", "minute", "second"]],
                      left_on="original_event_id", right_on="event_id", how="left")
    acts["goal_x"] = M.attacking_goal_x(acts)
    return acts, ev


def get_stack(loader, grow):
    """Train (or load) the seed-42 value stack: (vaep, pass_model, xg_model)."""
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, "_stack_seed42.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    print("training value stack (15 knockouts, Final held out) ...", flush=True)
    home_by = {g: int(grow[g].home_team_id) for g in TRAIN_IDS}
    train_full = {g: load_full(loader, grow, g) for g in TRAIN_IDS}
    vaep = P.build_vaep()
    Xv, yv = P.vaep_features_labels(
        vaep, [(g, P.spadl_only(train_full[g][0])) for g in TRAIN_IDS], home_by)
    P.fit_vaep(vaep, Xv, yv)
    Xxg = [M.build_xg_dataset(train_full[g][0], train_full[g][0]["goal_x"]) for g in TRAIN_IDS]
    Xxg = [d for d in Xxg if len(d[0])]
    xg = M.train_xg(pd.concat([d[0] for d in Xxg]), pd.concat([d[1] for d in Xxg]))
    Xp = [M.build_pass_dataset(train_full[g][0], train_full[g][0]["goal_x"]) for g in TRAIN_IDS]
    pm = M.train_pass(pd.concat([d[0] for d in Xp]), pd.concat([d[1] for d in Xp]))
    pickle.dump((vaep, pm, xg), open(cache, "wb"))
    print("  trained + cached.", flush=True)
    return vaep, pm, xg


def score_match(vaep, pm, xg, loader, grow, gid):
    """Per-decision table for one match: idx, time, player, delta, ev_std, n_pass."""
    fa, ev = load_full(loader, grow, gid)
    stub = P._game_stub(gid, int(grow[gid].home_team_id))
    name_of = ev.dropna(subset=["player_id"]).set_index("player_id").player_name.to_dict()
    mask = (fa.type_name.isin(["pass", "shot"]) & fa.freeze_frame_360.notna()
            & (fa.period_id <= 4))
    dec = fa[mask]
    rows = []
    for gi in dec.index:
        k = fa.index.get_loc(gi)
        a = fa.iloc[k]
        try:
            r = CF.evaluate_decision(vaep, pm, xg, stub, fa, k, a.goal_x)
        except Exception:
            continue
        evs = [o["ev"] for o in r["options"]]
        rows.append(dict(
            match_id=gid, idx=int(gi), minute=int(a.minute), second=int(a.second),
            player=short_name(name_of.get(a.player_id, "?")),
            type=a.type_name, delta=float(r["delta"]), ev_std=float(np.std(evs)),
            n_pass=int(sum(1 for o in r["options"] if o["type"] == "pass")),
        ))
    return rows


def tally():
    """Aggregate every cached <match>.pkl into a quantity report."""
    files = [f for f in os.listdir(OUT) if f.endswith(".pkl") and not f.startswith("_")]
    allrows = []
    for f in files:
        allrows.extend(pickle.load(open(os.path.join(OUT, f), "rb")))
    if not allrows:
        print("nothing scored yet.")
        return
    df = pd.DataFrame(allrows)
    print(f"\n==== TALLY over {df.match_id.nunique()} matches / {len(df)} scored decisions ====")
    real = df[df.n_pass >= 4]
    print(f"decisions with >=4 pass options: {len(real)}")
    for t in STD_THRESHOLDS:
        hv = real[real.ev_std >= t]
        lo = int((hv.delta < 0.02).sum()); hi = int((hv.delta > 0.10).sum())
        print(f"  option-EV std >= {t:.2f}:  {len(hv):6d} scenes   "
              f"(low-Δ<0.02: {lo:5d}   high-Δ>0.10: {hi:5d})")
    return df


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--tally" in argv:
        tally()
        raise SystemExit(0)
    loader = P.make_loader()
    games = loader.games(P.COMP_ID, P.SEASON_ID)
    grow = {int(r.game_id): r for _, r in games.iterrows()}
    match_ids = [int(x) for x in argv] if argv else sorted(grow)
    vaep, pm, xg = get_stack(loader, grow)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for n, gid in enumerate(match_ids, 1):
        out_pkl = os.path.join(OUT, f"{gid}.pkl")
        if os.path.exists(out_pkl):
            print(f"[{n}/{len(match_ids)}] {gid}: cached, skip", flush=True)
            continue
        ts = time.time()
        rows = score_match(vaep, pm, xg, loader, grow, gid)
        pickle.dump(rows, open(out_pkl, "wb"))
        dt = time.time() - ts
        rate = dt / max(len(rows), 1)
        print(f"[{n}/{len(match_ids)}] {gid}: {len(rows)} decisions in {dt:.0f}s "
              f"({rate:.2f}s/dec)  [elapsed {time.time()-t0:.0f}s]", flush=True)
    tally()
