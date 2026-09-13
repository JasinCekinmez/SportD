"""Score every past-halfway shot/pass of one game with the cached stack, render
the action_map + player_map pair for each, and cache the numbers.

    python score_render_game.py <game_id> <folder_name> [limit]

With limit set (smoke test) no cache is written, so the driver will redo the game.
"""
import sys, os, pickle, time, warnings, hashlib
warnings.filterwarnings("ignore")
import bench_config
os.environ.setdefault("MPLCONFIGDIR", os.path.join(bench_config.LOGS, "mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import numpy as np

import pipeline as P, models as M, counterfactual as CF
import render_maps as R
from pipeline import short_name

GID = int(sys.argv[1])
FOLDER = sys.argv[2]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 0

STACK_PATH = bench_config.STACK_PATH
STACK_HASH = hashlib.sha256(open(STACK_PATH, "rb").read()).hexdigest()
S = pickle.load(open(STACK_PATH, "rb"))
vaep, xg, pm = S["vaep"], S["xg"], S["pm"]
vfail = S.get("vfail")

loader = P.make_loader()
games = loader.games(P.COMP_ID, P.SEASON_ID)
g = games[games.game_id == GID].iloc[0]
fa, ev = P.load_actions(loader, g, with_events=True)
fa = fa.merge(ev[["event_id", "freeze_frame_360", "visible_area_360", "minute", "second"]],
              left_on="original_event_id", right_on="event_id", how="left")
fa["goal_x"] = M.attacking_goal_x(fa)
stub = P._game_stub(GID, int(g.home_team_id))

mask = fa.type_name.isin(["pass", "shot"]) & fa.freeze_frame_360.notna() & (fa.period_id <= 4)
dec = fa[mask]
dec = dec[((dec.goal_x > 52) & (dec.start_x > 52.5)) |
          ((dec.goal_x < 52) & (dec.start_x < 52.5))]
idxs = list(dec.index)[:LIMIT] if LIMIT else list(dec.index)

name_of = ev.dropna(subset=["player_id"]).set_index("player_id").player_name.to_dict()
team_of = ev.set_index("team_id").team_name.to_dict()
recipients = CF.recipient_map(ev, short_name)


def took_str(a):
    if a.type_name == "shot":
        return f"shot ({a.result_name})"
    who = recipients.get(a.original_event_id, "intercepted" if a.result_name == "fail" else "?")
    return f"pass → {who}"


def optimal_str(a, r):
    o = r["a_star"]
    if o["type"].startswith("shot"):
        return "shoot"
    return "pass " + CF.describe_target(r["actor_xy"], (o["end_x"], o["end_y"]), r["goal_x"])


outdir = os.path.join(bench_config.ALL_EVENTS, FOLDER)
os.makedirs(outdir, exist_ok=True)

t0 = time.time()
recs, failed = [], 0
for n, gi in enumerate(idxs, 1):
    k = fa.index.get_loc(gi)
    a = fa.iloc[k]
    try:
        r = CF.evaluate_decision(vaep, pm, xg, stub, fa, k, a.goal_x, vfail=vfail)
        evs = np.array([o["ev"] for o in r["options"]] + [r["human"]["ev"]])
        var = float(np.mean((evs - evs.mean()) ** 2))
        sd = float(np.sqrt(var))
        player = short_name(name_of.get(a.player_id, "?"))
        full = name_of.get(a.player_id, player)
        team = team_of.get(a.team_id, "?")
        took, opt = took_str(a), optimal_str(a, r)
        pref = f"{int(a.minute):03d}m{int(a.second):02d}_{player.replace(' ', '')}_i{int(gi)}"
        header = (f"{player} ({team})  {int(a.minute)}:{int(a.second):02d}  |  "
                  f"human: {took}  |  a*: {opt}  |  Δ={r['delta']:.3f}  |  sd={sd:.3f}")
        R.action_map(r, short_name, header, os.path.join(outdir, pref + "_action_map.png"))
        R.player_map(r, full, a.visible_area_360,
                     f"ANNOTATOR MAP  —  {full}  {int(a.minute)}:{int(a.second):02d}",
                     os.path.join(outdir, pref + "_player_map.png"))
        recs.append(dict(idx=int(gi), minute=int(a.minute), second=int(a.second),
                         event_uuid=str(a.original_event_id),
                         player=player, player_full=full, team=team, took=took,
                         optimal=opt, type=str(a.type_name), delta=float(r["delta"]),
                         v_hum=float(r["v_human"]), v_opt=float(r["v_optimal"]),
                         sd=sd, var=var, n_opts=len(evs), prefix=pref, res=r))
    except Exception as e:
        failed += 1
        print(f"  event {gi} failed: {e}", flush=True)
    if n % 50 == 0:
        print(f"  {n}/{len(idxs)}  ({time.time()-t0:.0f}s)", flush=True)

if not LIMIT:
    os.makedirs(bench_config.CACHES, exist_ok=True)
    pickle.dump(dict(game_id=GID, folder=FOLDER, stack_hash=STACK_HASH, recs=recs),
                open(os.path.join(bench_config.CACHES, f"{GID}.pkl"), "wb"))
print(f"{FOLDER}: {len(recs)} events scored+rendered, {failed} failed, "
      f"{time.time()-t0:.0f}s", flush=True)
