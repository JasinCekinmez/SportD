"""Evaluate EVERY attacking-half decision in the final, rank by Δ, cache the
results, and render the high-divergence "goal views". Heavy (~12 min) -- run once;
the notebook loads divergence_cache.pkl and re-plots from it.

Reuses the seeded models cached by the timing run (_cache_models.pkl) so the
ranking matches the notebook's seed=42 models exactly.
"""
import warnings, pickle, time, os
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "valuation"))  # value-model code
import pipeline as P, models as M, counterfactual as CF, viz
from pipeline import short_name

# ---- train the seeded value stack (matches the notebook exactly) -------------
TRAIN_IDS = [3869151, 3869117, 3869118, 3869152, 3869219, 3869253, 3869254,
             3869220, 3869321, 3869420, 3869486, 3869354, 3869519, 3869552, 3869684]
loader = P.make_loader()
games = loader.games(P.COMP_ID, P.SEASON_ID)
grow = {int(r.game_id): r for _, r in games.iterrows()}
home_by = {g: int(grow[g].home_team_id) for g in TRAIN_IDS + [P.FINAL_ID]}


def load_full(gid):
    acts, ev_ = P.load_actions(loader, grow[gid], with_events=True)
    acts = acts.merge(ev_[["event_id", "freeze_frame_360", "minute", "second"]],
                      left_on="original_event_id", right_on="event_id", how="left")
    acts["goal_x"] = M.attacking_goal_x(acts)
    return acts, ev_


print("training value stack ...", flush=True)
train_full = {g: load_full(g) for g in TRAIN_IDS}
vaep = P.build_vaep()
Xv, yv = P.vaep_features_labels(vaep, [(g, P.spadl_only(train_full[g][0])) for g in TRAIN_IDS], home_by)
P.fit_vaep(vaep, Xv, yv)
Xxg = [d for g in TRAIN_IDS for d in [M.build_xg_dataset(train_full[g][0], train_full[g][0]["goal_x"])] if len(d[0])]
xg = M.train_xg(pd.concat([d[0] for d in Xxg]), pd.concat([d[1] for d in Xxg]))
Xp = [M.build_pass_dataset(train_full[g][0], train_full[g][0]["goal_x"]) for g in TRAIN_IDS]
pm = M.train_pass(pd.concat([d[0] for d in Xp]), pd.concat([d[1] for d in Xp]))

fa, ev = load_full(P.FINAL_ID)
stub = P._game_stub(P.FINAL_ID, home_by[P.FINAL_ID])
mask = (fa.type_name.isin(["pass", "shot"]) & fa.freeze_frame_360.notna() & (fa.period_id <= 4))
dec = fa[mask].copy()
dec = dec[((dec.goal_x > 52) & (dec.start_x > 60)) | ((dec.goal_x < 52) & (dec.start_x < 45))]
dec_idx = list(dec.index)
print(f"  trained; {len(dec_idx)} attacking-half decisions to score.", flush=True)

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
    if o["type"] == "shot":
        return "shoot"
    return "pass " + CF.describe_target(r["actor_xy"], (o["end_x"], o["end_y"]), r["goal_x"])


t0 = time.time(); recs = []
for n, gi in enumerate(dec_idx, 1):
    k = fa.index.get_loc(gi)
    a = fa.iloc[k]
    try:
        r = CF.evaluate_decision(vaep, pm, xg, stub, fa, k, a.goal_x)
    except Exception as e:
        continue
    player = short_name(name_of.get(a.player_id, "?"))
    team = team_of.get(a.team_id, "?")
    recs.append(dict(idx=int(gi), minute=int(a.minute), second=int(a.second),
                     player=player, team=team, took=took_str(a),
                     optimal=optimal_str(a, r), v_hum=r["v_human"],
                     v_opt=r["v_optimal"], delta=r["delta"], res=r))
    if n % 50 == 0:
        print(f"  {n}/{len(dec_idx)} decisions  ({time.time()-t0:.0f}s)", flush=True)

recs.sort(key=lambda d: d["delta"], reverse=True)
pickle.dump(recs, open("divergence_cache.pkl", "wb"))
print(f"evaluated {len(recs)} decisions in {time.time()-t0:.0f}s; cached.")

# render top-100 individual "goal views"
os.makedirs("divergence_views", exist_ok=True)
TOPN = min(100, len(recs))
for rank, d in enumerate(recs[:TOPN], 1):
    evs = np.array([o["ev"] for o in d["res"]["options"]] + [d["res"]["human"]["ev"]])
    var = float(np.mean((evs - evs.mean()) ** 2))
    title = (f"#{rank}  {d['player']} ({d['team']})  {d['minute']}:{d['second']:02d}\n"
             f"human: {d['took']}  |  a*: {d['optimal']}  |  Δ={d['delta']:.3f}"
             f"  |  var={var:.4f} (sd={np.sqrt(var):.3f})")
    fig = viz.plot_decision(d["res"], short_name, title=title)
    fig.savefig(f"divergence_views/rank{rank:03d}_{d['minute']:03d}m{d['second']:02d}_"
                f"{d['player'].replace(' ','')}.png", dpi=85, bbox_inches="tight")
    plt.close(fig)
print(f"saved {TOPN} goal views to divergence_views/")

dd = pd.DataFrame([{k: v for k, v in d.items() if k != "res"} for d in recs])
print("Δ distribution:", dd.delta.describe().round(3).to_dict())
print(f"decisions with Δ>0.05: {(dd.delta>0.05).sum()}, Δ>0.10: {(dd.delta>0.10).sum()}")
