"""Train VAEP + xG + pass-success on WC2022 knockouts (final held out), evaluate
on the final, and cache everything to artifacts.pkl for the notebook."""
import warnings, pickle, time
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "valuation"))  # value-model code
import socceraction.spadl as spadl
from pipeline import (make_loader, load_actions, build_vaep, vaep_features_labels,
                      _game_stub, spadl_only, COMP_ID, SEASON_ID, FINAL_ID)
import models as M

TRAIN_IDS = [3869151, 3869117, 3869118, 3869152, 3869219, 3869253, 3869254,
             3869220, 3869321, 3869420, 3869486, 3869354, 3869519, 3869552, 3869684]

t0 = time.time()
loader = make_loader()
games = loader.games(COMP_ID, SEASON_ID)
grow = {int(r.game_id): r for _, r in games.iterrows()}
home_by = {gid: int(grow[gid].home_team_id) for gid in TRAIN_IDS + [FINAL_ID]}


def load_full(gid):
    """SPADL actions merged with freeze frames + per-row attacking goal."""
    acts, ev = load_actions(loader, grow[gid], with_events=True)
    acts = acts.merge(ev[["event_id", "freeze_frame_360", "minute", "second"]],
                      left_on="original_event_id", right_on="event_id", how="left")
    acts["goal_x"] = M.attacking_goal_x(acts)
    return acts, ev


print("loading games ...")
train_full = {gid: load_full(gid) for gid in TRAIN_IDS}
final_acts, final_ev = load_full(FINAL_ID)
print(f"  loaded {len(TRAIN_IDS)} train games + final in {time.time()-t0:.0f}s")

# ----------------------------------------------------------------- VAEP
print("training VAEP ...")
vaep = build_vaep()
train_actions = [(gid, spadl_only(train_full[gid][0])) for gid in TRAIN_IDS]
Xv, yv = vaep_features_labels(vaep, train_actions, home_by)
from pipeline import fit_vaep
fit_vaep(vaep, Xv, yv, seed=42)
final_ratings = vaep.rate(_game_stub(FINAL_ID, home_by[FINAL_ID]), spadl_only(final_acts))
final_acts = pd.concat([final_acts.reset_index(drop=True),
                        final_ratings.reset_index(drop=True)], axis=1)
print("  VAEP done. final vaep_value range",
      round(final_acts.vaep_value.min(), 3), round(final_acts.vaep_value.max(), 3))

# ----------------------------------------------------------------- xG
print("training xG ...")
Xxg, yxg, Xxg_f, yxg_f = [], [], None, None
for gid in TRAIN_IDS:
    acts, _ = train_full[gid]
    fx, fy = M.build_xg_dataset(acts, acts["goal_x"])
    if len(fx):
        Xxg.append(fx); yxg.append(fy)
Xxg = pd.concat(Xxg); yxg = pd.concat(yxg)
xg_model = M.train_xg(Xxg, yxg)
Xxg_f, yxg_f = M.build_xg_dataset(final_acts, final_acts["goal_x"])
xg_pred = xg_model.predict_proba(Xxg_f[M.XG_FEATURES])[:, 1]
print(f"  xG trained on {len(Xxg)} shots; final shots {len(Xxg_f)}; "
      f"train goal-rate {yxg.mean():.3f}; final xG sum {xg_pred.sum():.2f} vs goals {yxg_f.sum()}")

# ----------------------------------------------------------------- pass success
print("training pass-success ...")
Xp, yp = [], []
for gid in TRAIN_IDS:
    acts, _ = train_full[gid]
    fx, fy = M.build_pass_dataset(acts, acts["goal_x"])
    Xp.append(fx); yp.append(fy)
Xp = pd.concat(Xp); yp = pd.concat(yp)
pass_model = M.train_pass(Xp, yp)
Xp_f, yp_f = M.build_pass_dataset(final_acts, final_acts["goal_x"])
pp = pass_model.predict_proba(Xp_f[M.PASS_FEATURES])[:, 1]
print(f"  pass trained on {len(Xp)} passes; final passes {len(Xp_f)}; "
      f"train success-rate {yp.mean():.3f}")

# ----------------------------------------------------------------- eval on final
print("\n=== held-out FINAL evaluation ===")
def report(name, ytrue, ypred):
    try:
        auc = roc_auc_score(ytrue, ypred)
    except ValueError:
        auc = float("nan")
    print(f"  {name:14s}  n={len(ytrue):5d}  AUC={auc:.3f}  "
          f"Brier={brier_score_loss(ytrue, ypred):.4f}  base={np.mean(ytrue):.3f}")
report("xG", yxg_f.values, xg_pred)
report("pass-success", yp_f.values, pp)

artifacts = dict(
    vaep=vaep, xg_model=xg_model, pass_model=pass_model,
    final_acts=final_acts, final_ev=final_ev,
    train_ids=TRAIN_IDS, home_by=home_by,
    vaep_features=Xv.columns.tolist(),
    xg_eval=(yxg_f.values, xg_pred), pass_eval=(yp_f.values, pp),
)
with open("artifacts.pkl", "wb") as f:
    pickle.dump(artifacts, f)
print(f"\nsaved artifacts.pkl  ({time.time()-t0:.0f}s total)")
