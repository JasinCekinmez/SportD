"""Re-score on PASS-a* events (a* is a pass, so shooting is always wrong -> the shoot shortcut
is removed and only genuine pass-evaluation scores). Report both splits honestly:
  PASS-a*  : events where the answer key's optimal action is a pass
  SHOOT-a* : events where it is the shot
Rows: real player, neutral / seek / avoid (this model), and RANDOM (uniform over options).
If on PASS-a* we see players > models > random, the benchmark's real measuring power lives there.

Usage: python3 risk_passonly.py <model-slug>   (default claude-opus-4-8)
"""
import json, os, sys, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
DF = pd.read_csv(os.path.join(HERE, "..", "..", "data", "processed", "actions.csv"))

def midpct(vals, x):
    n = len(vals); return 100.0 * (np.sum(vals < x) + 0.5 * np.sum(vals == x)) / n

CAND = {}
for u, g in DF.groupby("event_id"):
    g = g[np.isfinite(g["variance"]) & np.isfinite(g["ev"])]
    if len(g) < 2: continue
    var = g["variance"].to_numpy()
    CAND[u] = {r.action_letter: (float(r.ev), float(r.variance), int(r.is_shot),
                                 midpct(var, float(r.variance))) for r in g.itertuples()}

def load_arm(d):
    out = {}
    for f in glob.glob(os.path.join(d, "events", "*.json")):
        r = json.load(open(f))
        if r.get("errored") or not r.get("valid", True): continue
        out[r["uid"]] = r
    return out

def analyze(model):
    slug = model.replace("/", "_")
    neut = load_arm(os.path.join(RES, f"anon_{slug}_0.55s"))
    seek = load_arm(os.path.join(RES, f"risk_{slug}_0.55s_seek"))
    avoid = load_arm(os.path.join(RES, f"risk_{slug}_0.55s_avoid"))
    common = [u for u in (set(neut) & set(seek) & set(avoid)) if u in CAND]

    pass_ev = [u for u in common if neut[u]["astar"] != "SHOOT"]
    shot_ev = [u for u in common if neut[u]["astar"] == "SHOOT"]

    def stats_arm(arm, evs):
        acc, sk, val, reg, shot, rk = [], [], [], [], [], []
        for u in evs:
            r = arm[u]; L = r["answer"]
            acc.append(1.0 if r["regret"] == 0 else 0.0)
            sk.append(r["skill"]); val.append(r["V_model"]); reg.append(r["regret"])
            shot.append(1.0 if L == "SHOOT" else 0.0)
            c = CAND[u].get(L)
            if c is not None: rk.append(c[3])
        return (100*np.mean(acc), np.mean(sk), np.mean(val), np.mean(reg),
                100*np.mean(shot), np.mean(rk))

    def stats_human(evs):
        acc, sk, reg, shot, rk = [], [], [], [], []
        for u in evs:
            r = neut[u]; h = r["human"]; vopt = r["V_optimal"]; vch = r["V_chance"]
            span = vopt - vch; hr = r["human_regret"]
            acc.append(1.0 if h == r["astar"] else 0.0)
            sk.append(1 - hr/span if span > 1e-9 else 1.0)
            reg.append(hr); shot.append(1.0 if h == "SHOOT" else 0.0)
            c = CAND[u].get(h)
            if c is not None: rk.append(c[3])
        return (100*np.mean(acc), np.mean(sk), np.mean([neut[u]["V_optimal"]-neut[u]["human_regret"] for u in evs]),
                np.mean(reg), 100*np.mean(shot), np.mean(rk) if rk else float("nan"))

    def stats_random(evs):
        acc, val, reg, rk = [], [], [], []
        for u in evs:
            r = neut[u]; n = len(CAND[u]); vch = r["V_chance"]; vopt = r["V_optimal"]
            acc.append(1.0/n)                 # uniform over options
            val.append(vch); reg.append(vopt - vch); rk.append(50.0)
        return (100*np.mean(acc), 0.0, np.mean(val), np.mean(reg), float("nan"), 50.0)

    for label, evs in [("PASS-a* (shoot is always WRONG here)", pass_ev),
                       ("SHOOT-a* (the shot is the answer)", shot_ev),
                       ("ALL events", common)]:
        print(f"\n===== {model}   {label}   n={len(evs)} =====")
        print(f"{'strategy':<14}{'acc':>7}{'skill':>9}{'value':>9}{'regret':>9}{'shot%':>7}{'risk':>7}")
        rows = [("real player", stats_human(evs)),
                ("neutral", stats_arm(neut, evs)),
                ("seek", stats_arm(seek, evs)),
                ("avoid", stats_arm(avoid, evs)),
                ("RANDOM", stats_random(evs))]
        for name, s in rows:
            acc, sk, val, reg, shot, rk = s
            shot_s = f"{shot:>6.1f}%" if shot == shot else f"{'--':>7}"
            print(f"{name:<14}{acc:>6.1f}%{sk:>+9.3f}{val:>9.4f}{reg:>9.4f}{shot_s}{rk:>7.1f}")

if __name__ == "__main__":
    analyze(sys.argv[1] if len(sys.argv) > 1 else "claude-opus-4-8")
