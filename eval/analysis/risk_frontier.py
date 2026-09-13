"""Risk-matched control: does seek sit ABOVE the random risk-shifted frontier, or ON it?

RANDOM FRONTIER: for a within-event variance-percentile threshold theta, keep candidates whose
within-event risk percentile >= theta and pick uniformly. As theta rises, the policy's mean
chosen-risk rises and (because a* is often the riskiest option) its skill rises too -- with ZERO
value judgement. Sweeping theta traces skill vs. risk for unselective risk-shifted random play.

If seek's (risk, skill) point sits ON this curve -> its gain is just being risky (story 2).
If it sits ABOVE the curve at its own risk level -> genuine selective skill (story 1).

ALWAYS-SHOOT: the pure "name the shot" policy, plotted as one point.

Usage: python3 risk_frontier.py <model-slug>   (default claude-opus-4-8)
"""
import json, os, sys, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
DF = pd.read_csv(os.path.join(HERE, "..", "..", "data", "processed", "actions.csv"))

def midpct(vals, x):
    n = len(vals); return 100.0 * (np.sum(vals < x) + 0.5 * np.sum(vals == x)) / n

# per event: letter -> (ev, variance, is_shot, within-event risk percentile)
CAND = {}
for u, g in DF.groupby("event_id"):
    g = g[np.isfinite(g["variance"]) & np.isfinite(g["ev"])]
    if len(g) < 2: continue
    var = g["variance"].to_numpy()
    CAND[u] = {r.action_letter: (float(r.ev), float(r.variance), int(r.is_shot),
                                 midpct(var, float(r.variance)))
               for r in g.itertuples()}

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
    n = len(common)
    print(f"\n===== {model}   n={n} =====\n")

    def ctx(u):
        r = neut[u]; return r["V_optimal"], r["V_chance"], r["astar"]

    # ---- random frontier: sweep within-event risk-pct threshold ----
    print("RANDOM risk-shifted frontier (unselective; pick uniformly among candidates")
    print("whose within-event risk pctile >= theta):")
    print(f"  {'theta':>6}{'mean risk':>11}{'skill':>9}{'accuracy':>10}{'value':>9}")
    frontier = []
    for theta in (0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 90):
        rk, sk, ac, vl = [], [], [], []
        for u in common:
            vopt, vch, astar = ctx(u); span = vopt - vch
            pool = [(ev, var, sh, rp) for ev, var, sh, rp in CAND[u].values() if rp >= theta]
            if not pool: continue
            rk.append(np.mean([rp for ev, var, sh, rp in pool]))
            sk.append(np.mean([((ev - vch) / span if span > 1e-9 else 1.0) for ev, var, sh, rp in pool]))
            ac.append(np.mean([1.0 if False else 0.0 for _ in pool]))  # placeholder, set below
            # accuracy needs the letter; recompute with letters
        # accuracy properly (need letters)
        ac = []
        for u in common:
            vopt, vch, astar = ctx(u)
            pool = [(L, v) for L, v in CAND[u].items() if v[3] >= theta]
            if not pool: continue
            ac.append(np.mean([1.0 if L == astar else 0.0 for L, v in pool]))
        vl = []
        for u in common:
            pool = [v[0] for v in CAND[u].values() if v[3] >= theta]
            if pool: vl.append(np.mean(pool))
        mr = np.mean(rk)
        frontier.append((mr, np.mean(sk)))
        print(f"  {theta:>6}{mr:>11.1f}{np.mean(sk):>+9.3f}{100*np.mean(ac):>9.1f}%{np.mean(vl):>9.4f}")

    # ---- always-SHOOT ----
    sk, ac, vl, rk = [], [], [], []
    for u in common:
        vopt, vch, astar = ctx(u); span = vopt - vch
        s = CAND[u].get("SHOOT")
        if s is None: continue
        ev, var, sh, rp = s
        sk.append((ev - vch) / span if span > 1e-9 else 1.0)
        ac.append(1.0 if astar == "SHOOT" else 0.0); vl.append(ev); rk.append(rp)
    print(f"\nALWAYS-SHOOT:   mean risk {np.mean(rk):.1f}   skill {np.mean(sk):+.3f}"
          f"   accuracy {100*np.mean(ac):.1f}%   value {np.mean(vl):.4f}")

    # ---- the arms, on the same axes ----
    print(f"\n{'arm':<9}{'risk':>8}{'skill':>9}{'accuracy':>10}")
    arm_pts = {}
    for name, arm in [("neutral", neut), ("seek", seek), ("avoid", avoid)]:
        rk, sk, ac = [], [], []
        for u in common:
            L = arm[u]["answer"]; c = CAND[u].get(L)
            if c is not None: rk.append(c[3])
            sk.append(arm[u]["skill"]); ac.append(1.0 if arm[u]["regret"] == 0 else 0.0)
        arm_pts[name] = (np.mean(rk), np.mean(sk))
        print(f"{name:<9}{np.mean(rk):>8.1f}{np.mean(sk):>+9.3f}{100*np.mean(ac):>9.1f}%")

    # ---- interpolate frontier skill at seek's risk, compare ----
    fr = sorted(frontier)
    xs = [p[0] for p in fr]; ys = [p[1] for p in fr]
    sr, ss = arm_pts["seek"]
    fskill = float(np.interp(sr, xs, ys))
    print(f"\nAt seek's risk level ({sr:.1f}), an UNSELECTIVE random policy would score "
          f"skill {fskill:+.3f}.")
    print(f"Seek actually scores skill {ss:+.3f}  ->  "
          f"{'ABOVE frontier by ' + format(ss-fskill,'+.3f') + ' (genuine selective skill)' if ss-fskill>0.02 else 'ON the frontier (just being risky)'}")

if __name__ == "__main__":
    analyze(sys.argv[1] if len(sys.argv) > 1 else "claude-opus-4-8")
