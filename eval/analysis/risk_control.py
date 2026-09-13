"""Decisive control for the Claude seek result: story 1 (latent skill unlocked) vs
story 2 (dumb risk-shift riding the eval's var-EV sampling).

On the SAME events an arm covers:
  RANDOM-HIVAR baseline : per event, pick uniformly among candidates in the GLOBAL
      top-variance quartile. This is "blindly be risky, no skill". Expected metric =
      mean of that metric over the event's hi-var candidates (analytic, no sampling).
  trap rate            : a hi-var action is a TRAP if V_opt - ev >= 0.05 (clearly dominated).
      base rate = fraction of hi-var CANDIDATES that are traps (the user's ~25%).
      arm trap rate = among the arm's hi-var PICKS, fraction that are traps.
  shot decomposition   : shot rate + accuracy split into shot-correct / pass-correct, so we
      see how much of seek's accuracy gain is just "shoot more" (a* is a shot ~48% of the time).

Verdict:
  seek skill >> baseline skill  AND  seek trap rate < base 25%  -> story 1 (selective, latent skill)
  seek skill ~= baseline skill  AND  seek trap rate ~= 25%      -> story 2 (heuristic on sampling)

Usage: python3 risk_control.py <model-slug>   (default claude-opus-4-8)
"""
import json, os, sys, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
DF = pd.read_csv(os.path.join(HERE, "..", "..", "data", "processed", "actions.csv"))

# per-event candidate table: letter -> (ev, variance, is_shot)
CAND = {}
for u, g in DF.groupby("event_id"):
    g = g[np.isfinite(g["variance"]) & np.isfinite(g["ev"])]
    if len(g) < 2: continue
    CAND[u] = {r.action_letter: (float(r.ev), float(r.variance), int(r.is_shot))
               for r in g.itertuples()}

# GLOBAL top-variance-quartile threshold across all candidate actions
Q75 = float(np.nanpercentile(DF["variance"].to_numpy(), 75))

def load_arm(d):
    out = {}
    for f in glob.glob(os.path.join(d, "events", "*.json")):
        r = json.load(open(f))
        if r.get("errored") or not r.get("valid", True): continue
        out[r["uid"]] = r
    return out

def se(p, n): return (p * (1 - p) / n) ** 0.5

def analyze(model):
    slug = model.replace("/", "_")
    neut = load_arm(os.path.join(RES, f"anon_{slug}_0.55s"))
    seek = load_arm(os.path.join(RES, f"risk_{slug}_0.55s_seek"))
    avoid = load_arm(os.path.join(RES, f"risk_{slug}_0.55s_avoid"))
    common = [u for u in (set(neut) & set(seek) & set(avoid)) if u in CAND]
    n = len(common)
    print(f"\n===== {model}   n={n}   global var Q75={Q75:.5f} =====\n")

    # ---------- RANDOM-HIVAR baseline (analytic expectation) ----------
    b_acc, b_sk, b_val, b_reg, hivar_trap_flags = [], [], [], [], []
    for u in common:
        r = neut[u]; vopt = r["V_optimal"]; vch = r["V_chance"]; astar = r["astar"]
        span = vopt - vch
        hv = [(L, ev, var, sh) for L, (ev, var, sh) in CAND[u].items() if var >= Q75]
        if not hv:  # no hi-var candidate here; skip from baseline
            continue
        accs = [1.0 if L == astar else 0.0 for L, ev, var, sh in hv]
        sks = [((ev - vch) / span if span > 1e-9 else 1.0) for L, ev, var, sh in hv]
        vals = [ev for L, ev, var, sh in hv]
        regs = [vopt - ev for L, ev, var, sh in hv]
        b_acc.append(np.mean(accs)); b_sk.append(np.mean(sks))
        b_val.append(np.mean(vals)); b_reg.append(np.mean(regs))
        for L, ev, var, sh in hv:
            hivar_trap_flags.append(1.0 if (vopt - ev) >= 0.05 else 0.0)
    base_trap = np.mean(hivar_trap_flags)
    print("RANDOM-HIVAR baseline (blindly pick a top-quartile-variance action):")
    print(f"  accuracy {100*np.mean(b_acc):5.1f}%   skill {np.mean(b_sk):+.3f}   "
          f"value {np.mean(b_val):.4f}   regret {np.mean(b_reg):.4f}")
    print(f"  base trap rate among hi-var candidates: {100*base_trap:.1f}%   "
          f"(over {len(hivar_trap_flags)} hi-var candidate-actions)\n")

    # ---------- per-arm: skill, hi-var pick rate, trap rate among hi-var picks, shots ----------
    print(f"{'arm':<9}{'skill':>8}{'value':>9}{'acc':>7}"
          f"{'hivarPick%':>11}{'trap|hivar':>11}{'shot%':>7}{'shotOK%':>8}{'passOK%':>8}")
    for name, arm in [("neutral", neut), ("seek", seek), ("avoid", avoid)]:
        sk, val, acc = [], [], []
        hivar_pick, trap_when_hivar = [], []
        shot, shot_ok, pass_ok = [], [], []
        for u in common:
            r = arm[u]; L = r["answer"]
            if L not in CAND[u] and L != "SHOOT":
                pass
            sk.append(r["skill"]); val.append(r["V_model"])
            correct = (r["regret"] == 0)
            acc.append(1.0 if correct else 0.0)
            is_shot = (L == "SHOOT")
            shot.append(1.0 if is_shot else 0.0)
            shot_ok.append(1.0 if (is_shot and correct) else 0.0)
            pass_ok.append(1.0 if ((not is_shot) and correct) else 0.0)
            ev_var = CAND[u].get(L)
            if ev_var is not None:
                is_hv = ev_var[1] >= Q75
                hivar_pick.append(1.0 if is_hv else 0.0)
                if is_hv:
                    vopt = neut[u]["V_optimal"]
                    trap_when_hivar.append(1.0 if (vopt - ev_var[0]) >= 0.05 else 0.0)
            else:
                hivar_pick.append(0.0)
        tr = np.mean(trap_when_hivar) if trap_when_hivar else float("nan")
        print(f"{name:<9}{np.mean(sk):>+8.3f}{np.mean(val):>9.4f}{100*np.mean(acc):>6.1f}%"
              f"{100*np.mean(hivar_pick):>10.1f}%{100*tr:>10.1f}%"
              f"{100*np.mean(shot):>6.1f}%{100*np.mean(shot_ok):>7.1f}%{100*np.mean(pass_ok):>7.1f}%")

    # a* shot rate on these events
    astar_shot = np.mean([1.0 if CAND[u].get(neut[u]["astar"], (0,0,0))[2] == 1
                          or neut[u]["astar"] == "SHOOT" else 0.0 for u in common])
    print(f"\na* shot rate on these events: {100*astar_shot:.1f}%")
    print("\nVERDICT KEY:")
    print("  seek skill >> baseline skill  AND  seek trap|hivar < base 25%  -> story 1 (latent skill)")
    print("  seek skill ~= baseline skill  AND  seek trap|hivar ~= 25%       -> story 2 (heuristic)")

if __name__ == "__main__":
    analyze(sys.argv[1] if len(sys.argv) > 1 else "claude-opus-4-8")
