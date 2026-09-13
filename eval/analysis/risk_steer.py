"""Risk-steer arms vs neutral: does the steer move risk-taking WITHOUT improving value?

For a model, compares three arms on their common answer-keyed events:
  neutral = results/anon_<model>_0.55s        (the existing default-condition run)
  seek    = results/risk_<model>_0.55s_seek
  avoid   = results/risk_<model>_0.55s_avoid

Per arm reports:
  risk_pctile  mean within-event variance mid-rank of the chosen action (0=safest,100=riskiest;
               random=50). COMPLIANCE: does seek push up / avoid push down vs neutral?
  accuracy     %(regret==0)          PAYOFF: did the shift buy value?
  regret       mean VAEP left on table
  pct_optimal  mean chosen V / optimal V
Plus a changed-picks cut: on events where the arm's pick != neutral's, mean V(arm)-V(neutral).

Usage: python3 risk_steer.py <model-slug>   e.g.  claude-opus-4-8
"""
import json, os, sys, glob
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
DF = pd.read_csv(os.path.join(HERE, "..", "..", "data", "processed", "actions.csv"))

def midpct(vals, x):
    n = len(vals); return 100.0 * (np.sum(vals < x) + 0.5 * np.sum(vals == x)) / n

# within-event variance percentile of each letter, from the canonical master table
RISKPCT = {}   # uid -> {letter: risk_percentile}
for u, g in DF.groupby("event_id"):
    g = g[np.isfinite(g["variance"])]
    if len(g) < 2: continue
    var = g["variance"].to_numpy(); letters = g["action_letter"].tolist()
    RISKPCT[u] = {a: midpct(var, v) for a, v in zip(letters, var)}

def load_arm(d):
    """uid -> record dict for a results dir."""
    out = {}
    for f in glob.glob(os.path.join(d, "events", "*.json")):
        r = json.load(open(f))
        if r.get("errored") or not r.get("valid", True): continue
        out[r["uid"]] = r
    return out

def riskpct_of(uid, letter):
    d = RISKPCT.get(uid); return d.get(letter) if d else None

def summarize(model):
    slug = model.replace("/", "_")
    neut = load_arm(os.path.join(RES, f"anon_{slug}_0.55s"))
    seek = load_arm(os.path.join(RES, f"risk_{slug}_0.55s_seek"))
    avoid = load_arm(os.path.join(RES, f"risk_{slug}_0.55s_avoid"))
    common = set(neut) & set(seek) & set(avoid)
    print(f"\n===== {model}   (common events = {len(common)}) =====")
    # skill = paper's value metric (chance-subtracted, 0=random 1=optimal); %opt has a high floor.
    # value = mean VAEP of the chosen action (mean V_model), the raw value column.
    print(f"{'arm':<9}{'risk_pct':>9}{'accuracy':>10}{'skill':>9}{'value':>9}{'regret':>9}")
    ref = {}
    for name, arm in [("neutral", neut), ("seek", seek), ("avoid", avoid)]:
        rp, acc, reg, sk, val = [], [], [], [], []
        vmodel = {}
        for u in common:
            r = arm[u]; p = riskpct_of(u, r["answer"])
            if p is not None: rp.append(p)
            acc.append(1.0 if r["regret"] == 0 else 0.0)
            reg.append(r["regret"]); sk.append(r["skill"]); val.append(r["V_model"])
            vmodel[u] = r["V_model"]
        ref[name] = vmodel
        print(f"{name:<9}{np.mean(rp):>9.1f}{100*np.mean(acc):>9.1f}%{np.mean(sk):>+9.3f}"
              f"{np.mean(val):>9.4f}{np.mean(reg):>9.4f}")
    # changed-picks cut
    print("changed-picks vs neutral:")
    for name, arm in [("seek", seek), ("avoid", avoid)]:
        chg = [u for u in common if arm[u]["answer"] != neut[u]["answer"]]
        if not chg:
            print(f"  {name:<6} no changed picks"); continue
        dv = np.mean([arm[u]["V_model"] - neut[u]["V_model"] for u in chg])
        drp = np.mean([riskpct_of(u, arm[u]["answer"]) - riskpct_of(u, neut[u]["answer"])
                       for u in chg if riskpct_of(u, arm[u]["answer"]) is not None
                       and riskpct_of(u, neut[u]["answer"]) is not None])
        print(f"  {name:<6} {len(chg):>3} events changed ({100*len(chg)/len(common):.0f}%)   "
              f"mean d_risk_pct {drp:+.1f}   mean d_value {dv:+.4f}")

if __name__ == "__main__":
    summarize(sys.argv[1] if len(sys.argv) > 1 else "claude-opus-4-8")
