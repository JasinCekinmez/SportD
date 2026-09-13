"""Appendix-C-style robustness for the NEW risk-aversion result (within-event percentiles).

New result: each strategy's chosen action sits higher on the value percentile than on the
variance percentile (they reach for value but decline the variance that comes with it);
random = 0.5 on both by construction, so the signal is  gap = value_pctile - variance_pctile.

Check 1  high-margin restriction: keep events where a* beats 2nd-best by >= k.sigma0, recompute.
Check 2  value-model noise: ev += N(0, scale.sigma_a) per action, recompute the value percentile
         (variance is the fixed risk axis), B iters. sigma_a = sqrt(var_a); sigma0 = median sigma_a.

Percentiles use the mid-rank convention (#less + 0.5*#equal)/n, so random averages exactly 0.5.
"""
import numpy as np, pandas as pd, os, csv
HERE=os.path.dirname(os.path.abspath(__file__))
DF=pd.read_csv(os.path.join(HERE,"..","..","data","processed","actions.csv"))
hl={}
for fn in ["ground_truth.csv","women_ground_truth.csv"]:
    for r in csv.DictReader(open(os.path.join(HERE,"..",fn))): hl[r["uid"]]=r.get("human_letter","")
STR=[("real player","human"),("GPT","gpt"),("Gemini","gemini"),("Claude","claude"),("Qwen","qwen"),("Llama","llama")]

def midpct(vals,x):
    n=len(vals); return (np.sum(vals<x)+0.5*np.sum(vals==x))/n

# pack events
EV=[]
for u,g in DF.groupby("event_id",sort=False):
    g=g[np.isfinite(g["variance"])&np.isfinite(g["ev"])]
    if len(g)<2: continue
    ev=g["ev"].to_numpy(); var=g["variance"].to_numpy(); letters=g["action_letter"].tolist()
    chosen={}
    for name,key in STR:
        if key=="human":
            c=hl.get(u,""); chosen[name]= letters.index(c) if c in letters else -1
        else:
            sel=g[f"chosen_{key}"].to_numpy().astype(bool); chosen[name]= int(np.argmax(sel)) if sel.sum()==1 else -1
    EV.append(dict(ev=ev,var=var,ch=chosen,n=len(g)))
sigma0=float(np.median(np.concatenate([np.sqrt(e["var"]) for e in EV])))
print(f"events={len(EV)}   sigma0 (median action sd)={sigma0:.4f}\n")

def gaps(evs, perturb_scale=0.0, rng=None):
    """mean variance_pctile, value_pctile, gap per strategy over evs (optionally ev-perturbed)."""
    acc={name:{"var":[],"val":[]} for name,_ in STR}
    for e in evs:
        ev=e["ev"]; var=e["var"]
        ev_use = ev if perturb_scale==0 else ev + rng.standard_normal(len(ev))*perturb_scale*np.sqrt(var)
        for name,_ in STR:
            i=e["ch"][name]
            if i<0: continue
            acc[name]["var"].append(midpct(var,var[i]))
            acc[name]["val"].append(midpct(ev_use,ev_use[i]))
    out={}
    for name,_ in STR:
        v=np.mean(acc[name]["var"]); e2=np.mean(acc[name]["val"]); out[name]=(v,e2,e2-v)
    return out

# ---- baseline ----
def show(title, res, n):
    print(title)
    print(f"  {'strategy':<13}{'var pctile':>11}{'val pctile':>11}{'gap(val-var)':>14}")
    for name,_ in STR:
        v,e,g=res[name]; print(f"  {name:<13}{v:>11.2f}{e:>11.2f}{g:>+14.2f}")
    print(f"  {'RANDOM':<13}{0.5:>11.2f}{0.5:>11.2f}{0.0:>+14.2f}   (by construction)   n={n}\n")

show("=== baseline (no perturbation) ===", gaps(EV), len(EV))

# ---- Check 1: high-margin restriction ----
def margin_sd(e):
    s=np.sort(e["ev"])[::-1]; return (s[0]-s[1])/sigma0 if len(s)>1 else np.inf
for k in (1,2):
    sub=[e for e in EV if margin_sd(e)>=k]
    show(f"=== Check 1: high-margin  (a* margin >= {k}*sigma0) ===", gaps(sub), len(sub))

# ---- Check 2: value-model noise ----
rng=np.random.default_rng(0); B=400
print("=== Check 2: value-model noise (ev += N(0, scale*sigma_a), value pctile recomputed, B=400) ===")
print(f"  {'scale':<8}" + "".join(f"{n[:9]:>11}" for n,_ in STR) + "   (gap = val pctile - var pctile)")
for scale in (0.0,0.5,1.0,2.0):
    accum={name:[] for name,_ in STR}
    reps = 1 if scale==0 else B
    for _ in range(reps):
        r=gaps(EV, scale, rng)
        for name,_ in STR: accum[name].append(r[name][2])
    cells="".join(f"{np.mean(accum[name]):>+11.2f}" for name,_ in STR)
    print(f"  {('none' if scale==0 else str(scale)+'x sd'):<8}{cells}")
print("  RANDOM gap stays 0.00 at every scale (0.5 vs 0.5).")
