"""Appendix-C robustness, reported with the RISK-PERCENTILE metric (tab:risk).

Risk percentile = within-event mid-rank of the chosen action's variance (0=safest, 100=riskiest);
random = 50 by construction. a* sits high (~76), the player at 60, the VLMs near the middle.

Check 1  high-margin restriction: keep events where a* beats 2nd-best by >= k.sigma0, recompute.
Check 2  value-model noise: perturb each action's outcome sd by N(0, scale.sigma0) (the analog of
         C perturbing ev by scale.sigma_a), square back to variance, recompute the risk percentile.
         sigma0 = median action outcome sd. B iterations.
"""
import numpy as np, pandas as pd, os, csv
HERE=os.path.dirname(os.path.abspath(__file__))
DF=pd.read_csv(os.path.join(HERE,"..","..","data","processed","actions.csv"))
hl={}
for fn in ["ground_truth.csv","women_ground_truth.csv"]:
    for r in csv.DictReader(open(os.path.join(HERE,"..",fn))): hl[r["uid"]]=r.get("human_letter","")
ROWS=[("a*","astar"),("real player","human"),("GPT","gpt"),("Gemini","gemini"),
      ("Claude","claude"),("Qwen","qwen"),("Llama","llama")]
def midpct(vals,x):
    n=len(vals); return (np.sum(vals<x)+0.5*np.sum(vals==x))/n

EV=[]
for u,g in DF.groupby("event_id",sort=False):
    g=g[np.isfinite(g["variance"])&np.isfinite(g["ev"])]
    if len(g)<2: continue
    ev=g["ev"].to_numpy(); var=g["variance"].to_numpy(); letters=g["action_letter"].tolist()
    ch={}
    for name,key in ROWS:
        if key=="astar": ch[name]=int(np.argmax(ev))
        elif key=="human":
            c=hl.get(u,""); ch[name]=letters.index(c) if c in letters else -1
        else:
            sel=g[f"chosen_{key}"].to_numpy().astype(bool); ch[name]=int(np.argmax(sel)) if sel.sum()==1 else -1
    EV.append(dict(ev=ev,var=var,ch=ch,n=len(g)))
sigma0=float(np.median(np.concatenate([np.sqrt(e["var"]) for e in EV])))
print(f"events={len(EV)}   sigma0={sigma0:.4f}\n")

def risk_pctiles(evs, var_key="var", rng=None, scale=0.0):
    acc={name:[] for name,_ in ROWS}; rnd=[]
    for e in evs:
        if scale>0:
            sd=np.sqrt(e["var"])+rng.standard_normal(len(e["var"]))*scale*sigma0
            var=np.clip(sd,0,None)**2
        else:
            var=e["var"]
        for name,_ in ROWS:
            i=e["ch"][name]
            if i>=0: acc[name].append(midpct(var,var[i]))
        rnd.append(np.mean([midpct(var,v) for v in var]))
    return {name:np.mean(acc[name])*100 for name,_ in ROWS}, np.mean(rnd)*100

def show(title, res, rnd, n):
    print(title + f"   (n={n})")
    for name,_ in ROWS: print(f"  {name:<13}{res[name]:>6.0f}")
    print(f"  {'random':<13}{rnd:>6.0f}\n")

# baseline
r,rn=risk_pctiles(EV); show("=== baseline risk percentile ===", r, rn, len(EV))

# Check 1: high margin
def margin_sd(e):
    s=np.sort(e["ev"])[::-1]; return (s[0]-s[1])/sigma0 if len(s)>1 else np.inf
for k in (1,2):
    sub=[e for e in EV if margin_sd(e)>=k]
    r,rn=risk_pctiles(sub); show(f"=== Check 1: a* margin >= {k}*sigma0 ===", r, rn, len(sub))

# Check 2: risk-estimate noise
rng=np.random.default_rng(0); B=300
print("=== Check 2: outcome-sd noise (sd += N(0, scale*sigma0), risk pctile recomputed, B=300) ===")
print(f"  {'scale':<9}" + "".join(f"{n[:9]:>8}" for n,_ in ROWS) + f"{'random':>8}")
for scale in (0.0,0.5,1.0,2.0):
    reps=1 if scale==0 else B
    agg={name:[] for name,_ in ROWS}; rnda=[]
    for _ in range(reps):
        r,rn=risk_pctiles(EV, rng=rng, scale=scale); rnda.append(rn)
        for name,_ in ROWS: agg[name].append(r[name])
    cells="".join(f"{np.mean(agg[name]):>8.0f}" for name,_ in ROWS)
    print(f"  {('none' if scale==0 else str(scale)+'x sd'):<9}{cells}{np.mean(rnda):>8.0f}")
