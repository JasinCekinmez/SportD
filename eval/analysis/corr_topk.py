"""corr(prob, EV) restricted to the top-k actions per event (ranked by true EV).
Sweeps k. Correlation needs >=3 points, so small-k is degenerate -- shown with n_ev.
Truth uses (true p, true EV); model uses (q1_prob, q3_ev) over the SAME top-k action subset."""
import os, json, csv, collections, math
import numpy as np
from scipy.stats import spearmanr
from _paths import EVAL, FIG  # noqa: E402  (puts eval/ on sys.path, chdir to eval/)
MODELS = ["gpt-5.6-sol", "gemini-3.5-flash", "claude-opus-4-8", "gemini-3.1-pro-preview"]

def tt(csvf):
    P = collections.defaultdict(dict); E = collections.defaultdict(dict)
    for r in csv.DictReader(open(csvf)):
        try: p=float(r["p_succ"]); e=float(r["ev"])
        except: continue
        P[r["event_id"]][r["action_letter"]]=p; E[r["event_id"]][r["action_letter"]]=e
    return P,E
Pm,Em=tt("../data/processed/actions.csv"); Pw,Ew=tt("../data/processed/actions_women.csv")
TP={**Pm,**Pw}; TE={**Em,**Ew}
def to_dict(lst,key):
    o={}
    for d in lst:
        try:o[d["action"]]=float(d[key])
        except:pass
    return o
def kfor(scheme,n):
    return {"top-50%":max(3,math.ceil(.5*n)),"top-75%":max(3,math.ceil(.75*n)),"all":n}[scheme]
SCHEMES=["top-50%","top-75%","all"]

def subset(u,scheme):
    acts=[a for a in TE[u] if a in TP[u]]
    if len(acts)<3: return None
    k=min(kfor(scheme,len(acts)),len(acts))
    return sorted(acts,key=lambda a:TE[u][a],reverse=True)[:k]  # top-k by true EV

def meancorr(rows):  # rows: list of (xs,ys)
    rs=[spearmanr(x,y)[0] for x,y in rows if len(x)>=3]
    rs=[r for r in rs if r==r]
    return (np.mean(rs) if rs else float("nan")), len(rs)

print("TRUTH  corr(true p, true EV) over top-k-by-EV subset")
for s in SCHEMES:
    rows=[]
    for u in TP:
        sub=subset(u,s)
        if not sub: continue
        rows.append(([TP[u][a] for a in sub],[TE[u][a] for a in sub]))
    m,n=meancorr(rows); print(f"  {s:<8} rho={m:+.3f}  n={n}")
print()
print(f"MODELS  corr(q1_prob, q3_ev) over the same top-k-by-true-EV subset")
print(f"  {'model':<24}"+"".join(f"{s:>12}" for s in SCHEMES))
for mdl in MODELS:
    resp={}
    for path in (f"responses/responses_{mdl}.json",f"responses/responses_women_{mdl}.json"):
        if os.path.exists(path):
            for u,e in json.load(open(path)).items():
                try: resp[u]=(to_dict(e["q1_prob"],"prob"),to_dict(e["q3_ev"],"ev"))
                except: pass
    cells=[]
    for s in SCHEMES:
        rows=[]
        for u,(pr,ev) in resp.items():
            if u not in TE: continue
            sub=subset(u,s)
            if not sub: continue
            sub=[a for a in sub if a in pr and a in ev]
            if len(sub)<3: continue
            rows.append(([pr[a] for a in sub],[ev[a] for a in sub]))
        m,_=meancorr(rows); cells.append(f"{m:+.3f}")
    print(f"  {mdl:<24}"+"".join(f"{c:>12}" for c in cells))
