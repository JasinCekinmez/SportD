"""Mean within-event risk percentile of each model's chosen action, pooled men+women.
Risk percentile = midpct of chosen action's variance among the event's candidate variances
(0=safest, 100=riskiest, random=50). Prefetches evicted result JSONs first. Writes analysis/risk_pctile.json."""
import os, glob, json, csv, concurrent.futures as cf
import numpy as np
from _paths import EVAL, FIG  # noqa: E402  (puts eval/ on sys.path, chdir to eval/)

M6=['gpt-4o','gpt-5.6-sol','gemini-2.5-flash','gemini-3.5-flash','claude-haiku-4-5','claude-opus-4-8']

# ---- prefetch evicted result files ----
allf=[]
for tag in ('anon','women_anon'):
    for m in M6: allf+=glob.glob(f'results/{tag}_{m}_0.55s/events/*.json')
def cloud(p):
    try: s=os.stat(p); return s.st_size>0 and s.st_blocks==0
    except OSError: return False
todo=[p for p in allf if cloud(p)]
print("prefetch",len(todo),"evicted", flush=True)
def pull(p):
    try:
        with open(p,'rb') as f: f.read(1)
    except OSError: pass
with cf.ThreadPoolExecutor(max_workers=48) as ex: list(ex.map(pull,todo))
print("prefetch done, still-cloud", sum(cloud(p) for p in allf), flush=True)

# ---- within-event variance percentile per action ----
def midpct(vals,x):
    n=len(vals); return 100.0*(np.sum(vals<x)+0.5*np.sum(vals==x))/n
def build_riskpct(actions_csv):
    rows={}
    for r in csv.DictReader(open(actions_csv)):
        try: v=float(r['variance'])
        except: continue
        if not np.isfinite(v): continue
        rows.setdefault(r['event_id'],[]).append((r['action_letter'],v))
    RP={}
    for u,lst in rows.items():
        vs=np.array([v for _,v in lst])
        if len(vs)<2: continue
        RP[u]={a:midpct(vs,v) for a,v in lst}
    return RP
RP={}
RP.update(build_riskpct('../data/processed/actions.csv'))
RP.update(build_riskpct('../data/processed/actions_women.csv'))
print("events with variance table:",len(RP), flush=True)

def answers(tag,m):
    out={}
    for p in glob.glob(f'results/{tag}_{m}_0.55s/events/*.json'):
        r=json.load(open(p))
        if not r.get('errored'): out[r['uid']]=r['answer']
    return out

print("\nmodel                    n     mean_risk_pctile", flush=True)
res={}
for m in M6:
    a={}; a.update(answers('anon',m)); a.update(answers('women_anon',m))
    ps=[RP[u][ans] for u,ans in a.items() if u in RP and ans in RP[u]]
    res[m]=(len(ps), float(np.mean(ps)))
    print(f"{m:<22}{len(ps):>6}{np.mean(ps):>14.1f}", flush=True)

import json as J
J.dump(res, open('analysis/risk_pctile.json','w'))
print("\nwrote analysis/risk_pctile.json", flush=True)
