"""Moving-X% recall curves for the belief section: success-probability recall and
expected-value recall as the top-X% cutoff sweeps, for the frontier models, vs chance.
Truth from actions.csv (p_succ, ev); model scores from responses q1_prob / q3_ev.
Pooled men+women. Writes eval/figures/belief_sweep.pdf."""
import os, json, csv, math, collections
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _paths import EVAL, FIG  # noqa: E402
HERE = EVAL
OUT = os.path.join(FIG, "belief_sweep.pdf")
plt.rcParams.update({"font.size":9,"font.family":"sans-serif",
    "font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":False,"figure.dpi":150,"savefig.bbox":"tight"})

MODELS = ["gpt-5.6-sol", "gemini-3.5-flash", "claude-opus-4-8"]
COL = {"gemini-3.5-flash":"#3B75AF","gpt-5.6-sol":"#4C9DA4","claude-opus-4-8":"#8172B3"}
SHORT = {"gemini-3.5-flash":"Gemini-3.5","gpt-5.6-sol":"GPT-5.6","claude-opus-4-8":"Claude-4.8"}

def tt(csvf):
    P = collections.defaultdict(dict); E = collections.defaultdict(dict)
    for r in csv.DictReader(open(csvf)):
        try: p=float(r["p_succ"]); e=float(r["ev"])
        except: continue
        P[r["event_id"]][r["action_letter"]]=p; E[r["event_id"]][r["action_letter"]]=e
    return P,E
Pm,Em=tt(os.path.join(HERE,"../data/processed/actions.csv"))
Pw,Ew=tt(os.path.join(HERE,"../data/processed/actions_women.csv"))
TP={**Pm,**Pw}; TE={**Em,**Ew}
def to_dict(lst,key):
    o={}
    for d in lst:
        try:o[d["action"]]=float(d[key])
        except:pass
    return o
def load(m):
    out={}
    for path in (f"responses/responses_{m}.json", f"responses/responses_women_{m}.json"):
        p=os.path.join(HERE,path)
        if os.path.exists(p):
            for u,e in json.load(open(p)).items():
                try: out[u]=(to_dict(e["q1_prob"],"prob"), to_dict(e["q3_ev"],"ev"))
                except: pass
    return out

XS = np.arange(5, 100, 5)
def curve(resp, truth, use_ev):
    prob_rec = {x:[] for x in XS}; ch = {x:[] for x in XS}
    for u,(pr,ev) in resp.items():
        if u not in truth: continue
        model = ev if use_ev else pr
        common = [a for a in model if a in truth[u]]
        n=len(common)
        if n<2: continue
        best = max(common, key=lambda a: truth[u][a])
        ranked = sorted(common, key=lambda a: model[a], reverse=True)
        for x in XS:
            k = max(1, math.ceil(x/100*n))
            prob_rec[x].append(1.0 if best in ranked[:k] else 0.0)
            ch[x].append(k/n)
    y = [100*np.mean(prob_rec[x]) for x in XS]
    c = [100*np.mean(ch[x]) for x in XS]
    return y, c

RESP = {m: load(m) for m in MODELS}
fig, ax = plt.subplots(figsize=(5.6, 3.8))
prob_curves, ev_curves, chance_ref = {}, {}, None
for m in MODELS:
    yp, c = curve(RESP[m], TP, False)
    ye, _ = curve(RESP[m], TE, True)
    prob_curves[m], ev_curves[m], chance_ref = yp, ye, c
# mean across the frontier models, with the probability > value gap shaded
mean_p = np.mean([prob_curves[m] for m in MODELS], axis=0)
mean_e = np.mean([ev_curves[m] for m in MODELS], axis=0)
PROB_COL = "#3B75AF"; EV_COL = "#B0413E"
ax.fill_between(XS, mean_e, mean_p, color="#9AA0A6", alpha=0.18, zorder=1,
                label="probability $>$ value gap")
ax.plot(XS, mean_p, color=PROB_COL, lw=2.4, marker="o", ms=3.5, zorder=3, label="success probability")
ax.plot(XS, mean_e, color=EV_COL, lw=2.4, marker="s", ms=3.5, zorder=3, label="expected value")
ax.set_xlim(0,100); ax.set_ylim(10,100)
ax.set_xlabel("top-X% of the ranked action set")
ax.set_ylabel("recall of the best action")
ax.xaxis.set_major_formatter(lambda v,_:f"{v:.0f}%")
ax.yaxis.set_major_formatter(lambda v,_:f"{v:.0f}%")
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(OUT); plt.close()
print("wrote", OUT)
