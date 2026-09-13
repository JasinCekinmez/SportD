"""Regenerate paper/belief_analysis/belief.pdf fully from local data.
Panel (a): success-probability vs expected-value recall at the top 33% cutoff.
Panel (b): per-event-mean Spearman rho(prob, EV) per model vs the value model (unchanged).
Truth from actions.csv (p_succ, ev); model from responses q1_prob/q3_ev. Pooled men+women."""
import os, json, csv, math, collections
import numpy as np
from scipy.stats import spearmanr
from _paths import EVAL, FIG  # noqa: E402  (puts eval/ on sys.path, chdir to eval/)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["gemini-3.5-flash", "gpt-5.6-sol", "claude-opus-4-8"]
OPEN = ["qwen3-vl-8b", "openrouter_meta-llama_llama-4-maverick"]
ALL5 = MODELS + OPEN
mcol = {"gemini-3.5-flash":"#3B75AF","gpt-5.6-sol":"#4C9DA4","claude-opus-4-8":"#8172B3",
        "qwen3-vl-8b":"#C44E52","openrouter_meta-llama_llama-4-maverick":"#55A868"}
SHORT = {"gemini-3.5-flash":"Gemini-3.5","gpt-5.6-sol":"GPT-5.6","claude-opus-4-8":"Claude-4.8",
         "qwen3-vl-8b":"Qwen3-VL-8B","openrouter_meta-llama_llama-4-maverick":"Llama-4-Mav."}

def tt(csvf):
    P=collections.defaultdict(dict); E=collections.defaultdict(dict)
    for r in csv.DictReader(open(csvf)):
        try: p=float(r["p_succ"]); e=float(r["ev"])
        except: continue
        P[r["event_id"]][r["action_letter"]]=p; E[r["event_id"]][r["action_letter"]]=e
    return P,E
Pm,Em=tt("../data/processed/actions.csv"); Pw,Ew=tt("../data/processed/actions_women.csv")
TP={**Pm,**Pw}; TE={**Em,**Ew}
def to_d(lst,key):
    o={}
    for d in lst:
        try:o[d["action"]]=float(d[key])
        except:pass
    return o
def load(m):
    out={}
    for path in (f"responses/responses_{m}.json", f"responses/responses_women_{m}.json"):
        if os.path.exists(path):
            for u,e in json.load(open(path)).items():
                try: out[u]=(to_d(e["q1_prob"],"prob"), to_d(e["q3_ev"],"ev"))
                except: pass
    return out
RESP={m:load(m) for m in ALL5}

def recall33(resp, truth, use_ev):
    hits=[]; ch=[]
    for u,(pr,ev) in resp.items():
        if u not in truth: continue
        model=ev if use_ev else pr
        common=[a for a in model if a in truth[u]]; n=len(common)
        if n<2: continue
        k=max(1, math.ceil(0.3333*n))
        best=max(common, key=lambda a: truth[u][a])
        top=sorted(common, key=lambda a: model[a], reverse=True)[:k]
        hits.append(1.0 if best in top else 0.0); ch.append(k/n)
    return np.mean(hits), np.mean(ch)
def rho_model(resp):
    rs=[]
    for u,(pr,ev) in resp.items():
        acts=[a for a in pr if a in ev]
        if len(acts)<3: continue
        r=spearmanr([pr[a] for a in acts],[ev[a] for a in acts])[0]
        if r==r: rs.append(r)
    return np.mean(rs)
def rho_truth():
    rs=[]
    for u in TP:
        acts=[a for a in TP[u] if a in TE[u]]
        if len(acts)<3: continue
        r=spearmanr([TP[u][a] for a in acts],[TE[u][a] for a in acts])[0]
        if r==r: rs.append(r)
    return np.mean(rs)

prob=[recall33(RESP[m],TP,False)[0] for m in ALL5]
chance=np.mean([recall33(RESP[m],TP,False)[1] for m in ALL5])
evr=[recall33(RESP[m],TE,True)[0] for m in ALL5]
rho=[rho_model(RESP[m]) for m in ALL5]
truth_rho=rho_truth()
print("prob", [f"{p:.0%}" for p in prob])
print("ev  ", [f"{e:.0%}" for e in evr], "chance", f"{chance:.0%}")
print("rho ", [f"{r:+.2f}" for r in rho], "truth", f"{truth_rho:+.3f}")

plt.rcParams.update({"font.size":9,"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
    "axes.grid":False,"figure.dpi":150,"savefig.bbox":"tight"})
fig,ax=plt.subplots(1,2,figsize=(9.2,3.0))
xs=np.arange(len(ALL5)); w=0.36
b1=ax[0].bar(xs-w/2,prob,w,color="#3B75AF",label="success probability",zorder=3)
b2=ax[0].bar(xs+w/2,evr,w,color="#B0413E",label="expected value",zorder=3)
for bars in (b1,b2):
    for m,bar in zip(ALL5,bars):
        if m in OPEN: bar.set_hatch("//"); bar.set_edgecolor("white")
ax[0].axhline(chance,color="#888888",ls=":",lw=1.4,label=f"chance ({chance:.0%})")
ax[0].set_xticks(xs); ax[0].set_xticklabels([SHORT[m] for m in ALL5],fontsize=7,rotation=18,ha='right')
ax[0].set_ylabel("recall of the best action (top 33%)"); ax[0].set_ylim(0,1.0)
ax[0].yaxis.set_major_formatter(lambda v,_:f"{v:.0%}")
ax[0].legend(fontsize=7,loc="upper right"); ax[0].set_title("(a) success-probability vs value recall",fontsize=8.5)
rb=ax[1].bar(xs,rho,0.6,color=[mcol[m] for m in ALL5],zorder=3)
for m,bar in zip(ALL5,rb):
    if m in OPEN: bar.set_hatch("//"); bar.set_edgecolor("white")
ax[1].axhline(truth_rho,color="#333333",ls="--",lw=1.6,label=f"value model ($\\rho$={truth_rho:+.2f})")
ax[1].axhline(0,color="#999999",lw=0.8)
ax[1].set_xticks(xs); ax[1].set_xticklabels([SHORT[m] for m in ALL5],fontsize=7,rotation=18,ha='right')
ax[1].set_ylabel(r"$\rho$(prob, expected value)"); ax[1].set_ylim(-0.2,0.6)
ax[1].legend(fontsize=7,loc="upper right"); ax[1].set_title("(b) every model inverts the true prob-value trade-off",fontsize=8.5)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "belief.pdf")); plt.close()
print("wrote figures/belief.pdf")
