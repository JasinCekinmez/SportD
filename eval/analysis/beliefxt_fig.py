"""xT version of the belief recall panel (Fig.~5a): success-probability recall vs
expected-value recall, but with the EV target recomputed against Expected Threat (xT)
instead of VAEP. Blue (prob recall vs true p_succ) is invariant to the value model;
red (EV recall) is re-evaluated against the xT-optimal action.

  SPORTD_BENCH=men   python3 beliefxt_fig.py emit xt_grid.npy /tmp/belxt_men.json
  SPORTD_BENCH=women python3 beliefxt_fig.py emit xt_grid.npy /tmp/belxt_women.json
  python3 beliefxt_fig.py plot /tmp/belxt_men.json /tmp/belxt_women.json
"""
import os, sys, json
import numpy as np
import women_report as W
import xt_belief_check as X

MODELS = ["gemini-3.5-flash", "gpt-5.6-sol", "claude-opus-4-8",
          "qwen3-vl-8b", "openrouter_meta-llama_llama-4-maverick"]
OPEN = {"qwen3-vl-8b", "openrouter_meta-llama_llama-4-maverick"}
SHORT = {"gemini-3.5-flash":"Gemini-3.5","gpt-5.6-sol":"GPT-5.6","claude-opus-4-8":"Claude-4.8",
         "qwen3-vl-8b":"Qwen3-VL-8B","openrouter_meta-llama_llama-4-maverick":"Llama-4-Mav."}


def emit(gridpath, outpath):
    grid = X.load_grid(gridpath)
    OUT = X.reprice(grid)                    # {uid: {action: [_, vaep, xt]}}
    res = {}
    for m in MODELS:
        path = W.HERE / f"responses_{W._W}{m}.json"
        if not path.exists():
            res[m] = None; continue
        data = json.load(open(path))
        pr, evx, ch = [], [], []
        for u, e in data.items():
            d = OUT.get(u)
            if not d:
                continue
            try:
                prob = W.to_dict(e["q1_prob"]); ev = W.to_dict(e["q3_ev"])
            except Exception:
                continue
            acts = [a for a in ev if a in prob and a in d]
            if len(acts) < 3:
                continue
            # EV recall vs the xT-optimal action (index 2 = xT value)
            xt = {a: d[a][2] for a in acts}
            ag = W.top_agreement({a: ev[a] for a in acts}, xt)
            if ag:
                evx.append(1 if ag[3] else 0)
            # prob recall vs true p_succ (same as Fig 5a; invariant to the value model)
            tp = W.true_pv(u); tp = {a: v[0] for a, v in tp.items() if a in acts}
            ap = W.top_agreement({a: prob[a] for a in acts if a in tp}, tp)
            if ap:
                pr.append(1 if ap[3] else 0); ch.append(ap[4])
        res[m] = dict(prob_recall=pr, ev_recall_xt=evx, chance=ch)
    json.dump(res, open(outpath, "w"))
    print("wrote", outpath, "|", {m: (len(res[m]["ev_recall_xt"]) if res[m] else 0) for m in MODELS})


def plot(menf, womenf):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"font.family":"sans-serif",
        "font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
        "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
        "axes.grid":False,"figure.dpi":150,"savefig.bbox":"tight"})
    Mn = json.load(open(menf)); Wn = json.load(open(womenf))
    def pool(m, k): return np.array((Mn[m][k] if Mn[m] else []) + (Wn[m][k] if Wn[m] else []))
    prob = [pool(m, "prob_recall").mean() for m in MODELS]
    evr  = [pool(m, "ev_recall_xt").mean() for m in MODELS]
    chance = np.mean(list(pool(MODELS[0], "chance")) + list(pool(MODELS[1], "chance")))
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    xs = np.arange(len(MODELS)); w = 0.36
    b1 = ax.bar(xs-w/2, prob, w, color="#3B75AF", label="success probability", zorder=3)
    b2 = ax.bar(xs+w/2, evr,  w, color="#B0413E", label="expected value (xT)", zorder=3)
    for bars in (b1, b2):
        for m, bar in zip(MODELS, bars):
            if m in OPEN:
                bar.set_hatch("//"); bar.set_edgecolor("white")
    ax.axhline(chance, color="#888888", ls=":", lw=1.4, label=f"chance ({chance:.0%})")
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=7, rotation=18, ha="right")
    ax.set_ylabel("recall@k of the best action"); ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("success-probability vs value recall@k (xT value model)", fontsize=8.5)
    plt.tight_layout()
    out = os.path.join(W.HERE, "..", "paper", "figures", "beliefxt.pdf")
    plt.savefig(out); plt.close()
    print("wrote", os.path.relpath(out, W.HERE))
    for m, p, e in zip(MODELS, prob, evr):
        print(f"  {SHORT[m]:<14} prob {p:.0%}   ev(xT) {e:.0%}")


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("emit", "plot"):
        sys.exit(__doc__)
    if sys.argv[1] == "emit":
        emit(sys.argv[2], sys.argv[3])
    else:
        plot(sys.argv[2], sys.argv[3])
