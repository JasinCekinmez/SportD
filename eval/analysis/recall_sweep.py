"""Preliminary: how do belief recall@k numbers move under different k schemes?
Success-probability recall  = argmax(true p_succ) in model's top-k by predicted prob (q1_prob)
Expected-value recall       = argmax(true EV)     in model's top-k by predicted EV   (q3_ev)
Truth from actions.csv (p_succ, ev per action_letter); model scores from responses_*.json.
Pooled men+women. Terminal only."""
import os, json, csv, math, collections
import numpy as np
from _paths import EVAL, FIG  # noqa: E402  (puts eval/ on sys.path, chdir to eval/)

MODELS = ["gpt-5.6-sol", "gemini-3.5-flash", "claude-opus-4-8",
          "gemini-3.1-pro-preview",
          "qwen3-vl-8b", "openrouter_meta-llama_llama-4-maverick"]

def truth_tables(actions_csv):
    P = collections.defaultdict(dict); E = collections.defaultdict(dict)
    for r in csv.DictReader(open(actions_csv)):
        try: p = float(r["p_succ"]); e = float(r["ev"])
        except: continue
        P[r["event_id"]][r["action_letter"]] = p
        E[r["event_id"]][r["action_letter"]] = e
    return P, E

Pm, Em = truth_tables("../data/processed/actions.csv")
Pw, Ew = truth_tables("../data/processed/actions_women.csv")
TRUE_P = {**Pm, **Pw}; TRUE_E = {**Em, **Ew}

def to_dict(lst, key):
    out = {}
    for d in lst:
        try: out[d["action"]] = float(d[key])
        except: pass
    return out

def k_for(scheme, n):
    if scheme == "top-1": return 1
    if scheme == "top-2": return min(2, n)
    if scheme == "top-3": return min(3, n)
    if scheme == "top-25%": return max(1, math.ceil(0.25 * n))
    if scheme == "top-33%": return max(1, math.ceil(0.3333 * n))
    if scheme == "top-50%": return max(1, math.ceil(0.50 * n))

SCHEMES = ["top-1", "top-2", "top-3", "top-25%", "top-33%", "top-50%"]

def recall_and_chance(model_scores, true_scores, scheme):
    common = [a for a in model_scores if a in true_scores]
    n = len(common)
    if n < 2: return None
    k = k_for(scheme, n)
    best = max(common, key=lambda a: true_scores[a])
    topk = sorted(common, key=lambda a: model_scores[a], reverse=True)[:k]
    return (1.0 if best in topk else 0.0, k / n)

def load_resp(model):
    out = {}
    for path in (f"responses/responses_{model}.json", f"responses/responses_women_{model}.json"):
        if not os.path.exists(path): continue
        for u, e in json.load(open(path)).items():
            try: out[u] = (to_dict(e["q1_prob"], "prob"), to_dict(e["q3_ev"], "ev"))
            except: pass
    return out

print(f"{'model':<24}{'scheme':<9}{'p_recall':>9}{'ev_recall':>10}{'chance':>8}{'n_ev':>7}")
for m in MODELS:
    R = load_resp(m)
    if not R:
        print(f"{m:<24} (no responses)"); continue
    for scheme in SCHEMES:
        pr, ev, ch, nn = [], [], [], 0
        for u, (prob, evs) in R.items():
            if u not in TRUE_P: continue
            rp = recall_and_chance(prob, TRUE_P[u], scheme)
            re = recall_and_chance(evs, TRUE_E[u], scheme)
            if rp: pr.append(rp[0]); ch.append(rp[1])
            if re: ev.append(re[0])
            if rp or re: nn += 1
        print(f"{m:<24}{scheme:<9}{100*np.mean(pr):>8.1f}%{100*np.mean(ev):>9.1f}%"
              f"{100*np.mean(ch):>7.1f}%{nn:>7}")
    print()
