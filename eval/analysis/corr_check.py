"""Preliminary: the likelihood-vs-value correlation contrast.
Truth:  within each event, corr(true p_succ, true EV) over its actions -> mean across events.
Model:  within each event, corr(model q1_prob, model q3_ev) over its actions -> mean.
Paper claim: truth rho ~ -0.08 (safer worth less); every VLM rho ~ +0.30..+0.52.
Shows per-event-mean Spearman (paper), per-event-mean Pearson, and pooled Spearman."""
import os, json, csv, collections
import numpy as np
from scipy.stats import spearmanr, pearsonr
from _paths import EVAL, FIG  # noqa: E402  (puts eval/ on sys.path, chdir to eval/)

MODELS = ["gpt-5.6-sol", "gemini-3.5-flash", "claude-opus-4-8", "gemini-3.1-pro-preview"]

def truth_tables(csvf):
    P = collections.defaultdict(dict); E = collections.defaultdict(dict)
    for r in csv.DictReader(open(csvf)):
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

def per_event_mean(pairs, method):
    """pairs: list of (xs, ys). Return mean per-event corr (>=3 pts, finite)."""
    rs = []
    for xs, ys in pairs:
        if len(xs) < 3: continue
        r = (spearmanr if method == "spearman" else pearsonr)(xs, ys)[0]
        if r == r: rs.append(r)
    return np.mean(rs), len(rs)

def pooled(pairs, method):
    X, Y = [], []
    for xs, ys in pairs:
        X += list(xs); Y += list(ys)
    return (spearmanr if method == "spearman" else pearsonr)(X, Y)[0]

# ---- truth pairs (over all events) ----
truth_pairs = []
for u in TRUE_P:
    acts = [a for a in TRUE_P[u] if a in TRUE_E[u]]
    if len(acts) < 3: continue
    truth_pairs.append(([TRUE_P[u][a] for a in acts], [TRUE_E[u][a] for a in acts]))
tm_s, n = per_event_mean(truth_pairs, "spearman")
tm_p, _ = per_event_mean(truth_pairs, "pearson")
tp_s = pooled(truth_pairs, "spearman")
print("VALUE MODEL (ground truth): corr( p_succ , EV )")
print(f"  per-event mean Spearman = {tm_s:+.3f}   per-event mean Pearson = {tm_p:+.3f}"
      f"   pooled Spearman = {tp_s:+.3f}   (events={n})\n")

print("MODEL BELIEFS: corr( q1_prob , q3_ev )   [positive = conflating likelihood with value]")
print(f"  {'model':<24}{'mean Spearman':>14}{'mean Pearson':>14}{'pooled Spr':>12}{'n_ev':>7}")
for m in MODELS:
    pairs = []
    for path in (f"responses/responses_{m}.json", f"responses/responses_women_{m}.json"):
        if not os.path.exists(path): continue
        for u, e in json.load(open(path)).items():
            try:
                pr = to_dict(e["q1_prob"], "prob"); ev = to_dict(e["q3_ev"], "ev")
            except: continue
            acts = [a for a in pr if a in ev]
            if len(acts) < 3: continue
            pairs.append(([pr[a] for a in acts], [ev[a] for a in acts]))
    ms, k = per_event_mean(pairs, "spearman")
    mp, _ = per_event_mean(pairs, "pearson")
    ps = pooled(pairs, "spearman")
    print(f"  {m:<24}{ms:>+14.3f}{mp:>+14.3f}{ps:>+12.3f}{k:>7}")
