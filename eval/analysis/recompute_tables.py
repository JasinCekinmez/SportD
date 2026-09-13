"""Recompute the paper's headline tables on the canonical 1421 set, from keys + results only
(no load_events, so no media/iCloud dependency).
Emits: tab:main (pooled), tab:women (per-tournament), tab:risk, tab:lean-tier."""
import os, csv, glob, json, collections
import numpy as np
from _paths import EVAL, FIG  # noqa: E402  (puts eval/ on sys.path, chdir to eval/)
import metrics as M

MODELS = [("GPT 5.6 Sol","gpt-5.6-sol"), ("Gemini 3.5 Flash","gemini-3.5-flash"),
          ("Claude Opus 4.8","claude-opus-4-8"),
          ("Qwen3-VL-8B","qwen3-vl-8b"),
          ("Llama-4-Maverick","openrouter_meta-llama_llama-4-maverick")]

def load_gt(f):
    return {r["uid"]: r for r in csv.DictReader(open(f))}
def load_ev(f):
    E = collections.defaultdict(dict)
    for r in csv.DictReader(open(f)): E[r["uid"]][r["action"]] = float(r["ev"])
    return E
def load_pv(f):  # p_succ + variance per action, from the master action table
    P = collections.defaultdict(dict); V = collections.defaultdict(dict)
    for r in csv.DictReader(open(f)):
        try: P[r["event_id"]][r["action_letter"]] = float(r["p_succ"]); V[r["event_id"]][r["action_letter"]] = float(r["variance"])
        except: pass
    return P, V
GT = {"men": load_gt("ground_truth.csv"), "women": load_gt("women_ground_truth.csv")}
EV = {"men": load_ev("options.csv"), "women": load_ev("women_options.csv")}
PS, VAR = {}, {}
for t, f in [("men","../data/processed/actions.csv"), ("women","../data/processed/actions_women.csv")]:
    PS[t], VAR[t] = load_pv(f)

def midpct(vals, x):
    n = len(vals); return 100.0*(np.sum(vals < x) + 0.5*np.sum(vals == x))/n

def answers(slug, tour):
    tag = "anon" if tour == "men" else "women_anon"
    out = {}
    for p in glob.glob(f"results/{tag}_{slug}_0.55s/events/*.json"):
        r = json.load(open(p))
        if not r.get("errored") and r["uid"] in GT[tour]: out[r["uid"]] = r["answer"]
    return out

def scores(pick, tour):
    """pick: uid->answer. Returns per-event score dicts over the GT/EV set."""
    out = []
    for u, g in GT[tour].items():
        if u not in EV[tour]: continue
        a = pick.get(u)
        if a is None: continue
        out.append(M.score_event(a, g, EV[tour][u]))
    return out

def agg(sc):
    if not sc: return None
    def rp(s): return s["rank"]/(s["n_options"]-1) if s["n_options"] > 1 else 0.0
    return dict(acc=np.mean([s["correct"] for s in sc]),
                t20=np.mean([rp(s) <= 0.20 for s in sc]),
                t30=np.mean([rp(s) <= 0.30 for s in sc]),
                skill=np.mean([s["skill"] for s in sc]),
                regret=np.mean([s["regret"] for s in sc]))

def pooled(pick_by_tour):
    sc = scores(pick_by_tour["men"], "men") + scores(pick_by_tour["women"], "women")
    return agg(sc)

# ---- pickers ----
def astar_pick(t): return {u: g["astar_letter"] for u, g in GT[t].items()}
def human_pick(t): return {u: g["human_letter"] for u, g in GT[t].items()}
model_ans = {slug: {t: answers(slug, t) for t in ("men","women")} for _, slug in MODELS}

print("===== tab:main (pooled men+women) =====")
print(f"{'strategy':<18}{'acc':>7}{'t20':>7}{'t30':>7}{'skill':>8}{'regret':>9}")
def row_main(name, pbt):
    a = pooled(pbt)
    print(f"{name:<18}{100*a['acc']:>6.1f}%{100*a['t20']:>6.1f}%{100*a['t30']:>6.1f}%{a['skill']:>8.3f}{a['regret']:>9.4f}")
    return a
row_main("real player", {t: human_pick(t) for t in ("men","women")})
for name, slug in MODELS:
    row_main(name, model_ans[slug])

print("\n===== tab:women (per tournament: acc | skill | regret) =====")
print(f"{'strategy':<18}{'M-acc':>7}{'W-acc':>7}{'M-skill':>9}{'W-skill':>9}{'M-reg':>8}{'W-reg':>8}")
def row_women(name, pbt):
    m = agg(scores(pbt['men'],'men')); w = agg(scores(pbt['women'],'women'))
    print(f"{name:<18}{100*m['acc']:>6.1f}%{100*w['acc']:>6.1f}%{m['skill']:>9.3f}{w['skill']:>9.3f}{m['regret']:>8.4f}{w['regret']:>8.4f}")
row_women("real player", {t: human_pick(t) for t in ("men","women")})
for name, slug in MODELS:
    row_women(name, model_ans[slug])

print("\n===== tab:risk (p_succ | mean value | risk pctile) pooled =====")
def risk_row(name, pbt):
    ps, mv, rk = [], [], []
    for t in ("men","women"):
        for u, a in pbt[t].items():
            if u not in EV[t]: continue
            if a in PS[t].get(u, {}): ps.append(PS[t][u][a])
            if a in EV[t][u]: mv.append(EV[t][u][a])
            vd = VAR[t].get(u)
            if vd and a in vd:
                vs = np.array(list(vd.values())); rk.append(midpct(vs, vd[a]))
    print(f"{name:<18}{np.mean(ps):>7.3f}{np.mean(mv):>12.3f}{np.mean(rk):>16.0f}")
print(f"{'action':<18}{'p_succ':>7}{'mean value':>12}{'risk pctile':>16}")
risk_row("a*", {t: astar_pick(t) for t in ("men","women")})
risk_row("real player", {t: human_pick(t) for t in ("men","women")})
for name, slug in MODELS:
    risk_row(name, model_ans[slug])

print("\n===== tab:lean-tier (match-human rate by stratum, pooled) =====")
STRATA = [("low","low_vaep"), ("medium","medium_vaep"), ("high","high_vaep")]
print(f"{'model':<18}{'low':>8}{'medium':>8}{'high':>8}")
for name, slug in MODELS:
    cells = []
    for _, sname in STRATA:
        num = den = 0
        for t in ("men","women"):
            for u, g in GT[t].items():
                if g["stratum"] != sname: continue
                a = model_ans[slug][t].get(u)
                if a is None: continue
                den += 1; num += (a == g["human_letter"])
        cells.append(100*num/den if den else float("nan"))
    print(f"{name:<18}{cells[0]:>7.1f}%{cells[1]:>7.1f}%{cells[2]:>7.1f}%")
