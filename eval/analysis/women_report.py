"""WOMEN analysis, mirroring analyze_beliefs.py but for the women trees and the
prob+EV belief set (no q2_value: women beliefs were run --qset beliefs).

Run with SPORTD_BENCH=women so dataset/risk point at the women caches. Produces, per
model that is complete:

  DECISION (B, "everything")   accuracy / skill / regret / recall vs baselines  (summary.json)
  BELIEF sign-flip             tau(prob, stated-EV)      high => "safe = best" in its head
  BELIEF calibration           tau(stated-EV, true-EV)   are the priors any good
  PERCEPTION                   model prob vs REAL p_succ  (recall@k, rho)   [needs risk tables]
  CHOICE-BY-PRIORS             chose own EV-best, self-regret, prob-percentile of chosen
  RISK AVERSION                share of choices with var_chosen < var_a*    [needs risk tables]
  IMAGE-ONLY (C) vs EVERYTHING (B)   action agreement + accuracy delta
  TEXT (D) vs EVERYTHING (B)         action agreement + accuracy delta

    SPORTD_BENCH=women python3 women_report.py
"""
from __future__ import annotations
import csv, glob, json, math, os
from pathlib import Path
from scipy.stats import kendalltau, spearmanr

from _paths import EVAL  # noqa: E402
HERE = Path(EVAL)
# Filename prefix for the split under analysis: "women_" for the women's benchmark files
# (women_ground_truth.csv, responses_women_*.json), "" for the men's. Callers in beliefxt_fig,
# robust_check and xt_belief_check select the split with SPORTD_BENCH.
_W = "women_" if os.environ.get("SPORTD_BENCH", "men") == "women" else ""
OPTIONS = HERE / "women_options.csv"
GT = HERE / "women_ground_truth.csv"

CLAUDE_OPENAI = ["claude-haiku-4-5", "claude-opus-4-8", "gpt-4o", "gpt-5.6-sol"]
CORE = ["claude-opus-4-8", "gpt-5.6-sol"]   # models with C/D done in the claude+openai families

import risk as riskmod
from dataset import load_events, nfc


# --- women option tables: reuse risk._opt_table but strip the cache-side " Women's" ----
def wteam(t: str) -> str:
    return nfc(t).replace("Women's", "").replace("Women", "").replace(" ", "").strip()


_OPT = None
def opt_tables():
    global _OPT
    if _OPT is not None:
        return _OPT
    import pickle
    by_game = {}
    for e in load_events():
        by_game.setdefault(e.game, []).append(e)
    f2f = riskmod._folder_to_file()
    OPT = {}
    for g, evs in by_game.items():
        fp = f2f.get(g)
        if not fp:
            continue
        with open(fp, "rb") as fh:
            c = pickle.load(fh)
        idx = {(r["minute"], r["second"], wteam(r["team"]), nfc(r["player"]).replace(" ", "")): r
               for r in c["recs"]}
        for e in evs:
            # temporarily normalise the event team the same way (strip nothing; stems have no suffix)
            key = (e.mmss[0], e.mmss[1], wteam(e.team), nfc(e.player).replace(" ", ""))
            rec = idx.get(key)
            if rec is None:
                continue
            t = _opt_from_rec(e, rec)
            if t:
                OPT[e.uid] = t
    _OPT = OPT
    return OPT


def _opt_from_rec(e, rec):
    """risk._opt_table with the record already resolved (join done by caller)."""
    res = rec["res"]
    options, receivers = res["options"], res["receivers"]
    if len(options) != len(receivers) + 1:
        return None
    tm = e.teammates()
    flip = riskmod.needs_mirror(tm, receivers)
    out = {}
    for i, o in enumerate(options):
        if o["type"] == "shot":
            out["SHOOT"] = o
        else:
            lt, _ = riskmod.snap(tm, *(riskmod.mirror(receivers[i]) if flip else tuple(receivers[i])))
            out.setdefault(lt, o)
    out["_astar"], out["_human"] = res["a_star"], res["human"]
    return out


def true_var(uid, action):
    t = opt_tables().get(uid)
    if not t or action not in t:
        return None
    r = riskmod.risk(t[action])
    return r[3] if r else None


def true_pv(uid):
    t = opt_tables().get(uid)
    if not t:
        return {}
    out = {}
    for a, o in t.items():
        if a.startswith("_"):
            continue
        r = riskmod.risk(o)
        if r:
            out[a] = (r[0], r[1])
    return out


# --- helpers copied from analyze_beliefs -------------------------------------------
def to_dict(ranked):
    out = {}
    for item in ranked:
        a = item["action"]
        out[a] = float(next(v for k, v in item.items() if k != "action"))
    return out


def topk_set(d, k):
    return set(sorted(d, key=d.get, reverse=True)[:k])


def adaptive_k(n, frac=0.25, floor=3):
    return max(1, min(n - 1, max(floor, math.ceil(frac * n))))


def top_agreement(model_d, true_d):
    common = [a for a in model_d if a in true_d]
    if len(common) < 2:
        return None
    m = {a: model_d[a] for a in common}
    t = {a: true_d[a] for a in common}
    n = len(common)
    kk = adaptive_k(n)
    top1 = (max(m, key=m.get) == max(t, key=t.get))
    overlap = len(topk_set(m, kk) & topk_set(t, kk)) / kk
    rho = spearmanr([m[a] for a in common], [t[a] for a in common]).correlation
    recall = max(t, key=t.get) in topk_set(m, kk)
    return top1, overlap, rho, recall, kk / n


def argmax(d):
    return max(d, key=d.get)


def pct_rank(d, a):
    vals = list(d.values())
    return sum(v <= d[a] for v in vals) / len(vals)


def mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else float("nan")


# --- loaders ------------------------------------------------------------------------
def load_truth():
    out = {}
    for r in csv.DictReader(OPTIONS.open()):
        out.setdefault(r["uid"], {})[r["action"]] = float(r["ev"])
    return out


def load_gt_rows():
    return {r["uid"]: r for r in csv.DictReader(GT.open())}


def load_choice(model):
    """{uid: chosen_action} from women_anon decision run (B)."""
    hits = glob.glob(str(HERE / "results" / f"women_anon_{model}_*" / "results.csv"))
    if not hits:
        return {}
    out = {}
    for r in csv.DictReader(open(hits[0])):
        if r.get("errored", "").lower() == "true":
            continue
        out[r["uid"]] = r["answer"]
    return out


def load_decision(path):
    """{uid: letter} from a run_beliefs action file (C lastframe / D text)."""
    if not os.path.exists(path):
        return {}
    d = json.load(open(path))
    return {u: e["decision"] for u, e in d.items() if isinstance(e, dict) and "decision" in e}


# --- belief analysis (prob + EV, no value) ------------------------------------------
def belief_report(model):
    path = HERE / "responses" / f"responses_women_{model}.json"
    if not path.exists():
        return None
    data = json.load(open(path))
    truth = load_truth()
    choice = load_choice(model)

    rows = []
    for uid, e in data.items():
        try:
            prob = to_dict(e["q1_prob"])
            ev = to_dict(e["q3_ev"])
        except (KeyError, StopIteration, ValueError):
            continue
        acts = [a for a in ev if a in prob]
        if len(acts) < 2:
            continue
        stated = {a: ev[a] for a in acts}
        row = {
            "uid": uid,
            "tau_probdriven": kendalltau([prob[a] for a in acts],
                                         [stated[a] for a in acts]).correlation,
        }
        common = [a for a in acts if a in truth.get(uid, {})]
        if len(common) >= 2:
            row["tau_vs_truth"] = kendalltau([stated[a] for a in common],
                                             [truth[uid][a] for a in common]).correlation
            aev = top_agreement({a: stated[a] for a in common},
                                {a: truth[uid][a] for a in common})
            if aev:
                row["ev_top1"], row["ev_topk"], row["ev_rho"], row["ev_recallk"], _ = aev
        # perception: model prob vs REAL p_succ
        tpv = true_pv(uid)
        if tpv:
            tp = {a: pv[0] for a, pv in tpv.items()}
            ap = top_agreement({a: prob[a] for a in acts if a in tp}, tp)
            if ap:
                (row["prob_top1"], row["prob_topk"], row["prob_rho"],
                 row["prob_recallk"], row["k_chance"]) = ap
        # choice-by-priors
        chosen = choice.get(uid)
        if chosen in stated:
            own_best = argmax(stated)
            row["chose_own_ev_best"] = (chosen == own_best)
            row["self_regret_stated"] = round(stated[own_best] - stated[chosen], 4)
            row["prob_pct_of_chosen"] = pct_rank(prob, chosen)
            row["chose_safest"] = (chosen == argmax(prob))
            if chosen in truth.get(uid, {}):
                row["chose_true_best"] = (chosen == argmax(truth[uid]))
            vc, va = true_var(uid, chosen), true_var(uid, "_astar")
            if vc is not None and va is not None:
                row["risk_averse"] = (vc < va)
        rows.append(row)
    scored = [r for r in rows if "chose_own_ev_best" in r]
    ra = [r for r in scored if r.get("risk_averse") is True]
    rs = [r for r in scored if r.get("risk_averse") is False]
    return {
        "model": model, "n": len(rows), "n_scored": len(scored),
        "tau_probdriven": mean(rows, "tau_probdriven"),
        "tau_vs_truth": mean(rows, "tau_vs_truth"),
        "ev_recallk": mean(rows, "ev_recallk"),
        "prob_recallk": mean(rows, "prob_recallk"),
        "prob_rho": mean(rows, "prob_rho"),
        "k_chance": mean(rows, "k_chance"),
        "chose_own_ev_best": mean(scored, "chose_own_ev_best"),
        "self_regret": mean(scored, "self_regret_stated"),
        "prob_pct_of_chosen": mean(scored, "prob_pct_of_chosen"),
        "chose_safest": mean(scored, "chose_safest"),
        "chose_true_best": mean(scored, "chose_true_best"),
        "share_risk_averse": len(ra) / max(1, len(ra) + len(rs)),
        "n_risklabeled": len(ra) + len(rs),
    }


def decision_table(model):
    hits = glob.glob(str(HERE / "results" / f"women_anon_{model}_*" / "summary.json"))
    if not hits:
        return None
    s = json.load(open(hits[0]))
    ms, bl = s["model_scores"], s["baselines"]
    return {"model": model, "n": s["n_events"], "acc": ms["accuracy"], "skill": ms["skill"],
            "regret": ms["mean_regret"], "top1": ms["top1"], "top2": ms["top2"], "top3": ms["top3"],
            "beat_player": ms["beat_player"], "matched_human": ms["matched_human"],
            "shoot": ms["shoot_rate"], "always_shoot": bl["always_shoot_accuracy"],
            "imitator": bl["imitator_accuracy"]}


def modality_diff(model, kind):
    """C (lastframe) or D (text) vs B (everything): agreement + accuracy delta."""
    suffix = "__lastframe" if kind == "C" else "__text"
    other = load_decision(HERE / "responses" / f"responses_women_{model}{suffix}.json")
    B = load_choice(model)
    gt = load_gt_rows()
    common = [u for u in other if u in B and u in gt]
    if not common:
        return None
    agree = sum(other[u] == B[u] for u in common) / len(common)
    astar = {u: gt[u]["astar_letter"] for u in common}
    acc_other = sum(other[u] == astar[u] for u in common) / len(common)
    acc_B = sum(B[u] == astar[u] for u in common) / len(common)
    return {"model": model, "kind": kind, "n": len(common), "agree": agree,
            "acc_reduced": acc_other, "acc_everything": acc_B, "delta": acc_other - acc_B}


def main():
    print("="*90)
    print("WOMEN — DECISION (B, everything):  accuracy / skill / regret / recall@k vs baselines")
    print("="*90)
    print(f"{'model':<22}{'n':>4}{'acc':>7}{'skill':>7}{'regret':>8}{'top1':>6}{'top2':>6}{'top3':>6}"
          f"{'beat':>6}{'match':>6}{'shoot':>7}  {'baselines(shoot/imit)':>0}")
    for m in CLAUDE_OPENAI:
        d = decision_table(m)
        if not d:
            print(f"{m:<22}  (no B run yet)"); continue
        print(f"{d['model']:<22}{d['n']:>4}{d['acc']:>7.3f}{d['skill']:>7.3f}{d['regret']:>8.4f}"
              f"{d['top1']:>6.2f}{d['top2']:>6.2f}{d['top3']:>6.2f}{d['beat_player']:>6.2f}"
              f"{d['matched_human']:>6.2f}{d['shoot']:>7.2f}   shoot={d['always_shoot']:.2f} imit={d['imitator']:.2f}")

    print("\n" + "="*90)
    print("WOMEN — BELIEFS (prob + EV):  sign-flip, calibration, perception, choice-by-priors, risk")
    print("="*90)
    print(f"{'model':<22}{'n':>4}{'tau(prob,EV)':>13}{'tau(EV,true)':>13}{'EVrecall@k':>11}"
          f"{'PROBrecall@k':>13}{'chose_ownEVbest':>16}{'self_regret':>12}{'prob%chosen':>12}"
          f"{'%risk-averse':>13}")
    for m in CLAUDE_OPENAI:
        b = belief_report(m)
        if not b:
            print(f"{m:<22}  (no A run yet)"); continue
        print(f"{b['model']:<22}{b['n']:>4}{b['tau_probdriven']:>+13.3f}{b['tau_vs_truth']:>+13.3f}"
              f"{b['ev_recallk']:>11.0%}{b['prob_recallk']:>13.0%}{b['chose_own_ev_best']:>16.0%}"
              f"{b['self_regret']:>+12.4f}{b['prob_pct_of_chosen']:>12.3f}{b['share_risk_averse']:>13.0%}")
    print("  sign-flip: tau(prob,EV) POSITIVE => model treats 'safe = best'; reality is negative.")
    print("  %risk-averse = share of joined choices with var_chosen < var_a* (the paper's definition).")

    print("\n" + "="*90)
    print("WOMEN — REDUCED-STIMULUS vs EVERYTHING (action agreement + accuracy vs a*)")
    print("="*90)
    print(f"{'model':<22}{'kind':>6}{'n':>5}{'agree':>8}{'acc_reduced':>13}{'acc_everything':>16}{'delta':>8}")
    for kind in ("C", "D"):
        label = "last-frame" if kind == "C" else "text-only"
        for m in CORE:
            r = modality_diff(m, kind)
            if not r:
                continue
            print(f"{m:<22}{label:>6}{r['n']:>5}{r['agree']:>8.2f}{r['acc_reduced']:>13.3f}"
                  f"{r['acc_everything']:>16.3f}{r['delta']:>+8.3f}")


if __name__ == "__main__":
    main()
