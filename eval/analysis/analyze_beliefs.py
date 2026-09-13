"""Does the model's risk-averse CHOICE get explained by its own stated priors?

Joins three things per event:
  1. beliefs      responses_<model>.json     Q1 prob, Q2 value, Q3 stated-EV per action
  2. the choice   eval/results/anon_<model>_0.55s/results.csv   what it actually picked
  3. the truth    eval/options.csv            ground-truth EV per action

Two distinct consistency questions:

  INTERNAL COHERENCE  - is stated-EV (Q3) a function of the model's own prob*value?
      tau(stated_ev, prob*value),  tau(prob, stated_ev)

  CHOICE-EXPLAINED-BY-PRIORS  - is the action it actually chose the best one BY ITS OWN
  stated numbers?  This is the belief-choice decomposition:
      self_regret = stated_ev[own argmax]  -  stated_ev[chosen action]
      ~0  => the choice IS explained by its priors (conservatism lives in belief-formation)
      >0  => it forfeits EV *by its own numbers* => residual policy-level risk aversion

  CALIBRATION - and, separately, are those priors any good vs ground truth?
      tau(stated_ev, true_ev),  chosen == argmax(true_ev)

    python analyze_beliefs.py                       # every responses_*.json it finds
    python analyze_beliefs.py responses/responses_grok-4.5.json
"""
import csv
import glob
import json
import sys
from pathlib import Path

from scipy.stats import kendalltau, spearmanr

from _paths import EVAL as _EVAL  # noqa: E402
HERE = Path(_EVAL)
EVAL = HERE
OPTIONS = EVAL / "options.csv"

sys.path.insert(0, str(EVAL))
import risk as riskmod   # ground-truth per-action outcome variance

_OPT = None


def opt_tables():
    """{uid -> {letter/SHOOT -> option, _astar, _human}}, loaded once."""
    global _OPT
    if _OPT is None:
        _OPT = riskmod.load_option_tables()
    return _OPT


def true_var(uid, action):
    """Ground-truth outcome variance var = p(1-p)*spread^2 for one action, or None."""
    t = opt_tables().get(uid)
    if not t or action not in t:
        return None
    r = riskmod.risk(t[action])
    return r[3] if r else None


def true_pv(uid):
    """{action: (p_succ, v_succ)} ground truth for one event (real prob / real value)."""
    t = opt_tables().get(uid)
    if not t:
        return {}
    out = {}
    for a, o in t.items():
        if a.startswith("_"):
            continue
        r = riskmod.risk(o)
        if r:
            out[a] = (r[0], r[1])    # p_succ, v_succ
    return out


def topk_set(d, k):
    return set(sorted(d, key=d.get, reverse=True)[:k])


def adaptive_k(n, frac=0.25, floor=3):
    """Top ~frac of the action set, at least `floor`, but never the whole set."""
    import math
    return max(1, min(n - 1, max(floor, math.ceil(frac * n))))


def top_agreement(model_d, true_d):
    """(top1, top-k overlap, full Spearman, recall@k, chance=k/n) of model vs truth.

    k is adaptive: top 30% of actions, >=3, capped below the full set (top-1 is brittle).
    """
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
    recall = max(t, key=t.get) in topk_set(m, kk)   # is the TRUE best in the model's top-k
    return top1, overlap, rho, recall, kk / n


def to_dict(ranked):
    out = {}
    for item in ranked:
        a = item["action"]
        out[a] = float(next(v for k, v in item.items() if k != "action"))
    return out


# --- receiver defender-density (spatial) --------------------------------------
import math as _math

_POS = None


def _positions():
    """{uid: (teammates {letter:(x,y)}, opponents [(x,y)])} from the pitch maps, once."""
    global _POS
    if _POS is None:
        from dataset import load_events
        _POS = {}
        for e in load_events():
            tm, op = {}, []
            for r in e.players():
                try:
                    xy = (float(r["x"]), float(r["y"]))
                except (ValueError, TypeError):
                    continue
                tm.__setitem__(r["letter"], xy) if r["team"] == "T" else op.append(xy)
            _POS[e.uid] = (tm, op)
    return _POS


def _nearest(xy, opps):
    return min(_math.dist(xy, o) for o in opps) if opps else None


def _within(xy, opps, R):
    return sum(_math.dist(xy, o) <= R for o in opps)


def _pct_open(L, tm, opps):
    """Percentile of receiver L's nearest-defender distance among all teammates (1 = most open)."""
    d = {k: _nearest(v, opps) for k, v in tm.items() if _nearest(v, opps) is not None}
    return sum(x <= d[L] for x in d.values()) / len(d) if L in d else None


def receiver_density(models):
    """Per (model, risk-subset) mean openness of the PASS receiver, + a*/human/baseline refs.

    Openness of a pass target = space around the teammate the ball is played to:
      nearOpp  metres to nearest defender (high = open),  opp<5m  defenders within 5 m,
      openPct  how open vs the other teammates (1 = most open). SHOOT excluded (not a pass).
    Rows: {who, subset, n, nearOpp, opp_lt5, opp_lt10, openPct}.
    """
    POS = _positions()

    def rec_of(uid, L):
        tm, opps = POS[uid]
        return {"near": _nearest(tm[L], opps), "w5": _within(tm[L], opps, 5),
                "w10": _within(tm[L], opps, 10), "pct": _pct_open(L, tm, opps)}

    def agg(who, subset, recs):
        f = lambda k: [r[k] for r in recs if r[k] is not None]
        avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        return {"who": who, "subset": subset, "n": len(recs), "nearOpp": avg(f("near")),
                "opp_lt5": avg(f("w5")), "opp_lt10": avg(f("w10")), "openPct": avg(f("pct"))}

    rows = []
    for mdl in models:
        buck = {"risk-averse": [], "risk-seeking": []}
        for uid, (ans, _s) in load_choice(mdl).items():
            if ans == "SHOOT" or uid not in POS:
                continue
            tm, opps = POS[uid]
            if ans not in tm or not opps:
                continue
            vc, va = true_var(uid, ans), true_var(uid, "_astar")
            if vc is None or va is None:
                continue
            buck["risk-averse" if vc < va else "risk-seeking"].append(rec_of(uid, ans))
        for s in ("risk-averse", "risk-seeking"):
            rows.append(agg(mdl, s, buck[s]))

    # references: a* receiver, human receiver, all teammates
    gt = {r["uid"]: r for r in csv.DictReader((EVAL / "ground_truth.csv").open())}
    def ref(col):
        out = []
        for uid, (tm, opps) in POS.items():
            L = gt.get(uid, {}).get(col)
            if L and L not in ("SHOOT", "") and L in tm and opps:
                out.append(rec_of(uid, L))
        return out
    rows.append(agg("a* (optimal)", "-", ref("astar_letter")))
    rows.append(agg("human", "-", ref("human_letter")))
    rows.append(agg("all teammates", "-",
                    [rec_of(uid, L) for uid, (tm, opps) in POS.items() if opps for L in tm]))
    return rows


def load_truth():
    """{uid: {action: true_ev}}."""
    out = {}
    for r in csv.DictReader(OPTIONS.open()):
        out.setdefault(r["uid"], {})[r["action"]] = float(r["ev"])
    return out


def load_choice(model):
    """{uid: (chosen_action, stratum)} from the matched anonymised decision run."""
    hits = glob.glob(str(EVAL / "results" / f"anon_{model}_*" / "results.csv"))
    if not hits:
        return {}
    out = {}
    for r in csv.DictReader(open(hits[0])):
        if r.get("errored", "").lower() == "true":
            continue
        out[r["uid"]] = (r["answer"], r["stratum"])
    return out


def argmax(d):
    return max(d, key=d.get)


def pct_rank(d, a):
    """Percentile of action a's score within dict d: 1.0 = the single highest-scoring."""
    vals = list(d.values())
    return sum(v <= d[a] for v in vals) / len(vals)


def zscore(d, acts):
    """Standardize a score dict over the event's actions (mean 0, sd 1). Flat -> zeros."""
    xs = [d[a] for a in acts]
    m = sum(xs) / len(xs)
    var = sum((x - m) ** 2 for x in xs) / len(xs)
    sd = var ** 0.5
    if sd == 0:
        return {a: 0.0 for a in acts}
    return {a: (d[a] - m) / sd for a in acts}


def analyze(path):
    model = Path(path).stem.replace("responses_", "")
    data = json.load(open(path))
    truth = load_truth()
    choice = load_choice(model)

    rows = []
    choice_recs = []   # for the conditional-logit: (prob_z[], value_z[], chosen_idx)
    for uid, e in data.items():
        try:
            prob = to_dict(e["q1_prob"])
            value = to_dict(e["q2_value"])
            ev = to_dict(e["q3_ev"])
        except (KeyError, StopIteration, ValueError):
            continue
        acts = [a for a in ev if a in prob and a in value]
        if len(acts) < 2:
            continue

        implied = {a: prob[a] * value[a] for a in acts}
        stated = {a: ev[a] for a in acts}

        row = {
            "uid": uid,
            "tau_grounded": kendalltau([implied[a] for a in acts],
                                       [stated[a] for a in acts]).correlation,
            "tau_probdriven": kendalltau([prob[a] for a in acts],
                                         [stated[a] for a in acts]).correlation,
        }

        # calibration vs ground truth (only actions we have a true EV for)
        common = [a for a in acts if a in truth.get(uid, {})]
        if len(common) >= 2:
            row["tau_vs_truth"] = kendalltau([stated[a] for a in common],
                                             [truth[uid][a] for a in common]).correlation
            # model stated EV (Q3) vs real VAEP EV — top agreement, same recall@k
            aev = top_agreement({a: stated[a] for a in common},
                                {a: truth[uid][a] for a in common})
            if aev:
                row["ev_top1"], row["ev_topk"], row["ev_rho"], row["ev_recallk"], _ = aev

        # PERCEPTION CHECK: model's own prob / value beliefs vs the REAL prob / value.
        # Top agreement (does it get the best action right) vs full ordering (Spearman).
        tpv = true_pv(uid)
        if tpv:
            tp = {a: pv[0] for a, pv in tpv.items()}    # real completion prob
            tv = {a: pv[1] for a, pv in tpv.items()}    # real value-if-success
            ap = top_agreement({a: prob[a] for a in acts if a in tp}, tp)
            av = top_agreement({a: value[a] for a in acts if a in tv}, tv)
            if ap:
                (row["prob_top1"], row["prob_topk"], row["prob_rho"],
                 row["prob_recallk"], row["k_chance"]) = ap
            if av:
                (row["value_top1"], row["value_topk"], row["value_rho"],
                 row["value_recallk"], _) = av
            nn = len([a for a in acts if a in tp])
            if nn >= 2:
                row["top1_chance"] = 1.0 / nn

        # choice-explained-by-priors
        chosen, stratum = choice.get(uid, (None, None))
        row["stratum"] = stratum
        if chosen in stated:
            own_best = argmax(stated)
            row["chosen"] = chosen
            row["chose_own_ev_best"] = (chosen == own_best)
            row["self_regret_stated"] = round(stated[own_best] - stated[chosen], 4)
            row["self_regret_implied"] = round(implied[argmax(implied)] - implied[chosen], 4)
            # where does the chosen action sit in each ranking? (1.0 = top)
            row["prob_pct_of_chosen"] = pct_rank(prob, chosen)     # high => picked a SAFE action
            row["value_pct_of_chosen"] = pct_rank(value, chosen)   # high => picked a HIGH-UPSIDE action
            row["ev_pct_of_chosen"] = pct_rank(stated, chosen)
            row["chose_safest"] = (chosen == argmax(prob))         # argmax P(success)
            row["chose_valuable"] = (chosen == argmax(value))      # argmax value-if-success
            if chosen in truth.get(uid, {}):
                row["chose_true_best"] = (chosen == argmax(truth[uid]))
            # GROUND-TRUTH risk label (paper's definition): var_chosen < var_a* => risk-averse
            vc, va = true_var(uid, chosen), true_var(uid, "_astar")
            if vc is not None and va is not None:
                row["risk_averse"] = (vc < va)     # picked a lower-variance action than optimal
            # conditional-logit record: standardized prob & value per action, chosen index
            pz, vz = zscore(prob, acts), zscore(value, acts)
            choice_recs.append({"pz": [pz[a] for a in acts], "vz": [vz[a] for a in acts],
                                "ci": acts.index(chosen), "risk_averse": row.get("risk_averse")})
        rows.append(row)

    return model, rows, choice_recs


def fit_logit(recs):
    """MLE of P(choose a) = softmax(b_prob*prob_z + b_value*value_z) over each event.

    Features are standardized WITHIN event, so b_prob vs b_value are directly comparable:
    the larger one is the dimension the model's actual selection loads on. b_prob > b_value
    => selection tracks SAFETY (completion prob) more than UPSIDE (value) => risk averse.
    """
    from math import log, exp
    from scipy.optimize import minimize

    def nll(b):
        bp, bv = b
        total = 0.0
        for rec in recs:
            u = [bp * p + bv * v for p, v in zip(rec["pz"], rec["vz"])]
            mx = max(u)
            denom = sum(exp(x - mx) for x in u)
            total -= (u[rec["ci"]] - mx) - log(denom)
        return total

    if len(recs) < 10:
        return None
    res = minimize(nll, [0.0, 0.0], method="Nelder-Mead")
    return {"b_prob": res.x[0], "b_value": res.x[1]}


def mean(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def summary_rows(path):
    """Notebook-friendly: one dict per (model, subset) with the belief-choice stats.

    Subsets: 'all', 'risk-averse' (var_chosen < var_a*), 'risk-seeking' (var >= a*).
    """
    model, rows, recs = analyze(path)
    scored = [r for r in rows if "chosen" in r]
    subsets = {
        "all": (scored, recs),
        "risk-averse": ([r for r in scored if r.get("risk_averse") is True],
                        [x for x in recs if x["risk_averse"] is True]),
        "risk-seeking": ([r for r in scored if r.get("risk_averse") is False],
                         [x for x in recs if x["risk_averse"] is False]),
    }
    n_ra = len(subsets["risk-averse"][0])
    out = []
    for name, (sr, rc) in subsets.items():
        fit = fit_logit(rc) or {}
        out.append({
            "model": model, "subset": name, "n": len(sr),
            "prob_pct": mean(sr, "prob_pct_of_chosen"),
            "value_pct": mean(sr, "value_pct_of_chosen"),
            "ev_pct": mean(sr, "ev_pct_of_chosen"),
            "b_prob": fit.get("b_prob"), "b_value": fit.get("b_value"),
            "chose_safest": mean(sr, "chose_safest"),
            "chose_valuable": mean(sr, "chose_valuable"),
            "self_regret": mean(sr, "self_regret_stated"),
            "share_risk_averse": n_ra / max(1, len(scored)),
        })
    return out


def report(model, rows, recs):
    scored = [r for r in rows if "chosen" in r]
    print(f"\n{'='*68}\n{model}   ({len(rows)} events, {len(scored)} with a joined choice)")
    print("-- internal coherence --")
    print(f"  tau(stated-EV vs prob*value) : {mean(rows,'tau_grounded'):+.3f}   1.0 = perfectly coherent")
    print(f"  tau(prob vs stated-EV)       : {mean(rows,'tau_probdriven'):+.3f}   high => 'safe = best' in its head")
    print(f"  tau(stated-EV vs TRUTH)      : {mean(rows,'tau_vs_truth'):+.3f}   calibration of its priors")
    print("-- PERCEPTION CHECK: model beliefs vs REAL prob / value (top agreement vs full order) --")
    print(f"  (k = top ~25% of actions, >=3, capped below full set;  chance recall@k = {mean(rows,'k_chance'):.0%},  chance top1 = {mean(rows,'top1_chance'):.0%})")
    print(f"  model PROB  vs real p_succ : recall@k {mean(rows,'prob_recallk'):.0%}  topk-overlap {mean(rows,'prob_topk'):.0%}  |  top1 {mean(rows,'prob_top1'):.0%} (brittle)  rho {mean(rows,'prob_rho'):+.2f}")
    print(f"  model VALUE vs real v_succ : recall@k {mean(rows,'value_recallk'):.0%}  topk-overlap {mean(rows,'value_topk'):.0%}  |  top1 {mean(rows,'value_top1'):.0%} (brittle)  rho {mean(rows,'value_rho'):+.2f}")
    print("  (recall@k = is the TRUE best action inside the model's top-k; robust to argmax jitter)")
    if not scored:
        return
    print("-- choice explained by its own priors? --")
    print(f"  chose its own stated-EV best : {mean(scored,'chose_own_ev_best'):.1%}")
    print(f"  mean self-regret (stated EV) : {mean(scored,'self_regret_stated'):+.4f}   0 => choice fully explained by priors")

    def risk_block(label, subset_rows, subset_recs):
        if len(subset_rows) < 5:
            print(f"  [{label}] n={len(subset_rows)} too few")
            return
        pp = mean(subset_rows, "prob_pct_of_chosen")
        vp = mean(subset_rows, "value_pct_of_chosen")
        line = (f"  [{label:<22} n={len(subset_rows):>3}]  "
                f"PROB%={pp:.3f}  VALUE%={vp:.3f}  gap={pp - vp:+.3f}  "
                f"safe={mean(subset_rows,'chose_safest'):.0%} val={mean(subset_rows,'chose_valuable'):.0%}")
        fit = fit_logit(subset_recs)
        if fit:
            line += f"  b_prob={fit['b_prob']:+.2f} b_value={fit['b_value']:+.2f}"
        print(line)

    print("-- RISK AVERSION: on which choices does selection load on PROBABILITY vs VALUE? --")
    print("   (PROB% > VALUE%  and  b_prob > b_value  =>  that choice was safety-driven)")
    risk_block("ALL choices", scored, recs)
    ra = [r for r in scored if r.get("risk_averse") is True]
    rs = [r for r in scored if r.get("risk_averse") is False]
    ra_recs = [x for x in recs if x["risk_averse"] is True]
    rs_recs = [x for x in recs if x["risk_averse"] is False]
    risk_block("RISK-AVERSE (var<a*)", ra, ra_recs)   # the paper's risk-averse selections
    risk_block("risk-seeking (var>=a*)", rs, rs_recs)
    frac_ra = len(ra) / max(1, len(ra) + len(rs))
    print(f"   share of choices that are risk-averse (var<a*): {frac_ra:.0%}")


def main():
    paths = sys.argv[1:] or sorted(glob.glob(str(EVAL / "responses" / "responses_*.json")))
    # grok run was halted at n=9 (too few) -> excluded from results
    paths = [p for p in paths if "smoke" not in p and "grok" not in p]
    if not paths:
        sys.exit("no responses_*.json found yet")
    for p in paths:
        report(*analyze(p))


if __name__ == "__main__":
    main()
