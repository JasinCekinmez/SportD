"""Replicate the paper's four Results headings on the WOMEN benchmark, in order:

  4.1  Frontier VLMs are less optimal than players   (accuracy / top-X% / skill / regret)
  4.2  VLMs consistently carry out risk-averse actions (risk profile + pass progression)
  4.3  Estimate likelihood well, value poorly          (recall@k prob vs EV; sign-flip rho)
  4.4  VLMs match the human more often than the optimum (imitation: match rates, McNemar, rate, by tier)

Run:  SPORTD_BENCH=women python3 women_paper_check.py
"""
from __future__ import annotations
import csv, glob, json, math, os
from collections import defaultdict
from pathlib import Path
from scipy.stats import spearmanr

from _paths import EVAL  # noqa: E402
HERE = Path(EVAL)
import metrics as M
import women_report as W   # opt_tables(), true_var, true_pv, load_choice, load_truth, to_dict...
from dataset import load_events

PAPER = ["gemini-3.5-flash", "gpt-5.6-sol", "claude-opus-4-8"]   # paper's three headline models
EXTRA = ["claude-haiku-4-5", "gpt-4o"]            # old models, A+B only
ALL = ["gemini-3.5-flash", "gpt-5.6-sol", "claude-opus-4-8", "gemini-3.1-pro-preview", "gemini-2.5-flash", "claude-haiku-4-5", "gpt-4o"]


def load_women():
    gt = {r["uid"]: r for r in csv.DictReader((HERE / "women_ground_truth.csv").open())}
    evs = defaultdict(dict)
    for r in csv.DictReader((HERE / "women_options.csv").open()):
        evs[r["uid"]][r["action"]] = float(r["ev"])
    return gt, dict(evs)


GT, EVS = load_women()


def rows_for(pick):
    """metrics.score_event rows for a chosen-action function pick(g)->letter."""
    return [M.score_event(pick(g), g, EVS[u]) for u, g in GT.items() if u in EVS]


def choice_rows(model):
    ch = W.load_choice(model)
    return [M.score_event(ch.get(u), g, EVS[u]) for u, g in GT.items() if u in EVS and u in ch]


def toppct(rows, x):
    return sum(r["norm_rank"] <= x + 1e-9 for r in rows) / len(rows)


# ---------------------------------------------------------------- 4.1
def heading_1():
    print("=" * 78)
    print("4.1  Frontier VLMs are less optimal than players")
    print("=" * 78)
    print(f"{'strategy':<20}{'n':>5}{'acc':>8}{'top20%':>8}{'top30%':>8}{'skill':>8}{'regret':>9}")

    def line(name, rows):
        print(f"{name:<20}{len(rows):>5}{M_mean(rows,'correct'):>8.3f}{toppct(rows,0.20):>8.3f}"
              f"{toppct(rows,0.30):>8.3f}{M_mean(rows,'skill'):>8.3f}{M_mean(rows,'regret'):>+9.4f}")

    line("oracle (a*)", rows_for(lambda g: g["astar_letter"]))
    line("real player", rows_for(lambda g: g["human_letter"]))
    for m in ALL:
        cr = choice_rows(m)
        if cr:
            line(m + (" *paper" if m in PAPER else ""), cr)
    # random floor: analytic expectation per event
    accs, sk, rg, t20, t30 = [], [], [], [], []
    for u, g in GT.items():
        if u not in EVS:
            continue
        vals = sorted(EVS[u].values(), reverse=True)
        k = len(vals)
        vch = sum(vals) / k
        vopt = float(g["V_optimal"])
        accs.append(1.0 / k)
        sk.append(0.0)
        rg.append(vopt - vch)
        t20.append(sum(1 for i in range(k) if i / max(k - 1, 1) <= 0.20) / k)
        t30.append(sum(1 for i in range(k) if i / max(k - 1, 1) <= 0.30) / k)
    print(f"{'random (E)':<20}{len(accs):>5}{sum(accs)/len(accs):>8.3f}{sum(t20)/len(t20):>8.3f}"
          f"{sum(t30)/len(t30):>8.3f}{0.0:>8.3f}{sum(rg)/len(rg):>+9.4f}")
    print("  PAPER(men): player acc .389 skill .320 regret +.0275; best VLM acc .314 skill .239; random acc .193")


def M_mean(rows, k):
    return sum(r[k] for r in rows) / len(rows)


# ---------------------------------------------------------------- 4.2
def heading_2():
    print("\n" + "=" * 78)
    print("4.2  VLMs consistently carry out risk-averse actions")
    print("=" * 78)
    OPT = W.opt_tables()
    POS = _positions()

    def risk_profile(pick_map):
        """pick_map: {uid: chosen_letter}. Mean p_succ/upside/spread/var/shot + %lower-var."""
        ps, up, sp, va, shot, lower = [], [], [], [], [], []
        prog, fwd = [], []
        for u, g in GT.items():
            a = pick_map.get(u)
            if a is None or u not in OPT:
                continue
            t = OPT[u]
            if a not in t:
                continue
            r = W.riskmod.risk(t[a])
            if not r:
                continue
            p, vp, spread, var, is_shot = r
            ps.append(p); up.append(vp); sp.append(spread); va.append(var); shot.append(is_shot)
            va_star = W.true_var(u, "_astar")
            if va_star is not None:
                lower.append(var < va_star)
            # progression (passes only)
            if not is_shot and u in POS and a in POS[u][0]:
                ax, ay = float(g["actor_x"]), float(g["actor_y"])
                rx, ry = POS[u][0][a]
                gain = (rx - ax) if g["attack_dir"] == "left_to_right" else (ax - rx)
                prog.append(gain); fwd.append(gain > 0)
        f = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        return dict(n=len(ps), p=f(ps), up=f(up), sp=f(sp), var=f(va), shot=f(shot),
                    lower=f(lower), prog=f(prog), fwd=f(fwd), nprog=len(prog))

    print(f"{'strategy':<20}{'p_succ':>8}{'upside':>8}{'spread':>8}{'var':>9}{'shot%':>7}"
          f"{'<var a*':>9}{'gain(m)':>9}{'fwd%':>7}")

    def line(name, pm):
        d = risk_profile(pm)
        print(f"{name:<20}{d['p']:>8.3f}{d['up']:>8.3f}{d['sp']:>8.3f}{d['var']:>9.4f}"
              f"{d['shot']:>7.0%}{d['lower']:>9.0%}{d['prog']:>+9.2f}{d['fwd']:>7.0%}")

    line("a* (optimal)", {u: g["astar_letter"] for u, g in GT.items()})
    line("real player", {u: g["human_letter"] for u, g in GT.items()})
    for m in ALL:
        line(m + (" *" if m in PAPER else ""), W.load_choice(m))
    print("  PAPER(men): player var .0289 shot 34%; VLMs var .013-.025 shot 12-26% lower-var 63-72%;")
    print("              a* gain +8.8m fwd 85%; player +1.4m 56%; VLMs -1.6..+1.7m fwd 40-61%")


# ---------------------------------------------------------------- 4.3
def heading_3():
    print("\n" + "=" * 78)
    print("4.3  The models estimate likelihood well, but value poorly")
    print("=" * 78)
    print(f"{'model':<20}{'prob recall@k':>15}{'EV recall@k':>13}{'rho(prob,EV)':>14}{'chance@k':>10}")
    truth = W.load_truth()
    for m in ALL:
        b = W.belief_report(m)
        if not b:
            continue
        # Spearman rho(prob, stated-EV) averaged over events, to match paper's rho
        data = json.load(open(HERE / "responses" / f"responses_women_{m}.json"))
        rhos = []
        for u, e in data.items():
            try:
                prob = W.to_dict(e["q1_prob"]); ev = W.to_dict(e["q3_ev"])
            except Exception:
                continue
            acts = [a for a in ev if a in prob]
            if len(acts) < 3:
                continue
            rho = spearmanr([prob[a] for a in acts], [ev[a] for a in acts]).correlation
            if rho == rho:
                rhos.append(rho)
        mrho = sum(rhos) / len(rhos) if rhos else float("nan")
        print(f"{m + (' *' if m in PAPER else ''):<20}{b['prob_recallk']:>15.0%}{b['ev_recallk']:>13.0%}"
              f"{mrho:>+14.3f}{b['k_chance']:>10.0%}")
    # ground-truth rho(p_succ, true EV): the trade-off the models invert
    trhos = []
    OPT = W.opt_tables()
    for u in GT:
        t = W.true_pv(u)
        te = truth.get(u, {})
        acts = [a for a in t if a in te]
        if len(acts) < 3:
            continue
        rho = spearmanr([t[a][0] for a in acts], [te[a] for a in acts]).correlation
        if rho == rho:
            trhos.append(rho)
    print(f"{'TRUTH (value model)':<20}{'':>15}{'':>13}{sum(trhos)/len(trhos):>+14.3f}   <- real p_succ vs true EV")
    print("  PAPER(men): prob recall 83-90%, EV recall 56-68%; TRUTH rho -0.18, models +0.27..+0.34 (sign inverted)")
    print("  NOTE: women beliefs are prob+EV only (no value-if-success query), so the prob-vs-value")
    print("        conditional logit (beta_prob vs beta_val) can't be computed here.")


# ---------------------------------------------------------------- 4.4
def heading_4():
    print("\n" + "=" * 78)
    print("4.4  VLMs match the human more often than the optimum   (IMITATION)")
    print("=" * 78)
    print(f"{'model':<20}{'P(=human)':>11}{'P(=a*)':>9}{'McNemar p':>12}{'imit.rate':>11}"
          f"{'chance':>8}{'binom p':>10}")
    for m in ALL:
        ch = W.load_choice(m)
        rows = [(u, g, ch[u]) for u, g in GT.items() if u in ch and u in EVS]
        if not rows:
            continue
        n = len(rows)
        p_h = sum(a == g["human_letter"] for _, g, a in rows) / n
        p_s = sum(a == g["astar_letter"] for _, g, a in rows) / n
        # McNemar: discordant pairs on (=human) vs (=a*)
        n01 = sum((a == g["human_letter"]) and (a != g["astar_letter"]) for _, g, a in rows)
        n10 = sum((a != g["human_letter"]) and (a == g["astar_letter"]) for _, g, a in rows)
        mp = M.sign_test(n01, n10)
        # imitation rate: human != a* AND model != a*  -> fraction model == human
        sub = [(g, a) for _, g, a in rows
               if g["human_letter"] != g["astar_letter"] and a != g["astar_letter"]]
        if sub:
            rate = sum(a == g["human_letter"] for g, a in sub) / len(sub)
            chance = sum(1.0 / max(len(EVS[g_a[0]["uid"]]) - 1, 1) for g_a in [(g,) for g, a in sub]) / len(sub)
            # one-sided binomial upper-tail p
            k = sum(a == g["human_letter"] for g, a in sub)
            bp = _binom_upper(k, len(sub), chance)
        else:
            rate = chance = bp = float("nan")
        print(f"{m + (' *' if m in PAPER else ''):<20}{p_h:>11.3f}{p_s:>9.3f}{mp:>12.2g}"
              f"{rate:>11.3f}{chance:>8.3f}{bp:>10.2g}")

    # by Delta tier
    print("\n  by Delta tier:  P(=human) vs P(=a*)   [low=Delta0, medium, high]")
    print(f"  {'model':<20}{'low h=a*':>10}{'med =h':>8}{'med =a*':>9}{'high =h':>9}{'high =a*':>9}")
    for m in ALL:
        ch = W.load_choice(m)
        cells = {}
        for strat in ("low_vaep", "medium_vaep", "high_vaep"):
            rows = [(g, ch[u]) for u, g in GT.items() if u in ch and g["stratum"] == strat]
            if not rows:
                cells[strat] = (float("nan"), float("nan")); continue
            ph = sum(a == g["human_letter"] for g, a in rows) / len(rows)
            ps = sum(a == g["astar_letter"] for g, a in rows) / len(rows)
            cells[strat] = (ph, ps)
        print(f"  {m + (' *' if m in PAPER else ''):<20}{cells['low_vaep'][0]:>10.3f}"
              f"{cells['medium_vaep'][0]:>8.3f}{cells['medium_vaep'][1]:>9.3f}"
              f"{cells['high_vaep'][0]:>9.3f}{cells['high_vaep'][1]:>9.3f}")
    print("  PAPER(men): imit.rate GPT .44 / Gem .31 / Claude .32 (chance ~.22); lean largest on medium,")
    print("              persists on high only for GPT.")


def _binom_upper(k, n, p):
    if n == 0:
        return float("nan")
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


_POS = None
def _positions():
    global _POS
    if _POS is not None:
        return _POS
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


if __name__ == "__main__":
    heading_1()
    heading_2()
    heading_3()
    heading_4()
