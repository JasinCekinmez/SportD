"""Per-action RISK, from the value model's own action records in caches/*.pkl.

Each candidate action carries the outcome model that priced it:
    pass  -> p_succ (completion prob), v_succ / v_fail   (value if complete / not)
    shot  -> xg     (scoring prob),    v_goal=1 / v_reset=0

Put on one axis (goal-value units) this lets us ask whether the models pick SAFER
actions than the optimal one and than the real players:

    p_succ  probability the action comes off     HIGH = safe
    v_succ  upside if it does                     LOW  = unambitious
    spread  v_succ - v_fail                       LOW  = safe
    var     p(1-p)*spread^2  (outcome variance)   LOW  = risk-averse

A shot is the archetypal high-variance action: low p, full 0->1 spread, so its
outcome variance dwarfs any pass. That is the whole point of putting them together.

Importable: `table()` returns the per-strategy means, `paired_vs_astar()` the paired
Wilcoxon test. Run directly for a text dump.
"""
from __future__ import annotations
import glob, json, os, pickle
import numpy as np
from emit_answer_key import mirror, snap, needs_mirror
from dataset import load_events, nfc, CACHES as CDIR

HERE = os.path.dirname(os.path.abspath(__file__))


def _folder_to_file():
    f2f = {}
    for f in glob.glob(str(CDIR / "*.pkl")):
        try:
            with open(f, "rb") as fh:
                f2f[pickle.load(fh)["folder"]] = f
        except Exception:
            pass
    return f2f


def _opt_table(e, idx):
    mm, ss = e.mmss
    rec = idx.get((mm, ss, nfc(e.team).replace(" ", ""), nfc(e.player).replace(" ", "")))
    if rec is None:
        return None
    res = rec["res"]
    options, receivers = res["options"], res["receivers"]
    if len(options) != len(receivers) + 1:
        return None
    tm = e.teammates()
    flip = needs_mirror(tm, receivers)
    out = {}
    for i, o in enumerate(options):
        if o["type"] == "shot":
            out["SHOOT"] = o
        else:
            lt, _ = snap(tm, *(mirror(receivers[i]) if flip else tuple(receivers[i])))
            out.setdefault(lt, o)
    out["_astar"], out["_human"] = res["a_star"], res["human"]
    return out


def load_option_tables():
    """{uid -> {letter/SHOOT -> option dict, _astar, _human}}. Each pkl read once."""
    events = load_events()
    by_game = {}
    for e in events:
        by_game.setdefault(e.game, []).append(e)
    f2f = _folder_to_file()
    OPT = {}
    for g, evs in by_game.items():
        fp = f2f.get(g)
        if not fp:
            continue
        with open(fp, "rb") as fh:
            c = pickle.load(fh)
        idx = {(r["minute"], r["second"], nfc(r["team"]).replace(" ", ""),
                nfc(r["player"]).replace(" ", "")): r for r in c["recs"]}
        for e in evs:
            t = _opt_table(e, idx)
            if t:
                OPT[e.uid] = t
        del c, idx
    return OPT


def risk(o):
    """(p_succ, v_succ, spread, variance, is_shot) in goal-value units, or None."""
    if o is None:
        return None
    if o.get("type") == "shot":
        p, vs, vf, shot = float(o["xg"]), float(o.get("v_goal", 1.0)), float(o.get("v_reset", 0.0)), True
    elif "p_succ" in o:
        p, vs, vf, shot = float(o["p_succ"]), float(o["v_succ"]), float(o["v_fail"]), False
    else:
        return None
    sp = vs - vf
    return p, vs, sp, p * (1 - p) * sp * sp, shot


def model_answers(arm="anon"):
    """{model -> {uid -> answer letter}} from results/<arm>_*/events/."""
    out = {}
    for d in sorted(glob.glob(os.path.join(HERE, f"results/{arm}_*/"))):
        m = os.path.basename(d.rstrip("/")).replace(f"{arm}_", "").replace("_0.55s", "")
        ans = {}
        for p in glob.glob(d + "events/*.json"):
            r = json.load(open(p))
            if not r.get("errored"):
                ans[r["uid"]] = r.get("answer")
        out[m] = ans
    return out


def table(OPT=None, arm="anon"):
    """Rows of (name, n, p_succ, v_succ, spread, var, shot_rate), risk-descending."""
    if OPT is None:
        OPT = load_option_tables()

    def agg(pick):
        R = [r for u, t in OPT.items()
             if (o := pick(u, t)) is not None and (r := risk(o)) is not None]
        n = len(R)
        return [n, np.mean([x[0] for x in R]), np.mean([x[1] for x in R]),
                np.mean([x[2] for x in R]), np.mean([x[3] for x in R]),
                np.mean([x[4] for x in R])]

    rows = [["a* (optimal)", *agg(lambda u, t: t["_astar"])],
            ["real player", *agg(lambda u, t: t["_human"])]]
    for m, ans in model_answers(arm).items():
        rows.append([m, *agg(lambda u, t, a=ans: t.get(a.get(u)) if a.get(u) in t else None)])
    return rows


def paired_vs_astar(OPT=None, arm="anon"):
    """Per model: (n, frac lower-var than a*, median Δvar, Wilcoxon one-sided p)."""
    from scipy import stats
    if OPT is None:
        OPT = load_option_tables()
    out = {}
    for m, ans in model_answers(arm).items():
        dv = []
        for u, t in OPT.items():
            a = ans.get(u)
            vm = risk(t.get(a)) if a in t else None
            va = risk(t["_astar"])
            if vm is not None and va is not None:
                dv.append(vm[3] - va[3])
        dv = np.array(dv)
        p = stats.wilcoxon(dv, alternative="less").pvalue if len(dv) > 10 else float("nan")
        out[m] = (len(dv), float(np.mean(dv < 0)), float(np.median(dv)), float(p))
    return out


if __name__ == "__main__":
    OPT = load_option_tables()
    print(f"joined risk options for {len(OPT)} events\n")
    print(f"  {'':<17}{'p_succ':>9}{'v_succ':>11}{'spread':>11}{'var1e4':>11}{'shot%':>9}{'n':>6}")
    print("  " + "-" * 74)
    for nm, n, p, vs, sp, var, shot in table(OPT):
        print(f"  {nm:<17}{p:>9.3f}{vs:>11.4f}{sp:>11.4f}{var*1e4:>11.3f}{shot:>9.1%}{n:>6}")
    print("\n  paired vs a* (Wilcoxon, model picks LOWER variance):")
    for m, (n, frac, med, p) in paired_vs_astar(OPT).items():
        print(f"    {m:<18} {frac:.0%} of events lower-var, p={p:.2e}")
