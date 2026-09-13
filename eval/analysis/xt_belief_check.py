"""xT robustness check for the belief findings (sign-flip + recall@k).

Swaps the 'reality' value model from VAEP -> xT and re-runs the two §4.3 metrics
against the FROZEN VLM beliefs (responses_*.json). The models' beliefs and every action's
p_succ are unchanged; only the value of each action's outcomes is recomputed under xT.

Needs one file from the other repo: xt_grid.npy  -- socceraction ExpectedThreat(l=16,w=12)
.xT grid, shape (12,16), P(score) units, attacking left->right, pitch 105x68.

    python3 xt_belief_check.py xt_grid.npy            # men  (default)
    SPORTD_BENCH=women python3 xt_belief_check.py xt_grid.npy   # women
    python3 xt_belief_check.py xt_grid.npy --pool     # men+women pooled (runs both, averages)

Reuses women_report's cache join + top_agreement/adaptive_k so VAEP and xT are scored by the
IDENTICAL code path -- the only thing that differs between the two columns is the value number.
"""
from __future__ import annotations
import sys, json, glob, os, pickle
import numpy as np
from scipy.stats import spearmanr
import women_report as W   # bench-aware: opt tables, to_dict, top_agreement, adaptive_k, load_truth
from dataset import nfc, load_events

GRID_PATH = next((a for a in sys.argv[1:] if a.endswith(".npy")), "xt_grid.npy")
PAPER = ["gemini-3.5-flash", "gpt-5.6-sol", "claude-opus-4-8"]
ALL = ["gemini-3.5-flash", "gpt-5.6-sol", "claude-opus-4-8"]


def load_grid(path):
    g = np.load(path)
    if g.shape == (16, 12):          # tolerate transposed export
        g = g.T
    assert g.shape == (12, 16), f"expected (12,16) grid, got {g.shape}"
    return g


def xt_at(grid, x, y, goal_x):
    """xT value at (x,y), oriented so the attack always runs toward x=105."""
    if goal_x < 52.5:                # attacking toward x=0 -> mirror to LTR
        x, y = 105.0 - x, 68.0 - y
    x = min(max(x, 0.0), 105.0); y = min(max(y, 0.0), 68.0)
    W_, L_ = grid.shape              # (12, 16): rows=width(y), cols=length(x)
    xc = min(int(x / 105.0 * L_), L_ - 1)                 # col0=own goal, col15=opp goal
    yc = min(int((68.0 - y) / 68.0 * W_), W_ - 1)         # row0 = high-y (top of pitch)
    return float(grid[yc, xc])


def reprice(grid):
    """{uid: {action: (p_succ, ev_vaep, ev_xt)}} for every scored option, from the caches."""
    by_game = {}
    for e in load_events():
        by_game.setdefault(e.game, []).append(e)
    f2f = W.riskmod._folder_to_file()
    OUT = {}
    for g, evs in by_game.items():
        fp = f2f.get(g)
        if not fp:
            continue
        c = pickle.load(open(fp, "rb"))
        idx = {(r["minute"], r["second"], W.wteam(r["team"]), nfc(r["player"]).replace(" ", "")): r
               for r in c["recs"]}
        for e in evs:
            rec = idx.get((e.mmss[0], e.mmss[1], W.wteam(e.team), nfc(e.player).replace(" ", "")))
            if rec is None:
                continue
            t = W._opt_from_rec(e, rec)   # {letter/SHOOT: option, _astar, _human}
            if not t:
                continue
            res = rec["res"]; ax, ay = res["actor_xy"]; gx = res["goal_x"]
            xt_actor = xt_at(grid, ax, ay, gx)
            d = {}
            for a, o in t.items():
                if a.startswith("_"):
                    continue
                r = W.riskmod.risk(o)          # (p, v_succ, spread, var, is_shot)
                if not r:
                    continue
                p, _vs, _sp, _var, is_shot = r
                ev_vaep = float(o.get("ev", p * _vs))    # cache's VAEP EV
                if is_shot:
                    ev_xt = p                            # xG: succeed->1, fail->0
                else:
                    xt_end = xt_at(grid, float(o["end_x"]), float(o["end_y"]), gx)
                    vs_xt, vf_xt = xt_end - xt_actor, -xt_actor
                    ev_xt = p * vs_xt + (1 - p) * vf_xt
                d[a] = (p, ev_vaep, ev_xt)
            if len(d) >= 2:
                OUT[e.uid] = d
    return OUT


def reality_rho(OUT, which):
    """mean per-event Spearman(p_succ, EV) across actions. which in {1: vaep, 2: xt}."""
    rs = []
    for u, d in OUT.items():
        acts = list(d)
        if len(acts) < 3:
            continue
        r = spearmanr([d[a][0] for a in acts], [d[a][which] for a in acts]).correlation
        if r == r:
            rs.append(r)
    return float(np.mean(rs)) if rs else float("nan")


def model_stats(model, OUT):
    """rho_model + recall@k of stated-EV / prob vs (VAEP, xT) optima, for one model."""
    path = W.HERE / f"responses_{W._W}{model}.json"
    if not path.exists():
        return None
    data = json.load(open(path))
    rho_m, ev_rec_v, ev_rec_x, pr_rec_v, pr_rec_x = [], [], [], [], []
    for u, e in data.items():
        d = OUT.get(u)
        if not d:
            continue
        try:
            prob = W.to_dict(e["q1_prob"]); sev = W.to_dict(e["q3_ev"])
        except Exception:
            continue
        acts = [a for a in sev if a in prob and a in d]
        if len(acts) < 3:
            continue
        r = spearmanr([prob[a] for a in acts], [sev[a] for a in acts]).correlation
        if r == r:
            rho_m.append(r)
        vaep = {a: d[a][1] for a in acts}
        xt = {a: d[a][2] for a in acts}
        # recall@k: is the true (VAEP / xT) best action in the model's stated-EV / prob top-k
        for truth, evrec, prrec in ((vaep, ev_rec_v, pr_rec_v), (xt, ev_rec_x, pr_rec_x)):
            ag_ev = W.top_agreement({a: sev[a] for a in acts}, truth)
            ag_pr = W.top_agreement({a: prob[a] for a in acts}, truth)
            if ag_ev:
                evrec.append(1 if ag_ev[3] else 0)
            if ag_pr:
                prrec.append(1 if ag_pr[3] else 0)
    m = lambda xs: float(np.mean(xs)) if xs else float("nan")
    return dict(rho_model=m(rho_m),
                ev_recall_vaep=m(ev_rec_v), ev_recall_xt=m(ev_rec_x),
                prob_recall_vaep=m(pr_rec_v), prob_recall_xt=m(pr_rec_x))


def main():
    grid = load_grid(GRID_PATH)
    OUT = reprice(grid)
    print(f"grid {os.path.basename(GRID_PATH)} range [{grid.min():.3f},{grid.max():.3f}]  "
          f"repriced {len(OUT)} events  ({'women' if W._WOMEN else 'men'})\n")
    rv, rx = reality_rho(OUT, 1), reality_rho(OUT, 2)
    print("SIGN-FLIP -- reality rho(p_succ, EV) across actions (models all assert POSITIVE):")
    print(f"    VAEP {rv:+.3f}    xT {rx:+.3f}    (finding robust if xT stays <=~0)\n")
    print("EV recall@k -- does the model's stated-EV ranking find the value-optimal action:")
    print(f"{'model':<22}{'rho_model':>10}{'EV rec VAEP':>13}{'EV rec xT':>11}")
    for mdl in ALL:
        s = model_stats(mdl, OUT)
        if not s:
            print(f"{mdl:<22}  (no beliefs)"); continue
        star = " *" if mdl in PAPER else "  "
        print(f"{mdl+star:<22}{s['rho_model']:>+10.3f}{s['ev_recall_vaep']:>13.0%}{s['ev_recall_xt']:>11.0%}")
    print("\n  NOTE: probability-perception recall (model prob vs REAL p_succ, the paper's 83-92%) is")
    print("  INVARIANT to the value model -- p_succ is the completion model, unchanged by VAEP vs xT.")
    print("  Robust if: reality rho stays <=~0 under xT AND models' rho stay positive (sign-flip holds),")
    print("  and EV recall@k stays modest under both (value read stays weak regardless of formulation).")


if __name__ == "__main__":
    main()
