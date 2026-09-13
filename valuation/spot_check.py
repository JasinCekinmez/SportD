"""Blind a* spot-check: sample gated decisions stratified by (delta tercile,
a* type, distance), render LABEL-FREE maps (uniform grey option arrows, no
EV/a*/human markers), and write the answer key separately.

    python spot_check.py [n]

Outputs spot_check/qNN_<game_id>_i<idx>.png and spot_check/answer_key.csv.
Look at each map, pick the best option (arrow end or SHOOT), then compare
against the key.
"""
import csv
import os
import random
import sys
import warnings

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import numpy as np

import cache_utils
import viz

SD_GATE = 0.01
N = int(sys.argv[1]) if len(sys.argv) > 1 else 50


def blind_map(res, title, out):
    p, fig, ax = viz.pitch()
    ff = res["ff"]
    op = np.asarray(ff["opponents"], float).reshape((-1, 2))
    ax_, ay = res["actor_xy"]
    if len(op):
        p.scatter(op[:, 0], op[:, 1], ax=ax, s=150, color=viz.FRA, edgecolors="k",
                  label="opponents", zorder=3)
    for o in res["options"]:
        if o["type"] != "pass":
            continue
        p.arrows(ax_, ay, o["end_x"], o["end_y"], ax=ax, color="#888", width=2.0,
                 headwidth=4, alpha=0.85, zorder=2)
        p.scatter(o["end_x"], o["end_y"], ax=ax, s=110, color="#bbb",
                  edgecolors="k", zorder=3)
    gx = res["goal_x"]
    ax.annotate("SHOOT?", (gx, 34.0), xytext=(gx - (12 if gx > 52.5 else -12), 34.0),
                ha="center", fontsize=10, fontweight="bold", color="#555",
                arrowprops=dict(arrowstyle="->", color="#555"))
    p.scatter(ax_, ay, ax=ax, s=260, color="gold", edgecolors="k", marker="o",
              label="on the ball", zorder=5)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(title + "\nGrey arrows = pass options; is any of them (or SHOOT) best?",
                 fontsize=11)
    fig.savefig(out, dpi=90, bbox_inches="tight")
    matplotlib.pyplot.close(fig)


def main():
    cache_utils.require_cache_dir()
    pool = []
    for _, d in cache_utils.iter_caches_checked():
        for r in d["recs"]:
            if r["sd"] >= SD_GATE:
                r["game_id"] = d["game_id"]
                pool.append(r)
    ds = np.array([r["delta"] for r in pool])
    lo, hi = np.quantile(ds, [1 / 3, 2 / 3])

    def bucket(r):
        ax_, ay = r["res"]["actor_xy"]
        dist = float(np.hypot(r["res"]["goal_x"] - ax_, 34 - ay))
        strat = "low" if r["delta"] <= lo else ("med" if r["delta"] < hi else "high")
        return (strat, r["res"]["a_star"]["type"], "near" if dist <= 20 else "far")

    groups = {}
    for r in pool:
        groups.setdefault(bucket(r), []).append(r)
    rng = random.Random(7)
    picks, gi = [], 0
    keys = sorted(groups)
    while len(picks) < min(N, len(pool)):
        g = groups[keys[gi % len(keys)]]
        gi += 1
        if g:
            picks.append(g.pop(rng.randrange(len(g))))

    os.makedirs("spot_check", exist_ok=True)
    rows = []
    for n, r in enumerate(sorted(picks, key=lambda r: (r["game_id"], r["idx"])), 1):
        res = r["res"]
        name = f"q{n:02d}_{r['game_id']}_i{r['idx']}.png"
        blind_map(res, f"Q{n:02d}  {r['player']}  {r['minute']}:{r['second']:02d}",
                  os.path.join("spot_check", name))
        a = res["a_star"]
        pass_evs = [o["ev"] for o in res["options"] if o["type"] == "pass"]
        runner_up = max([o["ev"] for o in res["options"] + [res["human"]]
                         if o is not a] or [float("nan")])
        rows.append(dict(
            q=n, map_file=name, game_id=r["game_id"], idx=r["idx"],
            event_uuid=r.get("event_uuid", ""), stratum=bucket(r)[0],
            a_star=a["type"],
            a_star_end=("" if a["type"] != "pass"
                        else f"({a['end_x']:.0f},{a['end_y']:.0f})"),
            a_star_ev=round(float(a["ev"]), 4),
            margin=round(float(a["ev"] - runner_up), 4),
            human=r["took"], delta=round(float(r["delta"]), 4),
            n_pass_options=len(pass_evs)))
    with open(os.path.join("spot_check", "answer_key.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} blind maps to spot_check/ + answer_key.csv")


if __name__ == "__main__":
    main()
