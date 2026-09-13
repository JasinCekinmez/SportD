"""Before/after report across cache eras (read-only).

    python compare_stacks.py caches_jul3_pre_fix caches_jul9_sumpenalty caches

Joins records by (game_id, idx) and reports, per era: pool size, delta
distribution, a*-type mix, sd-gate size; and pairwise vs the LAST era given:
a*-change rate and top-Δ-tercile overlap on the common event set.
"""
import glob
import os
import pickle
import sys

import numpy as np

# sd floors are era-specific: the pre-fix stacks had inflated EV spreads, so
# their benchmarks were gated at 0.02; the honest-scale benchmark uses 0.01.
SD_FLOORS = {"caches_jul3_pre_fix": 0.02, "caches_jul9_sumpenalty": 0.02,
             "caches": 0.01}
DEFAULT_FLOOR = 0.01


def load_era(path):
    recs = {}
    for p in sorted(glob.glob(os.path.join(path, "*.pkl"))):
        d = pickle.load(open(p, "rb"))
        for r in d["recs"]:
            a = r["res"]["a_star"]
            atype = "shot" if a["type"].startswith("shot") else "pass"
            key = (int(d["game_id"]), int(r["idx"]))
            recs[key] = dict(delta=float(r["delta"]), sd=float(r["sd"]),
                             atype=atype,
                             aend=(round(float(a.get("end_x", -1)), 1),
                                   round(float(a.get("end_y", -1)), 1)))
    return recs


def era_summary(name, recs):
    floor = SD_FLOORS.get(os.path.basename(name.rstrip("/")), DEFAULT_FLOOR)
    ds = np.array([r["delta"] for r in recs.values()])
    gated = [r for r in recs.values() if r["sd"] >= floor]
    gd = np.array([r["delta"] for r in gated])
    shoot = np.mean([r["atype"] == "shot" for r in gated]) if gated else 0.0
    print(f"\n== {name}: {len(recs)} scored, {len(gated)} gated (sd>={floor})")
    print(f"   delta mean={ds.mean():.4f} p50={np.median(ds):.4f} p90={np.quantile(ds, .9):.4f}")
    if len(gd):
        lo, hi = np.quantile(gd, [1 / 3, 2 / 3])
        print(f"   gated tercile edges lo={lo:.4f} hi={hi:.4f}  "
              f"delta==0 share={np.mean(gd == 0):.1%}  a*=shoot share={shoot:.1%}")


def pairwise(name_a, a, name_b, b):
    common = sorted(set(a) & set(b))
    if not common:
        print(f"\n-- {name_a} vs {name_b}: no common events")
        return
    changed = 0
    for k in common:
        ra, rb = a[k], b[k]
        if ra["atype"] != rb["atype"]:
            changed += 1
        elif ra["atype"] == "pass" and np.hypot(ra["aend"][0] - rb["aend"][0],
                                                ra["aend"][1] - rb["aend"][1]) > 2.0:
            changed += 1
    da = np.array([a[k]["delta"] for k in common])
    db = np.array([b[k]["delta"] for k in common])
    top_a = {k for k, d in zip(common, da) if d >= np.quantile(da, 2 / 3)}
    top_b = {k for k, d in zip(common, db) if d >= np.quantile(db, 2 / 3)}
    jac = len(top_a & top_b) / max(len(top_a | top_b), 1)
    print(f"\n-- {name_a} -> {name_b}  ({len(common)} common events)")
    print(f"   a* changed: {changed / len(common):.1%}   "
          f"delta corr={np.corrcoef(da, db)[0, 1]:.3f}   "
          f"top-tercile Jaccard={jac:.3f}")


def main():
    paths = sys.argv[1:] or ["caches_jul3_pre_fix", "caches_jul9_sumpenalty", "caches"]
    eras = [(p, load_era(p)) for p in paths if os.path.isdir(p)]
    for name, recs in eras:
        era_summary(name, recs)
    final_name, final = eras[-1]
    for name, recs in eras[:-1]:
        pairwise(name, recs, final_name, final)


if __name__ == "__main__":
    main()
