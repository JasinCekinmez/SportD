"""Cull <all_events>/ into <culled>/: pool every scored decision, apply the sd
floor, compute GLOBAL delta tercile edges, dedupe <10s bursts per game, keep up
to 50 per stratum ranked by sd, and copy the image pairs over with rank prefixes.

The tercile edges are per-benchmark: they are recomputed here and written to
<culled>/tercile_edges.json so make_manifest.py records the edges this cull
actually used rather than a constant that may have drifted. Every selected
image must exist; a cull that describes files it never copied is a failure.
"""
import json, os, shutil
from pathlib import Path
import numpy as np
import bench_config
from cache_utils import iter_caches_checked, require_cache_dir

ALL_EVENTS = Path(bench_config.ALL_EVENTS)   # rendered image pairs (score_render_game.py)
CULLED = Path(bench_config.CULLED)           # this stage's output

# 0.01 keeps ~18% of scored events on the honest post-fix EV scale -- the same
# keep-rate the original 0.02 floor gave on the inflated pre-fix scale.
SD_FLOOR = 0.01
CAP = 50
DEDUP_S = 10

require_cache_dir()
if not ALL_EVENTS.is_dir():
    raise SystemExit(f"missing {ALL_EVENTS} -- run driver.py first; nothing to cull")
shutil.rmtree(CULLED, ignore_errors=True)
print(bench_config.describe())
copied = missing_imgs = 0

allrecs = []
for _, d in iter_caches_checked():
    for r in d["recs"]:
        r["folder"] = d["folder"]
        allrecs.append(r)

gated = [r for r in allrecs if r["sd"] >= SD_FLOOR]
ds = np.array([r["delta"] for r in gated])
if len(ds) == 0:
    raise SystemExit("no cache records pass the sd floor")
lo, hi = np.quantile(ds, [1 / 3, 2 / 3])
pass_sds = [r["sd"] for r in allrecs if r.get("type") == "pass"]
print(f"pool: {len(allrecs)} scored events | gated sd>={SD_FLOOR}: {len(gated)} "
      f"({len(gated)/max(len(allrecs),1):.0%})")
print(f"global delta tercile edges: low <= {lo:.4f} < medium < {hi:.4f} <= high")
print(f"delta==0 share of gated pool: {(ds == 0).mean():.0%}")
if pass_sds:
    qs = np.quantile(np.array(pass_sds), [0.1, 0.5, 0.9])
    print(f"pass-only sd diagnostic: n={len(pass_sds)} "
          f"p10={qs[0]:.4f} median={qs[1]:.4f} p90={qs[2]:.4f}")


def stratum(d):
    if d <= lo:
        return "low_vaep"
    return "medium_vaep" if d < hi else "high_vaep"


by_game = {}
for r in gated:
    by_game.setdefault(r["folder"], []).append(r)

tot = {"low_vaep": 0, "medium_vaep": 0, "high_vaep": 0}
for folder, rs in sorted(by_game.items()):
    rs.sort(key=lambda r: (r["minute"], r["second"]))
    kept = []
    for r in rs:                      # collapse <10s bursts, keep the higher-sd one
        t = r["minute"] * 60 + r["second"]
        if kept and t - (kept[-1]["minute"] * 60 + kept[-1]["second"]) < DEDUP_S:
            if r["sd"] > kept[-1]["sd"]:
                kept[-1] = r
        else:
            kept.append(r)
    counts = {}
    for s in ("low_vaep", "medium_vaep", "high_vaep"):
        sel = sorted([r for r in kept if stratum(r["delta"]) == s],
                     key=lambda r: -r["sd"])[:CAP]
        od = CULLED / folder / s
        od.mkdir(parents=True, exist_ok=True)
        for rank, r in enumerate(sel, 1):
            for kind in ("action_map", "player_map"):
                src = ALL_EVENTS / folder / f"{r['prefix']}_{kind}.png"
                if src.exists():
                    shutil.copy2(src, od / f"r{rank:02d}_{r['prefix']}_{kind}.png")
                    copied += 1
                else:
                    missing_imgs += 1
        counts[s] = len(sel)
        tot[s] += len(sel)
    print(f"{folder:22s} low={counts['low_vaep']:3d} med={counts['medium_vaep']:3d} "
          f"high={counts['high_vaep']:3d}  (deduped {len(rs)-len(kept)})")

print(f"\ntotals: low={tot['low_vaep']} med={tot['medium_vaep']} high={tot['high_vaep']}")
print(f"images: {copied} copied, {missing_imgs} missing from {ALL_EVENTS}")

CULLED.mkdir(parents=True, exist_ok=True)
with open(bench_config.TERCILE_EDGES_PATH, "w") as f:
    json.dump({"bench": bench_config.BENCH, "sd_floor": SD_FLOOR, "cap": CAP,
               "dedup_seconds": DEDUP_S, "delta_tercile_lo": float(lo),
               "delta_tercile_hi": float(hi), "n_pool": len(allrecs),
               "n_gated": len(gated)}, f, indent=1)
print(f"wrote {bench_config.TERCILE_EDGES_PATH}")

if missing_imgs:
    raise SystemExit(f"{missing_imgs} selected image(s) are missing from {ALL_EVENTS} -- "
                     f"re-run driver.py for the affected games (do not report success)")
