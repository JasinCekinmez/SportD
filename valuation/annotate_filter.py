"""Filter <culled>/ into <filtered>/ using a mechanism-based rule instead of raw geometry.

Rule: keep all shots and all forward/short passes. Drop a pass ONLY when it is
geometrically 'weird' (backward, or longer than MAX_PASS_DIST) AND the model's
recommended alternative (a_star) is itself a pass. Rationale: VAEP's short horizon
only makes the label shaky when it's preferring a marginally-higher-EV pass over a
safe one; when the recommended alternative is a SHOT, the item is genuine evaluation
(shots resolve immediately, no myopia), so we keep it regardless of pass geometry.

Re-runnable; the output folder is wiped first. Paths come from bench_config."""
import glob, os, pickle, shutil
import bench_config
from cache_utils import iter_caches_checked, require_cache_dir

MAX_PASS_DIST = 30.0   # meters; a pass is 'long' beyond this
DROP_BACKWARD = True   # treat backward passes as 'weird'
DROP_LONG = True       # treat long passes as 'weird'

recs = {}
require_cache_dir()
for _, d in iter_caches_checked():
    for r in d["recs"]:
        recs[(d["folder"], r["prefix"])] = r

def pass_geom(r):
    sx, sy = r["res"]["actor_xy"]
    ex, ey = r["res"]["human"]["end_x"], r["res"]["human"]["end_y"]
    dirn = 1 if r["res"]["goal_x"] > 50 else -1
    return dirn * (ex - sx), ((ex - sx) ** 2 + (ey - sy) ** 2) ** 0.5

def keep(r):
    if r["type"] != "pass":
        return True                                   # shots stay
    fwd, dist = pass_geom(r)
    weird = (DROP_BACKWARD and fwd < 0) or (DROP_LONG and dist > MAX_PASS_DIST)
    if weird and r["res"]["a_star"]["type"] == "pass":
        return False                                  # myopia-vulnerable -> drop
    return True                                       # forward/short, or optimal==shot

stats = {"kept_shot": 0, "kept_fwd_pass": 0, "kept_weird_shotopt": 0,
         "drop_back_passopt": 0, "drop_long_passopt": 0}
if not os.path.isdir(bench_config.CULLED):
    raise SystemExit(f"missing {bench_config.CULLED} -- run cull.py first")
shutil.rmtree(bench_config.FILTERED, ignore_errors=True)

for folder in sorted(os.listdir(bench_config.CULLED)):
    fp = os.path.join(bench_config.CULLED, folder)
    if not os.path.isdir(fp):
        continue
    for strat in ("low_vaep", "medium_vaep", "high_vaep"):
        sp = os.path.join(fp, strat)
        if not os.path.isdir(sp):
            continue
        survivors = []
        for fn in sorted(os.listdir(sp)):
            if not fn.endswith("_action_map.png"):
                continue
            core = fn[4:-len("_action_map.png")]
            r = recs[(folder, core)]
            if keep(r):
                survivors.append((core, r))
                if r["type"] == "shot":
                    stats["kept_shot"] += 1
                else:
                    fwd, dist = pass_geom(r)
                    if (fwd < 0) or (dist > MAX_PASS_DIST):
                        stats["kept_weird_shotopt"] += 1
                    else:
                        stats["kept_fwd_pass"] += 1
            else:
                fwd, dist = pass_geom(r)
                stats["drop_long_passopt" if dist > MAX_PASS_DIST else "drop_back_passopt"] += 1
        if not survivors:
            continue
        survivors.sort(key=lambda cr: -cr[1]["sd"])
        od = os.path.join(bench_config.FILTERED, folder, strat)
        os.makedirs(od, exist_ok=True)
        for rank, (core, r) in enumerate(survivors, 1):
            for kind in ("action_map", "player_map"):
                m = glob.glob(os.path.join(sp, f"*_{core}_{kind}.png"))
                if m:
                    shutil.copy2(m[0], os.path.join(od, f"r{rank:02d}_{core}_{kind}.png"))

kept = stats["kept_shot"] + stats["kept_fwd_pass"] + stats["kept_weird_shotopt"]
print("MECHANISM-BASED ANNOTATION FILTER")
print(f"  kept total: {kept}")
print(f"    shots ................................. {stats['kept_shot']}")
print(f"    forward/short passes ................. {stats['kept_fwd_pass']}")
print(f"    backward/long passes, optimal==SHOOT . {stats['kept_weird_shotopt']}  (retained on purpose)")
print(f"  dropped (weird pass & optimal==pass): "
      f"backward={stats['drop_back_passopt']}  long={stats['drop_long_passopt']}")
