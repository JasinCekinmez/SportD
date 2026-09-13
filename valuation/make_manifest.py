"""Freeze the annotation package: hash every stimulus + the models and
thresholds that produced them, so any later drift is detectable.

    python valuation/make_manifest.py            # men  -> stimuli/MANIFEST.json
    SDB_BENCH=women python valuation/make_manifest.py   # -> women_stimuli/MANIFEST.json

Re-runnable; re-run after any regeneration.
"""
import glob
import hashlib
import json
import os
import pickle
import subprocess
import time

import bench_config
import cache_utils
import pipeline as P

SD_FLOOR = 0.01  # keep in sync with cull.SD_FLOOR
REPO = str(bench_config.REPO)


def tercile_edges():
    """The edges the set on disk was actually stratified with.

    A benchmark that has been frozen pins them in bench_config (the men's set:
    the 2026-07-09 freeze). An unfrozen one reads what its cull recorded.
    Recomputing quantiles here would misreport, since the caches can move after
    the cull that built the folder.
    """
    if bench_config.FROZEN_TERCILES is not None:
        return bench_config.FROZEN_TERCILES
    path = bench_config.TERCILE_EDGES_PATH
    if not os.path.exists(path):
        raise SystemExit(
            f"{path} is missing and {bench_config.BENCH} has no frozen edges in "
            f"bench_config; run cull.py before make_manifest.py")
    d = json.load(open(path))
    return d["delta_tercile_lo"], d["delta_tercile_hi"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(cwd):
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, text=True,
                              capture_output=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main():
    root = bench_config.ANNOTATION
    if not os.path.isdir(root):
        raise SystemExit(f"{root} does not exist; nothing to freeze")
    files = {}
    counts = {}
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*.png"))
                       + glob.glob(os.path.join(root, "*", "*", "*.csv"))):
        rel = os.path.relpath(path, REPO)
        files[rel] = sha256(path)
        if path.endswith(".png"):
            stratum = os.path.basename(os.path.dirname(path))
            counts[stratum] = counts.get(stratum, 0) + 1
    if not files:
        raise SystemExit(f"{root} holds no map PNGs or CSVs; refusing to write an empty manifest")

    for extra in (bench_config.TEMPLATE, bench_config.STACK_PATH):
        if os.path.exists(extra):
            files[os.path.relpath(extra, REPO)] = sha256(extra)

    lo, hi = tercile_edges()

    stack_meta = pickle.load(open(bench_config.STACK_PATH, "rb"))["metadata"]
    manifest = {
        "bench": bench_config.BENCH,
        "created_unix": time.time(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stack_sha256": cache_utils.stack_hash(),
        "stack_metadata": {k: v for k, v in stack_meta.items()
                           if k != "train_game_ids"},
        "thresholds": {"sd_floor": SD_FLOOR, "cap_per_stratum": 50,
                       "dedup_seconds": 10,
                       "delta_tercile_lo": float(lo), "delta_tercile_hi": float(hi)},
        "stratum_counts": counts,
        "n_map_files": sum(counts.values()),
        "git_head_repo": git_head(REPO),
        "git_head_open_data": git_head(os.path.dirname(P.DATA_ROOT)),
        "files": files,
    }
    out = os.path.join(root, "MANIFEST.json")
    with open(out, "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    print(f"{os.path.relpath(out, REPO)}: {len(files)} files hashed, "
          f"strata={counts}, terciles lo={lo:.4f} hi={hi:.4f}")
    print(f"stack={manifest['stack_sha256'][:16]}  repo@{manifest['git_head_repo'][:10]}")


if __name__ == "__main__":
    main()
