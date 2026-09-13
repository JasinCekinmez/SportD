"""Run score_render_game.py for every game of the evaluated World Cup, in parallel,
resumable. Logs to <logs>/<id>.log.

SDB_BENCH=men (default) runs WC-2022; SDB_BENCH=women runs WWC-2023. See
bench_config.py for the paths and ids each selects. A game is skipped only when
its cache exists AND was scored with the current stack; a stale cache (after a
retrain) is re-scored, so the caches can never silently lag the stack.
"""
import json, os, pickle, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import bench_config
import cache_utils
import pipeline as P

PY = sys.executable
# Resolve every path from the repo, never the cwd, and run the children from the repo root.
REPO = bench_config.REPO
CACHES = Path(bench_config.CACHES)
LOGS = Path(bench_config.LOGS)
SCRIPT = Path(__file__).resolve().parent / "score_render_game.py"

code = bench_config.team_code

matches = json.load(open(os.path.join(P.DATA_ROOT, "matches", str(P.COMP_ID), f"{P.SEASON_ID}.json")))
matches.sort(key=lambda m: (m["match_date"], m.get("kick_off") or ""))
seen, tasks = {}, []
for m in matches:
    h = m["home_team"]["home_team_name"]
    a = m["away_team"]["away_team_name"]
    pair = frozenset((h, a))
    seen[pair] = seen.get(pair, 0) + 1
    folder = f"{code(h)}_{code(a)}_GAME" + ("" if seen[pair] == 1 else f"_{seen[pair]}")
    tasks.append((int(m["match_id"]), folder))

LOGS.mkdir(exist_ok=True)
(LOGS / "mplconfig").mkdir(parents=True, exist_ok=True)
CACHES.mkdir(exist_ok=True)

STACK_HASH = cache_utils.stack_hash()


def cached_with_current_stack(gid):
    p = CACHES / f"{gid}.pkl"
    if not p.exists():
        return False
    try:
        return pickle.load(open(p, "rb")).get("stack_hash") == STACK_HASH
    except Exception:
        return False                      # unreadable / truncated -> redo


todo = [(gid, f) for gid, f in tasks if not cached_with_current_stack(gid)]
print(bench_config.describe(), flush=True)
print(f"{len(tasks)} games, {len(tasks)-len(todo)} already cached with this stack, "
      f"{len(todo)} to run", flush=True)

env = dict(os.environ, OMP_NUM_THREADS="2",
           MPLCONFIGDIR=str(LOGS / "mplconfig"))


def run(gid, folder):
    with open(LOGS / f"{gid}.log", "w") as lg:
        rc = subprocess.run([PY, str(SCRIPT), str(gid), folder],
                            stdout=lg, stderr=subprocess.STDOUT,
                            cwd=REPO, env=env).returncode
    return gid, folder, rc


t0 = time.time()
done = failed = 0
# 4 by default. Under SLURM, set SDB_JOBS to the allocation's cpus-per-task: each
# game is one single-threaded child, so throughput scales with the cores granted.
JOBS = int(os.environ.get("SDB_JOBS", "4"))
print(f"workers: {JOBS}", flush=True)
with ThreadPoolExecutor(max_workers=JOBS) as ex:
    futs = [ex.submit(run, gid, f) for gid, f in todo]
    for fut in as_completed(futs):
        gid, folder, rc = fut.result()
        done += 1
        failed += rc != 0
        print(f"[{done}/{len(todo)}] {folder} "
              f"{'OK' if rc == 0 else f'FAILED rc={rc}'}  ({time.time()-t0:.0f}s elapsed)",
              flush=True)

print(f"driver finished: {done-failed} ok, {failed} failed, "
      f"{(time.time()-t0)/60:.0f} min total", flush=True)
if failed:
    sys.exit(f"{failed} game(s) failed -- see {LOGS}/; caches are incomplete")
