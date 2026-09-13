"""Render the roster-panel map alongside each clean player map.

    python build_roster_maps.py [--jobs N]

The annotator gets two PNGs per decision:
  <base>_player_map.png  - clean: pitch, lettered dots, gold star
  <base>_roster_map.png  - the same moment WITH the squad panels, so the jersey
                           they answer with can be checked against the players
                           actually on the pitch at that minute

Both are rendered from the same cached freeze-frame and the same letter
assignment, so the dots agree exactly. Rendered (not copied from an older
commit) so the two always share one colour scheme -- see render_maps.ON_BALL /
render_maps.OPPONENT.
"""
import argparse, glob, os, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")
import bench_config  # before MPLCONFIGDIR: the cache dir is per-benchmark
os.environ.setdefault("MPLCONFIGDIR", os.path.join(bench_config.LOGS, "mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib; matplotlib.use("Agg")

import cache_utils
import pipeline as P
import render_maps as R
from rerender_annotation_maps import map_base, record_for_path, load_rosters

SUFFIX = "_player_map.png"


def render_game(cache_path):
    d = cache_utils.load_cache_checked(cache_path)
    folder = d["folder"]
    targets = sorted(glob.glob(
        os.path.join(bench_config.ANNOTATION, folder, "*", "*" + SUFFIX)))
    if not targets:
        return folder, 0

    loader = P.make_loader()
    games = loader.games(P.COMP_ID, P.SEASON_ID)
    g = games[games.game_id == d["game_id"]].iloc[0]
    fa, ev = P.load_actions(loader, g, with_events=True)
    fa = fa.merge(ev[["event_id", "visible_area_360"]],
                  left_on="original_event_id", right_on="event_id", how="left")

    by_prefix = {r["prefix"]: r for r in d["recs"]}
    by_base = {map_base(r): r for r in d["recs"]}

    n = 0
    for path in targets:
        r, _clip = record_for_path(path, by_prefix, by_base)
        if r is None:
            continue
        va = fa.loc[r["idx"]].visible_area_360

        rosters = load_rosters(d["game_id"], r["minute"], r["second"])
        t_name = r["team"]
        o_name = next(nm for nm in rosters if nm != t_name)
        rr = ((f"T = {t_name} (on pitch)", rosters[t_name]),
              (f"O = {o_name} (on pitch)", rosters[o_name]))

        header = (f"ANNOTATOR MAP  —  {r['player_full']}  "
                  f"{r['minute']}:{r['second']:02d}")
        out = path[:-len(SUFFIX)] + "_roster_map.png"
        R.player_map(r["res"], r["player_full"], va, header, out, rosters=rr)
        n += 1
    return folder, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    cache_utils.require_cache_dir()
    caches = sorted(glob.glob(bench_config.CACHE_GLOB))

    total = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(render_game, c) for c in caches]
        for fut in as_completed(futs):
            folder, n = fut.result()
            total += n
            if n:
                print(f"  {folder:16s} {n:4d} roster maps  [{time.time()-t0:.0f}s]",
                      flush=True)

    print(f"\nrendered {total} roster maps in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
