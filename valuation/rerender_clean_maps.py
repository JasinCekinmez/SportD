"""Re-render every annotator player map clean + correctly oriented.

    python rerender_clean_maps.py [--jobs N] [--dry-run]

Clean = no side panels, no on-ball name callout (the name stays in the title),
        gold star kept.

Orientation is the ORIGINAL action frame -- unchanged from the maps that came
before. An arrow and the title state which way the on-ball team attacks. Two
alternatives were tried and set aside: normalizing every map to attack
left->right (consistent maps, but no better against video), and rotating to the
broadcast camera's view (see camera.py -- validated, but unverified against
actual video, so not wired in).

Rewrites, in place: stimuli/**/<base>_player_map.png and its .csv
sidecar, plus annotation_template.csv. Action maps are deliberately NOT touched.

Letters are assigned by sorting on x, so flipping a map reverses its letters.
That is safe only while no jersey numbers have been filled in -- the script
refuses to run if it finds any.
"""
import argparse, csv, glob, os, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings("ignore")
import bench_config  # before MPLCONFIGDIR: the cache dir is per-benchmark
os.environ.setdefault("MPLCONFIGDIR", os.path.join(bench_config.LOGS, "mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib; matplotlib.use("Agg")

import cache_utils
import pipeline as P
import render_maps as R
from rerender_annotation_maps import map_base, record_for_path, write_sidecar_csvs

FIELDS = ["game", "stratum", "map_file", "clip_id", "event_uuid",
          "on_ball_player", "clock", "letter", "team", "team_name",
          "x", "y", "jersey", "visibility", "notes"]


def guard_no_annotations():
    """Refuse to renumber letters if any jersey answer already exists."""
    filled = []
    for path in glob.glob(os.path.join(bench_config.ANNOTATION, "**", "*_player_map.csv"), recursive=True):
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                if (row.get("number") or row.get("jersey") or "").strip():
                    filled.append(path)
                    break
    if os.path.exists(bench_config.TEMPLATE):
        with open(bench_config.TEMPLATE, newline="") as fh:
            for row in csv.DictReader(fh):
                if (row.get("jersey") or "").strip():
                    filled.append(bench_config.TEMPLATE)
                    break
    if filled:
        raise SystemExit(
            f"ABORT: {len(filled)} file(s) already contain jersey answers, and "
            f"re-orienting reverses the letter order.\n  e.g. {filled[:3]}\n"
            "Remap those answers first, or they will silently mis-key.")


def render_game(cache_path, dry_run=False):
    """Re-render one game's player maps. Returns (folder, n, template_rows)."""
    d = cache_utils.load_cache_checked(cache_path)
    folder = d["folder"]
    targets = sorted(glob.glob(
        os.path.join(bench_config.ANNOTATION, folder, "*", "*_player_map.png")))
    if not targets:
        return folder, 0, [], 0, []

    loader = P.make_loader()
    games = loader.games(P.COMP_ID, P.SEASON_ID)
    g = games[games.game_id == d["game_id"]].iloc[0]
    fa, ev = P.load_actions(loader, g, with_events=True)
    fa = fa.merge(ev[["event_id", "visible_area_360"]],
                  left_on="original_event_id", right_on="event_id", how="left")
    team_names = [n for n in ev.team_name.dropna().unique()]
    weak = []

    by_prefix = {r["prefix"]: r for r in d["recs"]}
    by_base = {map_base(r): r for r in d["recs"]}

    rows, n, flipped_n = [], 0, 0
    for path in targets:
        r, clip_id = record_for_path(path, by_prefix, by_base)
        if r is None:
            continue
        va = fa.loc[r["idx"]].visible_area_360
        header = (f"{r['player_full']}  ({r['team']})  "
                  f"{r['minute']}:{r['second']:02d}")

        if dry_run:
            labelled = []
        else:
            # rotate180=False -> the original action frame, untouched
            labelled, _attacks_right = R.player_map_clean(
                r["res"], va, header, path, rotate180=False)
        n += 1

        t_name = r["team"]
        o_name = next((x for x in team_names if x != t_name), "?")
        by_role = {"T": t_name, "O": o_name}
        stratum = os.path.basename(os.path.dirname(path))
        map_file = os.path.basename(path)
        for letter, role, (x, y) in labelled:
            rows.append(dict(
                game=folder, stratum=stratum, map_file=map_file,
                clip_id=clip_id, event_uuid=r.get("event_uuid", ""),
                on_ball_player=r["player_full"],
                clock=f"{r['minute']}:{r['second']:02d}",
                letter=letter, team=role, team_name=by_role[role],
                x=round(float(x)), y=round(float(y)),
                jersey="", visibility="", notes=""))
    return folder, n, rows, flipped_n, weak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true",
                    help="count what would change; write nothing")
    args = ap.parse_args()

    t0 = time.time()
    cache_utils.require_cache_dir()
    guard_no_annotations()

    caches = sorted(glob.glob(bench_config.CACHE_GLOB))
    print(f"{len(caches)} game caches; jobs={args.jobs}"
          f"{'  [DRY RUN]' if args.dry_run else ''}", flush=True)

    all_rows, total, flipped = [], 0, 0
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(render_game, c, args.dry_run): c for c in caches}
        for fut in as_completed(futs):
            folder, n, rows, fl, weak = fut.result()
            all_rows.extend(rows)
            total += n
            flipped += fl
            if n:
                print(f"  {folder:16s} {n:4d} maps  [{time.time()-t0:.0f}s]",
                      flush=True)

    print(f"\n{total} player maps re-rendered in the original action frame")

    if args.dry_run:
        print("dry run: no files written")
        return

    all_rows.sort(key=lambda r: (r["game"], r["stratum"], r["map_file"], r["letter"]))
    with open(bench_config.TEMPLATE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    sidecars = write_sidecar_csvs(all_rows)

    print(f"wrote {bench_config.TEMPLATE} ({len(all_rows)} rows)")
    print(f"wrote {sidecars} per-map CSV sidecars")
    print(f"done in {time.time()-t0:.0f}s  (action maps untouched)")


if __name__ == "__main__":
    main()
