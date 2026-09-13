"""Re-render annotation maps with frame-correct player maps and simple filenames.

    python rerender_annotation_maps.py

Note: the x/y columns in annotation_template.csv are ACTION-frame (SPADL)
coordinates -- the player_map is rendered in the same frame as the action_map,
with the attack direction stated in the map title. Re-join returned
annotations by clip_id/event_uuid + nearest (x,y) in this frame.
"""
import csv, glob, json, os, pickle, shutil, time, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")

import bench_config
import cache_utils
import pipeline as P
import render_maps as R


def _clock_seconds(value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    minute, second = str(value).split(":", 1)
    return int(minute) * 60 + int(second)


def _on_pitch(player, clock):
    for pos in player.get("positions") or []:
        start = _clock_seconds(pos.get("from")) or 0
        end = _clock_seconds(pos.get("to"))
        if start <= clock and (end is None or clock < end):
            return True
    return False


def _position_at(player, clock):
    positions = player.get("positions") or []
    for pos in positions:
        start = _clock_seconds(pos.get("from")) or 0
        end = _clock_seconds(pos.get("to"))
        if clock is not None and start <= clock and (end is None or clock < end):
            return pos.get("position", "")
    return positions[0].get("position", "") if positions else ""


POS_ABBREV = {
    "Goalkeeper": "GK",
    "Right Back": "RB",
    "Right Center Back": "RCB",
    "Center Back": "CB",
    "Left Center Back": "LCB",
    "Left Back": "LB",
    "Right Wing Back": "RWB",
    "Left Wing Back": "LWB",
    "Right Defensive Midfield": "RDM",
    "Center Defensive Midfield": "CDM",
    "Left Defensive Midfield": "LDM",
    "Right Midfield": "RM",
    "Right Center Midfield": "RCM",
    "Center Midfield": "CM",
    "Left Center Midfield": "LCM",
    "Left Midfield": "LM",
    "Right Attacking Midfield": "RAM",
    "Center Attacking Midfield": "CAM",
    "Left Attacking Midfield": "LAM",
    "Right Wing": "RW",
    "Left Wing": "LW",
    "Right Center Forward": "RCF",
    "Center Forward": "CF",
    "Left Center Forward": "LCF",
}


def _pos_abbrev(position):
    return POS_ABBREV.get(position, position)


def load_rosters(game_id, minute=None, second=0):
    """team_name -> [(jersey, full name, position), ...] for players on pitch then."""
    clock = None if minute is None else int(minute) * 60 + int(second)
    out = {}
    lineups = os.path.join(P.DATA_ROOT, "lineups", f"{game_id}.json")
    for team in json.load(open(lineups)):
        played = [p for p in team["lineup"] if p.get("positions")]
        active = [p for p in played if clock is not None and _on_pitch(p, clock)]
        squad = active or played
        out[team["team_name"]] = sorted(
            [(p.get("jersey_number"), p.get("player_nickname") or p["player_name"],
              _pos_abbrev(_position_at(p, clock)))
             for p in squad],
            key=lambda x: (999 if x[0] is None else int(x[0]), x[1]),
        )
    return out


def _slug(value):
    # Apostrophes are legal in POSIX filenames but hostile to shell globbing, and
    # every women's StatsBomb team name carries one ("Spain Women's").
    bad = set('/\\:*?"<>|\'')
    return "".join(ch for ch in str(value).replace(" ", "") if ch not in bad)


def map_base(record):
    # The gender suffix is dropped so the women's names match the men's
    # convention (040m55_Argentina_Fernandez, not 002m53_SpainWomen's_Conca).
    # The full StatsBomb name is still carried in the CSV team_name column.
    team = bench_config.strip_gender_suffix(record["team"])
    return (f"{int(record['minute']):03d}m{int(record['second']):02d}_"
            f"{_slug(team)}_{_slug(record['player'])}")


def old_core_from_player_map(path):
    name = os.path.basename(path)
    if not name.endswith("_player_map.png"):
        return None
    stem = name[:-len("_player_map.png")]
    if stem.startswith("r") and "_" in stem:
        return stem.split("_", 1)[1]
    return None


def record_for_path(path, by_prefix, by_base):
    core = old_core_from_player_map(path)
    if core is not None:
        return by_prefix.get(core), core
    name = os.path.basename(path)
    base = name[:-len("_player_map.png")]
    rec = by_base.get(base)
    return rec, rec["prefix"] if rec is not None else None


def action_header(r):
    return (f"{r['player']} ({r['team']})  {r['minute']}:{r['second']:02d}  |  "
            f"human: {r['took']}  |  a*: {r['optimal']}  |  "
            f"Delta={r['delta']:.3f}  |  sd={r['sd']:.3f}")


def write_sidecar_csvs(template_rows):
    """Write one old-compatible CSV next to each player map."""
    for old in glob.glob(os.path.join(bench_config.ANNOTATION, "**", "*_player_map.csv"), recursive=True):
        os.remove(old)

    by_map = {}
    for row in template_rows:
        key = (row["game"], row["stratum"], row["map_file"])
        by_map.setdefault(key, []).append(row)

    fields = ["letter", "team", "team_name", "x", "y", "number"]
    written = 0
    for (game, stratum, map_file), rows in sorted(by_map.items()):
        csv_path = os.path.join(
            bench_config.ANNOTATION, game, stratum,
            map_file[:-len(".png")] + ".csv" if map_file.endswith(".png") else map_file + ".csv",
        )
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    "letter": row["letter"],
                    "team": row["team"],
                    "team_name": row["team_name"],
                    "x": row["x"],
                    "y": row["y"],
                    "number": row.get("jersey", ""),
                })
        written += 1
    return written


def main():
    t0 = time.time()
    cache_utils.require_cache_dir()
    loader = P.make_loader()
    games = loader.games(P.COMP_ID, P.SEASON_ID)
    grow = {int(r.game_id): r for _, r in games.iterrows()}

    done, skipped = 0, 0
    template_rows = []
    for _, d in cache_utils.iter_caches_checked():
        folder = d["folder"]
        targets = glob.glob(os.path.join(bench_config.ANNOTATION, folder, "*", "*_player_map.png"))
        if not targets:
            continue
        by_prefix = {r["prefix"]: r for r in d["recs"]}
        by_base = {map_base(r): r for r in d["recs"]}
        fa, ev = P.load_actions(loader, grow[d["game_id"]], with_events=True)
        fa = fa.merge(ev[["event_id", "visible_area_360"]],
                      left_on="original_event_id", right_on="event_id", how="left")
        for path in sorted(targets):
            r, clip_id = record_for_path(path, by_prefix, by_base)
            if r is None:
                skipped += 1
                continue
            va = fa.loc[r["idx"]].visible_area_360
            new_base = map_base(r)
            new_player = os.path.join(os.path.dirname(path), new_base + "_player_map.png")
            new_action = os.path.join(os.path.dirname(path), new_base + "_action_map.png")
            old_action = path[:-len("_player_map.png")] + "_action_map.png"

            rosters = load_rosters(d["game_id"], r["minute"], r["second"])
            t_name = r["team"]
            o_name = next(n for n in rosters if n != t_name)
            rr = ((f"T = {t_name} (on pitch)", rosters[t_name]),
                  (f"O = {o_name} (on pitch)", rosters[o_name]))

            player_header = f"ANNOTATOR MAP  —  {r['player_full']}  {r['minute']}:{r['second']:02d}"
            labelled = R.player_map(r["res"], r["player_full"], va, player_header,
                                    new_player, rosters=rr)
            R.action_map(r["res"], P.short_name, action_header(r), new_action)

            if old_action != new_action and os.path.exists(old_action):
                os.remove(old_action)
            if path != new_player and os.path.exists(path):
                os.remove(path)

            stratum = os.path.basename(os.path.dirname(path))
            map_file = os.path.basename(new_player)
            team_by_role = {"T": t_name, "O": o_name}
            for letter, role, (x, y) in labelled:
                template_rows.append(dict(
                    game=folder,
                    stratum=stratum,
                    map_file=map_file,
                    clip_id=clip_id,
                    event_uuid=r.get("event_uuid", ""),
                    on_ball_player=r["player_full"],
                    clock=f"{r['minute']}:{r['second']:02d}",
                    letter=letter,
                    team=role,
                    team_name=team_by_role[role],
                    x=round(float(x)),
                    y=round(float(y)),
                    jersey="",
                    visibility="",
                    notes="",
                ))
            done += 1
        print(f"{folder}: {len(targets)} map pairs  ({time.time()-t0:.0f}s)", flush=True)

    for extra in glob.glob(os.path.join(bench_config.ANNOTATION, "*", "*", "*prototype*.png")):
        os.remove(extra)

    with open(bench_config.TEMPLATE, "w", newline="") as f:
        fields = ["game", "stratum", "map_file", "clip_id", "event_uuid",
                  "on_ball_player", "clock", "letter", "team", "team_name",
                  "x", "y", "jersey", "visibility", "notes"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(template_rows)

    sidecars = write_sidecar_csvs(template_rows)
    print(f"re-rendered {done} map pairs, {skipped} skipped, {time.time()-t0:.0f}s total")
    print(f"wrote {bench_config.TEMPLATE} with {len(template_rows)} rows")
    print(f"wrote {sidecars} per-map player CSV sidecars")


if __name__ == "__main__":
    main()
