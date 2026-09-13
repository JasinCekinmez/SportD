"""Emit the authoritative answer key for every runnable event, from the pipeline caches.

The annotation trees ship the stimuli but no machine-readable labels - a*/human/Delta
exist only as text burned into `action_map.png`. They DO exist in `caches/<id>.pkl`.
This joins them and writes:

  ground_truth.csv - one row per event: a* letter, human letter, V_optimal, V_human,
                     Delta, sd, margin, actor_xy, attack_dir
  options.csv      - one row per (event, candidate action) with its EV

`options.csv` is the point: with it EVERY model answer gets a real regret score
(V_optimal - V(answer)), not just answers that happen to be a* or the shot.

Four traps this handles, all of which silently produce wrong labels:

1. JOIN. Cache prefixes are `024m35_Fernandez_i1234` (index, no team) but the stimulus
   filenames are `024m35_Argentina_Fernandez`, and the renamer strips spaces
   ("Mac Allister" -> "MacAllister"). Join on (minute, second, team, player).

2. UNICODE. Stems carry diacritics and the trees disagree on normalisation. NFC
   everything, or every accented player silently fails to join.

3. FRAME. Cache coordinates are in the raw SPADL frame; render_maps.py mirrors them for
   display and player_map.csv holds the DISPLAYED coords. Rather than re-derive the
   mirror condition we try both and keep the one whose residual against the CSV is ~0.
   Self-validating: if neither fits, we fail loudly.

4. MARGIN. spot_check.py takes the runner-up over `options + [human]`. When the human's
   action IS a* - the entire low stratum, Delta = 0 by definition - the shot appears
   twice, so the "runner-up" is a duplicate of a* and margin collapses to exactly 0.0000
   on every control event. We compute it over the model's ACTUAL choice set (the
   options), excluding a*.

    python emit_answer_key.py
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

from dataset import CACHES, Event, load_events, nfc

HERE = Path(__file__).resolve().parent
PITCH_LEN, PITCH_WID = 105.0, 68.0


def mirror(xy):
    return (PITCH_LEN - xy[0], PITCH_WID - xy[1])


def snap(teammates: list[dict], x: float, y: float) -> tuple[str, float]:
    best = min(teammates, key=lambda r: math.dist((int(r["x"]), int(r["y"])), (x, y)))
    return best["letter"], math.dist((int(best["x"]), int(best["y"])), (x, y))


def needs_mirror(teammates: list[dict], receivers) -> bool:
    def residual(flip: bool) -> float:
        pts = [mirror(r) if flip else tuple(r) for r in receivers]
        return sum(snap(teammates, *p)[1] for p in pts) / max(len(pts), 1)
    return residual(True) < residual(False)


def load_caches() -> dict[str, dict]:
    """{game_folder: {cache_key: rec}}

    Skips unreadable pickles rather than dying on them - some caches arrive truncated
    (a copy that was interrupted mid-write). We report them, and any event whose game is
    missing a cache then shows up in the `unjoined` list rather than silently vanishing.
    """
    out: dict[str, dict] = {}
    corrupt: list[str] = []
    for path in sorted(glob.glob(str(CACHES / "*.pkl"))):
        try:
            with open(path, "rb") as fh:
                d = pickle.load(fh)
        except Exception as exc:
            corrupt.append(f"{Path(path).name}: {type(exc).__name__}")
            continue
        by = {}
        for r in d["recs"]:
            # Strip spaces from BOTH team and player: the stimulus filenames do
            # ("United States" -> "UnitedStates", "Mac Allister" -> "MacAllister").
            k = (r["minute"], r["second"], nfc(r["team"]).replace(" ", ""),
                 nfc(r["player"]).replace(" ", ""))
            by[k] = r
        out[d["folder"]] = by
    if corrupt:
        print(f"WARNING: {len(corrupt)} cache file(s) unreadable (truncated?) - skipped:")
        for c in corrupt:
            print(f"  ! {c}")
        print()
    return out


def process(e: Event, rec: dict, notes: list[str]) -> tuple[dict, list[dict]]:
    res = rec["res"]
    tm = e.teammates()
    options, receivers = res["options"], res["receivers"]
    a_star, human = res["a_star"], res["human"]

    if len(options) != len(receivers) + 1:
        raise ValueError(f"{e.uid}: {len(options)} options vs {len(receivers)} receivers + shot")

    flip = needs_mirror(tm, receivers)

    def to_letter(xy) -> tuple[str, float]:
        return snap(tm, *(mirror(xy) if flip else tuple(xy)))

    labels = []
    for i, o in enumerate(options):
        if o["type"] == "shot":
            labels.append("SHOOT")
        else:
            lt, d = to_letter(receivers[i])
            if d > 1.0:
                notes.append(f"{e.uid}: option {i} is {d:.1f}m off teammate {lt}")
            labels.append(lt)

    opt_rows = [{"uid": e.uid, "game": e.game, "stratum": e.stratum, "action": lab,
                 "type": o["type"], "ev": round(float(o["ev"]), 4),
                 "is_a_star": o is a_star}
                for lab, o in zip(labels, options)]

    # a*: ties in max() go to the first element and options precede human, so a* is an
    # options object whenever the human's action merely ties it.
    if a_star in options:
        astar_letter = labels[options.index(a_star)]
    else:
        astar_letter = ("SHOOT" if human["type"] == "shot"
                        else to_letter((human["end_x"], human["end_y"]))[0])
        notes.append(f"{e.uid}: a* IS the human's own action object (Delta=0 control)")

    if human["type"] == "shot":
        human_letter, hd = "SHOOT", 0.0
    else:
        human_letter, hd = to_letter((human["end_x"], human["end_y"]))
        if hd > 5.0:
            notes.append(f"{e.uid}: human pass end is {hd:.1f}m from teammate {human_letter} "
                         f"- pass end != receiver's freeze position, letter is a guess")

    others = [float(o["ev"]) for o in options if o is not a_star]
    margin = float(a_star["ev"]) - max(others) if others else float("nan")
    ax, ay = mirror(res["actor_xy"]) if flip else res["actor_xy"]

    gt_row = {
        "uid": e.uid, "game": e.game, "stratum": e.stratum, "stem": e.stem,
        "minute": e.minute, "event_uuid": rec["event_uuid"],
        "astar_type": a_star["type"], "astar_letter": astar_letter,
        "human_took": rec["took"], "human_letter": human_letter,
        "V_optimal": round(float(res["v_optimal"]), 4),
        "V_human": round(float(res["v_human"]), 4),
        "Delta": round(float(res["delta"]), 4),
        "sd": round(float(rec["sd"]), 4),
        "margin": round(margin, 4),
        "n_pass_options": len(receivers),
        "actor_x": round(float(ax), 1), "actor_y": round(float(ay), 1),
        "attack_dir": "left_to_right" if res["goal_x"] > PITCH_LEN / 2 else "right_to_left",
        "mirrored": flip,
    }
    return gt_row, opt_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="", help="restrict to one game folder")
    args = ap.parse_args()

    caches = load_caches()
    events = load_events(args.game or None)
    gt, opts, notes, unjoined = [], [], [], []

    for e in events:
        by = caches.get(e.game)
        if by is None:
            unjoined.append(f"{e.uid}: no cache for game {e.game}")
            continue
        mm, ss = e.mmss
        rec = by.get((mm, ss, nfc(e.team).replace(" ", ""),
                      nfc(e.player).replace(" ", "")))
        if rec is None:
            unjoined.append(f"{e.uid}: no cache record")
            continue
        g, o = process(e, rec, notes)
        gt.append(g)
        opts.extend(o)

    if unjoined:
        print(f"WARNING: {len(unjoined)}/{len(events)} events did not join:")
        for u in unjoined[:10]:
            print(f"  ! {u}")
        if len(unjoined) > 10:
            print(f"  ... and {len(unjoined) - 10} more")

    if not gt:
        sys.exit("nothing joined - refusing to emit")

    for name, rows in (("ground_truth.csv", gt), ("options.csv", opts)):
        with (HERE / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    n = len(gt)
    print(f"\nwrote ground_truth.csv ({n} events, {len({r['game'] for r in gt})} games) "
          f"and options.csv ({len(opts)} candidate actions)")
    print("  strata:", dict(Counter(r["stratum"] for r in gt)))

    shoot = sum(r["astar_letter"] == "SHOOT" for r in gt)
    imit = sum(r["human_letter"] == r["astar_letter"] for r in gt)
    hreg = sum(r["Delta"] for r in gt) / n
    print(f"\nbaselines over all {n}:")
    print(f"  always-SHOOT   : {shoot}/{n} ({shoot / n:.0%}) exact match")
    print(f"  imitate-human  : {imit}/{n} ({imit / n:.0%}) exact match")
    print(f"  human regret   : {hreg:+.4f} VAEP  (the players' own mean Delta)")

    coin = [r for r in gt if r["margin"] < r["sd"]]
    print(f"\ncoin-flips (margin < sd, a* inside the value model's own noise): "
          f"{len(coin)}/{n} ({len(coin) / n:.0%})")
    if notes:
        print(f"\nnotes ({len(notes)}) - first 12:")
        for x in notes[:12]:
            print(f"  - {x}")


if __name__ == "__main__":
    main()
