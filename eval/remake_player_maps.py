"""Re-render the player maps WITHOUT the three side boxes and the "ON BALL = <name>" label.

Faithful to SportsDecisionBench/render_maps.py:player_map() - same freeze-frame source,
same mirror reconciliation, same letter assignment (teammates sorted by ascending x get
A,B,C..., then the opponents continue the sequence), same gold star, same on-camera
shading, same colours. The only things removed are:

  * the ANNOTATOR FILLS box          (render_maps.py:194)
  * the two roster boxes             (render_maps.py:197-201)
  * the "ON BALL = <full name>" tag  (render_maps.py:151)

Why this doesn't just call that code: render_maps imports viz -> mplsoccer, and
rerender_annotation_maps pulls the freeze-frames through socceraction from a local
StatsBomb open-data checkout (STATSBOMB_DATA). This script needs neither: the caches
already hold everything except the on-camera polygon, and that is fetched straight from
StatsBomb's public 360 files and joined on event_uuid.

    python remake_player_maps.py --game ARG_CRO_GAME     # one game
    python remake_player_maps.py                          # everything

Output: player_maps_v2/<GAME>/<stratum>/<stem>_player_map.png   (never overwrites the
originals).
"""
from __future__ import annotations

import argparse
import glob
import json
import pickle
import string
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Rectangle

ROOT = Path(__file__).resolve().parent.parent
CACHES = ROOT / "SportsDecisionBench" / "caches"
OUT = ROOT / "player_maps_v2"
SB360 = Path(__file__).resolve().parent / "sb360_cache"

# from SportsDecisionBench/pipeline.py and viz.py
SB_X, SB_Y = 120.0, 80.0
SP_X, SP_Y = 105.0, 68.0
TEAM_C, OPP_C = "#75AADB", "#1d3f8f"     # viz.ARG / viz.FRA
PITCH_BG, LINE_C = "#f7f7f4", "#444"

SB360_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/three-sixty/{}.json"


def sb_to_spadl(x, y):
    """pipeline.sb_to_spadl_xy - keeps x, FLIPS y (StatsBomb y runs top->bottom)."""
    return (np.asarray(x, float) / SB_X * SP_X,
            (SB_Y - np.asarray(y, float)) / SB_Y * SP_Y)


def mirror_pts(pts):
    p = np.asarray(pts, float).copy()
    if p.size == 0:
        return p.reshape((-1, 2))
    p[..., 0] = SP_X - p[..., 0]
    p[..., 1] = SP_Y - p[..., 1]
    return p


def visible_areas(game_id: int) -> dict[str, list]:
    """{event_uuid: visible_area} from StatsBomb's public 360 file, cached on disk."""
    SB360.mkdir(exist_ok=True)
    path = SB360 / f"{game_id}.json"
    if not path.exists():
        try:
            with urllib.request.urlopen(SB360_URL.format(game_id), timeout=60) as r:
                path.write_bytes(r.read())
        except Exception as exc:
            print(f"  ! no 360 data for {game_id} ({exc}) - rendering without the "
                  f"on-camera shading")
            return {}
    frames = json.loads(path.read_text())
    return {f["event_uuid"]: f.get("visible_area") for f in frames}


def orient(res):
    """render_maps._orient_to_action_frame - put the freeze-frame dots in the action frame."""
    actor = np.asarray(res["actor_xy"], float)
    ff = res["ff"]
    tm = np.asarray(ff["teammates"], float).reshape((-1, 2))
    op = np.asarray(ff["opponents"], float).reshape((-1, 2))
    ffa = ff.get("actor")

    flip = False
    if ffa is not None:
        ffa = np.asarray(ffa, float)
        flip = np.linalg.norm(ffa - actor) > np.linalg.norm(mirror_pts(ffa) - actor)
    elif res.get("goal_x", SP_X) < SP_X / 2:
        flip = True

    if flip:
        tm, op = mirror_pts(tm), mirror_pts(op)
    if len(tm):
        tm = tm[np.linalg.norm(tm - actor, axis=1) > 0.5]   # drop the actor himself
    return actor, tm, op, flip


def draw_pitch(ax):
    ax.set_facecolor(PITCH_BG)
    ax.add_patch(Rectangle((0, 0), SP_X, SP_Y, fill=False, ec=LINE_C, lw=1.2))
    ax.plot([SP_X / 2, SP_X / 2], [0, SP_Y], color=LINE_C, lw=1.2)
    ax.add_patch(plt.Circle((SP_X / 2, SP_Y / 2), 9.15, fill=False, ec=LINE_C, lw=1.2))
    for x0, s in ((0, 1), (SP_X, -1)):
        ax.add_patch(Rectangle((x0, SP_Y / 2 - 20.16), 16.5 * s, 40.32, fill=False,
                               ec=LINE_C, lw=1.2))
        ax.add_patch(Rectangle((x0, SP_Y / 2 - 9.16), 5.5 * s, 18.32, fill=False,
                               ec=LINE_C, lw=1.2))
        ax.add_patch(Rectangle((x0, SP_Y / 2 - 3.66), -2 * s, 7.32, fill=False,
                               ec=LINE_C, lw=1.2))
        ax.add_patch(Arc((x0 + 11 * s, SP_Y / 2), 18.3, 18.3, angle=0,
                         theta1=-53 if s > 0 else 127, theta2=53 if s > 0 else 233,
                         ec=LINE_C, lw=1.2))
    # render_maps._show_pitch_axes
    ax.set_xlim(0, SP_X)
    ax.set_ylim(0, SP_Y)
    ax.set_xticks(np.arange(0, SP_X + 1, 15))
    ax.set_yticks(np.arange(0, SP_Y + 1, 10))
    ax.tick_params(axis="both", labelsize=7, length=3, colors="#555")
    ax.grid(True, color="#ddd", lw=0.45, alpha=0.55, zorder=0)
    ax.set_xlabel("x (m)", fontsize=8, color="#555", labelpad=2)
    ax.set_ylabel("y (m)", fontsize=8, color="#555", labelpad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)


def render(res, va_raw, header: str, out: Path) -> list:
    actor, tm, op, flip = orient(res)

    fig, ax = plt.subplots(figsize=(12.5, 7.4))
    draw_pitch(ax)

    # The polygon is in the RAW StatsBomb frame; the dots may already have been reconciled
    # at parse time (ff["mirrored"]), so the flip it needs is that XOR what we just applied.
    if isinstance(va_raw, (list, np.ndarray)) and len(va_raw) >= 6:
        vx, vy = sb_to_spadl(np.asarray(va_raw[0::2]), np.asarray(va_raw[1::2]))
        va = np.column_stack([vx, vy])
        if bool(res["ff"].get("mirrored", False)) != flip:
            va = mirror_pts(va)
        ax.fill(va[:, 0], va[:, 1], color="wheat", alpha=0.45, zorder=1)
        ax.plot(va[:, 0], va[:, 1], color="tan", lw=1.0, zorder=1)

    letters = iter(string.ascii_uppercase + string.ascii_lowercase)
    clamp = lambda xy: (float(np.clip(xy[0], 0, SP_X)), float(np.clip(xy[1], 0, SP_Y)))
    labelled = ([(next(letters), "T", clamp(xy)) for xy in sorted(tm, key=lambda p: float(p[0]))]
                + [(next(letters), "O", clamp(xy)) for xy in sorted(op, key=lambda p: float(p[0]))])

    for L, role, (x, y) in labelled:
        ax.scatter(x, y, s=255, color=TEAM_C if role == "T" else OPP_C,
                   edgecolors="k", linewidth=0.9, zorder=4)
        ax.text(x, y, L, ha="center", va="center", zorder=5, fontsize=7.2,
                fontweight="bold", color="k" if role == "T" else "w")

    ax.scatter(*actor, s=420, marker="*", color="gold", edgecolors="k",
               linewidth=1.2, zorder=6)
    # NO "ON BALL = <name>" annotation, and NO side boxes.

    attack = "left→right" if res.get("goal_x", SP_X) > SP_X / 2 else "right→left"
    ax.set_title(header + f"\nBlue = on-ball team (T), attacking {attack} · "
                 "Navy = opponents (O) · Gold star = on-ball anchor · "
                 "Shaded = on-camera", fontsize=9)

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=105, bbox_inches="tight")
    plt.close(fig)
    return labelled


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="", help="one game folder, e.g. ARG_CRO_GAME")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--header", default="PLAYER MAP",
                    help="title text. The upstream one is 'ANNOTATOR MAP - <name> <mm:ss>', "
                         "which still carries the player's name and the match minute.")
    args = ap.parse_args()

    made = corrupt = 0
    for path in sorted(glob.glob(str(CACHES / "*.pkl"))):
        try:
            with open(path, "rb") as fh:
                d = pickle.load(fh)
        except Exception:
            corrupt += 1
            continue
        if args.game and d["folder"] != args.game:
            continue

        recs = d["recs"]
        if args.limit:
            recs = recs[: args.limit]
        va_by_uuid = visible_areas(d["game_id"])
        shaded = 0

        for r in recs:
            stratum = r.get("stratum")
            if not stratum:
                continue          # only the culled events carry a stratum
            va = va_by_uuid.get(r["event_uuid"])
            shaded += va is not None
            out = OUT / d["folder"] / stratum / f"{r['prefix']}_player_map.png"
            render(r["res"], va, args.header, out)
            made += 1

        print(f"{d['folder']:<16} rendered {len(recs):>3}   on-camera polygon on {shaded}")

    print(f"\nwrote {made} maps to {OUT}")
    if corrupt:
        print(f"({corrupt} cache file(s) unreadable, skipped)")


if __name__ == "__main__":
    main()
