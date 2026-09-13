"""Annotation tooling for the VLM decision benchmark.

For a shortlisted decision (a pass/shot that carries a StatsBomb 360 freeze-frame)
this emits the two artifacts an annotator needs to bind the *anonymous* 360
positions to real players from broadcast footage:

  * ``annotator_map(...)``   -> a top-down pitch PNG with each teammate dot
    LABELLED (A, B, C, ...), opponents marked, the known on-ball player as a gold
    anchor, and the camera-visible area shaded (the 360 ``visible_area``).
  * ``annotation_record(...)`` -> a dict with everything the pipeline already
    knows (time, on-ball player, candidate option positions, which are on-camera)
    plus blank fields for the human to fill (jersey bindings, legibility, flags).

Why this works: StatsBomb 360 frames are anonymous (location + teammate/opponent
flags, no identities), but the *event* names the on-ball player, and the
freeze-frame marks them with ``actor: true``. That gives the annotator a fixed
gold-star anchor to orient the rest of the (unnamed) dots. Only dots inside
``visible_area`` can be bound from the clip; the rest were off-camera.

Coordinates are raw StatsBomb pitch units (120x80), matching the events and the
360 frames directly (no SPADL conversion needed here). Data is read through the
same ``STATSBOMB_DATA`` location as the rest of the repo (see ``pipeline.py``).
"""
from __future__ import annotations

import os
import json

import numpy as np

from pipeline import DATA_ROOT

# StatsBomb team colours (match viz.py)
ARG = "#75AADB"
FRA = "#1d3f8f"


# --------------------------------------------------------------------- raw data
def load_raw(match_id: int):
    """Return (events list, {event_uuid: 360-entry}) for a match, from open-data."""
    with open(os.path.join(DATA_ROOT, "events", f"{match_id}.json")) as f:
        events = json.load(f)
    path360 = os.path.join(DATA_ROOT, "three-sixty", f"{match_id}.json")
    frames = {}
    if os.path.exists(path360):
        for fr in json.load(open(path360)):
            if fr.get("freeze_frame"):
                frames[fr["event_uuid"]] = fr
    return events, frames


def _candidates(frame):
    """Ordered teammate positions (the bindable dots), most-advanced first.

    Stable ordering so the labels in the map and the record always agree.
    """
    tm = [p["location"] for p in frame if p.get("teammate") and not p.get("actor")]
    return sorted(tm, key=lambda xy: (-xy[0], xy[1]))


def _in_polygon(pt, poly):
    """Point-in-polygon (visible_area is a flat [x1,y1,x2,y2,...] ring)."""
    if not poly:
        return None
    from matplotlib.path import Path
    return bool(Path(np.array(poly).reshape(-1, 2)).contains_point(pt))


def decision_view(match_id: int, event_id: str):
    """Parse one decision into the pieces both outputs share.

    Raises if the event has no 360 freeze-frame (it cannot be annotated).
    """
    events, frames = load_raw(match_id)
    ev = next((e for e in events if e["id"] == event_id), None)
    if ev is None:
        raise KeyError(f"event {event_id} not found in match {match_id}")
    if event_id not in frames:
        raise ValueError(f"event {event_id} has no 360 freeze-frame; not annotatable")
    fr = frames[event_id]
    frame = fr["freeze_frame"]
    actor = next((p for p in frame if p.get("actor")), None)
    va = fr.get("visible_area")
    cands = _candidates(frame)
    options = []
    for i, (x, y) in enumerate(cands):
        options.append(dict(label=chr(ord("A") + i), x=round(x, 1), y=round(y, 1),
                            in_visible_area=_in_polygon((x, y), va)))
    # opponents are bindable too: give them their own stable label series (1, 2, 3, ...)
    opp_xy = sorted((p["location"] for p in frame if not p.get("teammate")),
                    key=lambda xy: (-xy[0], xy[1]))
    opponent_options = [dict(label=str(i + 1), x=round(x, 1), y=round(y, 1),
                             in_visible_area=_in_polygon((x, y), va))
                        for i, (x, y) in enumerate(opp_xy)]
    return dict(
        event=ev, frame=frame, actor=actor, visible_area=va,
        on_ball_player=(ev.get("player") or {}).get("name"),
        on_ball_team=(ev.get("team") or {}).get("name"),
        action_type=ev["type"]["name"],
        period=ev["period"], minute=ev["minute"], second=ev["second"],
        options=options,
        opponents=opp_xy,
        opponent_options=opponent_options,
    )


# ----------------------------------------------------------------- the map PNG
def annotator_map(match_id: int, event_id: str, out_path: str | None = None):
    """Render the labelled binding map. Returns (out_path, options-list)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from mplsoccer import Pitch

    d = decision_view(match_id, event_id)
    name = d["on_ball_player"] or "?"
    mm, ss = d["minute"], d["second"]

    p = Pitch(pitch_type="statsbomb", line_color="#444", pitch_color="#f7f7f4",
              linewidth=1.2)
    fig, ax = p.draw(figsize=(13, 8.5))

    if d["visible_area"]:
        poly = np.array(d["visible_area"]).reshape(-1, 2)
        ax.add_patch(Polygon(poly, closed=True, facecolor="#ffe9a8", alpha=0.35,
                             edgecolor="#e0a800", lw=1.5, zorder=1))

    if d["opponents"]:
        op = np.array(d["opponents"])
        p.scatter(op[:, 0], op[:, 1], ax=ax, s=260, color=FRA, edgecolors="k", zorder=3)
        for x, y in op:
            ax.text(x, y, "X", ha="center", va="center", color="white", fontsize=8, zorder=4)

    for o in d["options"]:
        p.scatter(o["x"], o["y"], ax=ax, s=420, color=ARG, edgecolors="k",
                  linewidth=1.2, zorder=3)
        ax.text(o["x"], o["y"], o["label"], ha="center", va="center",
                fontsize=11, fontweight="bold", zorder=4)

    if d["actor"]:
        ax_, ay = d["actor"]["location"]
        p.scatter(ax_, ay, ax=ax, s=620, marker="*", color="gold", edgecolors="k",
                  linewidth=1.2, zorder=5)
        ax.text(ax_, ay - 3.2, f"ON BALL = {name}", ha="center", fontsize=10,
                fontweight="bold", color="#7a5c00", zorder=6)

    ax.set_title(f"ANNOTATOR MAP  —  {name}  {mm}:{ss:02d}  ({d['action_type']})\n"
                 "Blue = teammates (label each with the jersey # in the clip) · "
                 "Navy X = opponents · Gold ★ = known anchor · Shaded = on-camera",
                 fontsize=12)
    tbl = "ANNOTATOR FILLS:\n" + "\n".join(
        f"  {o['label']}  ({o['x']:.0f},{o['y']:.0f}){'' if o['in_visible_area'] else '  [off-cam]'}  ->  # ____"
        for o in d["options"])
    ax.text(123, 40, tbl, fontsize=9, family="monospace", va="center",
            bbox=dict(boxstyle="round", fc="white", ec="#888"))

    if out_path is None:
        out_path = f"annotator_map_{match_id}_{mm:03d}m{ss:02d}.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path, d["options"]


# ------------------------------------------------------- the annotation record
def annotation_record(match_id: int, event_id: str, engine: dict | None = None) -> dict:
    """Build the annotation template: auto-filled facts + blank human fields.

    ``engine`` optionally merges Expected-VAEP results (e.g. ``a_star``, ``human``,
    ``delta`` from ``counterfactual.evaluate_decision``) so the record also carries
    the ground-truth values for scoring.
    """
    d = decision_view(match_id, event_id)
    rec = dict(
        clip_id=f"{match_id}:{event_id}",
        match_id=match_id, event_id=event_id,
        period=d["period"], minute=d["minute"], second=d["second"],
        on_ball_player=d["on_ball_player"], on_ball_team=d["on_ball_team"],
        action_type=d["action_type"],
        options=d["options"],                       # label / x / y / in_visible_area
        # ---- blank fields the human fills ----
        usable=None,                                # is a* visible on-screen? yes/no
        identities={o["label"]: None for o in d["options"]},   # label -> jersey #
        flags=[],                                   # clean | replay | occluded | ...
    )
    if engine:
        rec["engine"] = {k: engine[k] for k in ("v_optimal", "v_human", "delta")
                         if k in engine}
    return rec


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("usage: python annotation.py <match_id> <event_id> [out_dir]")
        raise SystemExit(2)
    mid, eid = int(sys.argv[1]), sys.argv[2]
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "."
    png, _ = annotator_map(mid, eid, os.path.join(out_dir, f"annotator_map_{eid[:8]}.png"))
    rec = annotation_record(mid, eid)
    with open(os.path.join(out_dir, f"annotation_{eid[:8]}.json"), "w") as f:
        json.dump(rec, f, indent=2)
    print("wrote", png, "and the annotation record")
