"""Per-decision player-position frames + annotator binding sheets for the WC.

For every pass/shot decision that carries a StatsBomb 360 freeze-frame, this renders
two PNGs and one JSON into ``<out_root>/<match_id>/``::

  truth/<seq>_<mm>m<ss>_<player>.png       -- position plot, on-ball player named
  annotator/<seq>_<mm>m<ss>_<player>.png   -- labelled binding map with blank fill-ins
  annotator/<seq>_<mm>m<ss>_<player>.json  -- annotation record (name + jersey blanks)

Why two artifacts: StatsBomb 360 freeze-frames are *anonymous* (each dot is a
location + a teammate/opponent flag, no identity). The only named player is the one
on the ball, whom the frame marks with ``actor: true``. So the "truth" plot shows
every player's position with just that anchor named; the "annotator" sheet turns the
same frame into a task -- each teammate dot is lettered (A, B, C, ...) with a blank
for the annotator to fill in the jersey #/name they read off the broadcast clip. We
pre-fill both squads' rosters (jersey -> name, from the lineups file) so the human
picks from a known list instead of free-typing.

Coordinates are raw StatsBomb pitch units (120x80) -- the same frame the events and
360 data use, so no SPADL conversion is needed here. Reuses ``annotation.py`` for
the freeze-frame parsing and ``pipeline.py`` for the data root + short names.

Resumable: a decision whose outputs already exist on disk is skipped.
"""
from __future__ import annotations

import os
import json

import numpy as np

from pipeline import DATA_ROOT, short_name
from annotation import decision_view, load_raw, ARG, FRA

# neutral home/away palette (annotation.py's ARG/FRA are the Final's colours; for the
# whole tournament we colour by "on-ball team" vs "opponents", not by nation).
TEAM_COLOR = "#75AADB"   # on-ball team (teammates of the actor)
OPP_COLOR = "#1d3f8f"    # opponents


# --------------------------------------------------------------------- rosters
def load_roster(match_id: int) -> list[dict]:
    """Both squads as [{team, team_id, players:[{jersey,name,player_id,status}]}].

    ``status`` is starter | sub | unused, derived from the lineup ``positions``
    (a Starting-XI position => starter, any other position => came on as a sub,
    no positions => unused). Precise on-pitch-at-second timing is intentionally
    avoided: the StatsBomb period clocks in ``positions`` are quirky, and the
    annotator can see who is on from the clip. Starters/subs is the reliable,
    useful reference.
    """
    with open(os.path.join(DATA_ROOT, "lineups", f"{match_id}.json")) as f:
        lineups = json.load(f)
    out = []
    for t in lineups:
        players = []
        for p in t["lineup"]:
            poss = p.get("positions") or []
            if not poss:
                status = "unused"
            elif any(x.get("start_reason") == "Starting XI" for x in poss):
                status = "starter"
            else:
                status = "sub"
            players.append(dict(
                jersey=p.get("jersey_number"),
                name=p.get("player_nickname") or p.get("player_name"),
                player_id=p.get("player_id"),
                status=status,
            ))
        players.sort(key=lambda d: (d["status"] != "starter", d["status"] != "sub",
                                    d["jersey"] if d["jersey"] is not None else 99))
        out.append(dict(team=t["team_name"], team_id=t.get("team_id"), players=players))
    return out


def _roster_lines(roster: list[dict], on_ball_team: str | None) -> str:
    """Compact monospace roster block: on-ball team first, jersey # + name."""
    order = sorted(roster, key=lambda r: r["team"] != on_ball_team)
    blocks = []
    for r in order:
        tag = "  (on ball)" if r["team"] == on_ball_team else ""
        rows = [f"ROSTER — {r['team']}{tag}"]
        for p in r["players"]:
            mark = {"starter": " ", "sub": "+", "unused": "·"}[p["status"]]
            jer = f"{p['jersey']:>2}" if p["jersey"] is not None else " ?"
            rows.append(f" {mark}#{jer}  {p['name']}")
        blocks.append("\n".join(rows))
    return "\n\n".join(blocks) + "\n\n(starter · +sub · ·unused)"


# ---------------------------------------------------------------- rendering
def _base_pitch():
    import matplotlib
    matplotlib.use("Agg")
    from mplsoccer import Pitch
    p = Pitch(pitch_type="statsbomb", line_color="#444", pitch_color="#f7f7f4",
              linewidth=1.2)
    return p


def _draw_players(p, ax, d, label_teammates: bool):
    """Shared player/opponent/actor/visible-area drawing for both modes."""
    import numpy as np
    from matplotlib.patches import Polygon
    if d["visible_area"]:
        poly = np.array(d["visible_area"]).reshape(-1, 2)
        ax.add_patch(Polygon(poly, closed=True, facecolor="#ffe9a8", alpha=0.35,
                             edgecolor="#e0a800", lw=1.4, zorder=1))
    for o in d.get("opponent_options", []):
        p.scatter(o["x"], o["y"], ax=ax, s=240, color=OPP_COLOR,
                  edgecolors="k", zorder=3)
        ax.text(o["x"], o["y"], o["label"], ha="center", va="center",
                color="white", fontsize=8, fontweight="bold", zorder=4)
    for o in d["options"]:
        p.scatter(o["x"], o["y"], ax=ax, s=380, color=TEAM_COLOR, edgecolors="k",
                  linewidth=1.1, zorder=3)
        if label_teammates:
            ax.text(o["x"], o["y"], o["label"], ha="center", va="center",
                    fontsize=10, fontweight="bold", zorder=4)
    if d["actor"]:
        ax_, ay = d["actor"]["location"]
        p.scatter(ax_, ay, ax=ax, s=560, marker="*", color="gold", edgecolors="k",
                  linewidth=1.1, zorder=5)
        ax.text(ax_, ay - 3.2, f"ON BALL = {short_name(d['on_ball_player'] or '?')}",
                ha="center", fontsize=9.5, fontweight="bold", color="#7a5c00", zorder=6)


def render_truth(d, roster, out_path, note=""):
    """Position plot: every player's location, on-ball player named, roster panel."""
    import matplotlib.pyplot as plt
    p = _base_pitch()
    fig, ax = p.draw(figsize=(13, 8.5))
    _draw_players(p, ax, d, label_teammates=True)
    name = short_name(d["on_ball_player"] or "?")
    head = f"{name}  {d['minute']}:{d['second']:02d}  ({d['action_type']}, period {d['period']})"
    if note:
        head += f"\n{note}"
    ax.set_title(head + "\nBlue = on-ball team · Navy X = opponents · "
                 "Gold ★ = player on the ball · Shaded = on-camera (360 visible area)",
                 fontsize=12)
    ax.text(1.015, 0.5, _roster_lines(roster, d["on_ball_team"]),
            transform=ax.transAxes, fontsize=7.5, family="monospace",
            va="center", ha="left",
            bbox=dict(boxstyle="round", fc="white", ec="#bbb"))
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def render_annotator(d, roster, out_path, note=""):
    """Labelled binding map: lettered teammate dots + blank name/jersey fill-ins."""
    import matplotlib.pyplot as plt
    p = _base_pitch()
    fig, ax = p.draw(figsize=(13, 8.5))
    _draw_players(p, ax, d, label_teammates=True)
    name = short_name(d["on_ball_player"] or "?")
    head = f"ANNOTATOR MAP — {name}  {d['minute']}:{d['second']:02d}  ({d['action_type']})"
    if note:
        head += f"\n{note}"
    ax.set_title(head + "\nLabel EVERY dot with the jersey # / name from the clip · "
                 "blue A… = on-ball team · navy 1… = opponents · Gold ★ = known anchor",
                 fontsize=12)

    def _block(opts, header):
        rows = [header]
        for o in opts:
            off = " [off-cam]" if not o["in_visible_area"] else ""
            rows.append(f" {o['label']:>2} ({o['x']:.0f},{o['y']:.0f}){off}  #___ ______")
        return "\n".join(rows)
    fill = ("ANNOTATOR FILLS  (dot → #, name)\n\n"
            + _block(d["options"], "TEAMMATES (blue):") + "\n\n"
            + _block(d.get("opponent_options", []), "OPPONENTS (navy):"))
    # fill-in blanks on the LEFT of the pitch, roster reference on the RIGHT, so
    # the two panels never collide (transAxes => anchored to the pitch edges).
    ax.text(-0.015, 1.0, fill, transform=ax.transAxes, fontsize=7,
            family="monospace", va="top", ha="right",
            bbox=dict(boxstyle="round", fc="white", ec="#888"))
    ax.text(1.015, 1.0, _roster_lines(roster, d["on_ball_team"]),
            transform=ax.transAxes, fontsize=7, family="monospace",
            va="top", ha="left",
            bbox=dict(boxstyle="round", fc="#fbfbf6", ec="#bbb"))
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def annotation_record(match_id, event_id, d, roster, engine=None) -> dict:
    """Annotation template: auto-filled facts + blank fields (name AND jersey)."""
    rec = dict(
        clip_id=f"{match_id}:{event_id}", match_id=match_id, event_id=event_id,
        period=d["period"], minute=d["minute"], second=d["second"],
        on_ball_player=d["on_ball_player"], on_ball_team=d["on_ball_team"],
        action_type=d["action_type"],
        options=d["options"],                       # teammate dots: label / x / y / in_visible_area
        opponent_options=d.get("opponent_options", []),   # opponent dots (labels 1,2,3,...)
        # ---- blank fields the human fills ----
        usable=None,                                # is the key option visible on-screen?
        identities={o["label"]: {"jersey": None, "name": None} for o in d["options"]},
        opponent_identities={o["label"]: {"jersey": None, "name": None}
                             for o in d.get("opponent_options", [])},
        flags=[],                                   # clean | replay | occluded | ...
        # ---- reference the human picks from ----
        roster={r["team"]: [dict(jersey=p["jersey"], name=p["name"], status=p["status"])
                            for p in r["players"]] for r in roster},
    )
    if engine:
        rec["engine"] = {k: engine[k] for k in ("v_optimal", "v_human", "delta")
                         if k in engine}
    return rec


# ---------------------------------------------------------------- per match
def _decision_events(match_id):
    """(event_id, minute, second, player_short) for each pass/shot with a 360 frame."""
    events, frames = load_raw(match_id)
    out = []
    for e in events:
        if e["type"]["name"] not in ("Pass", "Shot"):
            continue
        if e["id"] not in frames:
            continue
        who = short_name((e.get("player") or {}).get("name") or "unknown").replace(" ", "")
        out.append((e["id"], e.get("minute", 0), e.get("second", 0), who))
    return out


def export_match(match_id: int, out_root: str, kinds=("truth", "annotator"),
                 limit: int | None = None, verbose: bool = True) -> dict:
    """Render all pass/shot-with-360 decisions for one match. Resumable."""
    roster = load_roster(match_id)
    decisions = _decision_events(match_id)
    if limit:
        decisions = decisions[:limit]
    d_truth = os.path.join(out_root, str(match_id), "truth")
    d_anno = os.path.join(out_root, str(match_id), "annotator")
    if "truth" in kinds:
        os.makedirs(d_truth, exist_ok=True)
    if "annotator" in kinds:
        os.makedirs(d_anno, exist_ok=True)

    made, skipped, failed = 0, 0, 0
    for seq, (eid, mm, ss, who) in enumerate(decisions, 1):
        stem = f"{seq:04d}_{mm:03d}m{ss:02d}_{who}"
        truth_png = os.path.join(d_truth, stem + ".png")
        anno_png = os.path.join(d_anno, stem + ".png")
        anno_json = os.path.join(d_anno, stem + ".json")
        want = []
        if "truth" in kinds and not os.path.exists(truth_png):
            want.append("truth")
        if "annotator" in kinds and not (os.path.exists(anno_png) and os.path.exists(anno_json)):
            want.append("annotator")
        if not want:
            skipped += 1
            continue
        try:
            d = decision_view(match_id, eid)
        except Exception:
            failed += 1
            continue
        if "truth" in want:
            render_truth(d, roster, truth_png)
        if "annotator" in want:
            render_annotator(d, roster, anno_png)
            with open(anno_json, "w") as f:
                json.dump(annotation_record(match_id, eid, d, roster), f, indent=2)
        made += 1
        if verbose and made % 100 == 0:
            print(f"    {match_id}: {made} rendered / {seq} seen", flush=True)
    if verbose:
        print(f"  match {match_id}: {made} rendered, {skipped} skipped, "
              f"{failed} failed ({len(decisions)} decisions)", flush=True)
    return dict(match_id=match_id, decisions=len(decisions),
                rendered=made, skipped=skipped, failed=failed)
