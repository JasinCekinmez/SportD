"""Renderers for the benchmark pipeline: action_map (human vs alternatives vs a*)
and player_map (annotator freeze-frame with lettered blanks)."""
import copy
import string
import numpy as np
import matplotlib.pyplot as plt

import viz
from pipeline import sb_to_spadl_xy


PITCH_LEN = 105.0
PITCH_WID = 68.0


def action_map(res, short_name, header, out):
    fig = viz.plot_decision(_decision_in_action_frame(res), short_name, title=header)
    if fig.axes:
        ax = fig.axes[0]
        _show_pitch_axes(ax)
        handles, labels = ax.get_legend_handles_labels()
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()
        if handles:
            ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.10),
                      ncol=min(3, len(handles)), fontsize=8, frameon=True)
    fig.savefig(out, dpi=80, bbox_inches="tight")
    plt.close(fig)


def _mirror_xy(xy):
    pts = np.asarray(xy, float).copy()
    if pts.size == 0:
        return pts.reshape((-1, 2))
    pts[..., 0] = PITCH_LEN - pts[..., 0]
    pts[..., 1] = PITCH_WID - pts[..., 1]
    return pts


def _orient_to_action_frame(res):
    """Return freeze-frame dots in the same left/right frame as actor_xy."""
    actor = np.asarray(res["actor_xy"], float)
    ff = res["ff"]
    tm = np.asarray(ff["teammates"], float).reshape((-1, 2))
    op = np.asarray(ff["opponents"], float).reshape((-1, 2))
    ffa = ff.get("actor")

    mirror_frame = False
    if ffa is not None:
        ffa = np.asarray(ffa, float)
        mirror_frame = np.linalg.norm(ffa - actor) > np.linalg.norm(_mirror_xy(ffa) - actor)
    elif res.get("goal_x", PITCH_LEN) < PITCH_LEN / 2:
        mirror_frame = True

    if mirror_frame:
        tm = _mirror_xy(tm)
        op = _mirror_xy(op)
        if ffa is not None:
            ffa = _mirror_xy(ffa)

    if len(tm):
        tm = tm[np.linalg.norm(tm - actor, axis=1) > 0.5]
    return actor, tm, op, mirror_frame


def _visible_area_xy(visible_area, mirror_frame):
    if not isinstance(visible_area, (list, np.ndarray)) or len(visible_area) < 6:
        return None
    vx, vy = sb_to_spadl_xy(np.asarray(visible_area[0::2]), np.asarray(visible_area[1::2]))
    pts = np.column_stack([vx, vy])
    return _mirror_xy(pts) if mirror_frame else pts


def _mirror_pass_end(option):
    if option.get("type") == "pass":
        xy = _mirror_xy(np.array([option["end_x"], option["end_y"]]))
        option["end_x"], option["end_y"] = float(xy[0]), float(xy[1])


def _decision_in_action_frame(res):
    actor, tm, op, mirror_frame = _orient_to_action_frame(res)
    out = copy.deepcopy(res)
    out["actor_xy"] = (float(actor[0]), float(actor[1]))
    out["ff"]["actor"] = actor
    out["ff"]["teammates"] = tm
    out["ff"]["opponents"] = op
    if not mirror_frame:
        return out

    seen = set()
    for option in out.get("options", []):
        _mirror_pass_end(option)
        seen.add(id(option))
    if id(out.get("a_star")) not in seen:
        _mirror_pass_end(out.get("a_star", {}))
    # The human branch uses the real SPADL action endpoint, so leave it fixed.
    if "receivers" in out:
        out["receivers"] = _mirror_xy(out["receivers"])
    return out


def _show_pitch_axes(ax):
    ax.set_axis_on()
    ax.xaxis.set_visible(True)
    ax.yaxis.set_visible(True)
    ax.set_xlim(0, PITCH_LEN)
    ax.set_ylim(0, PITCH_WID)
    xticks = np.arange(0, PITCH_LEN + 1, 15)
    yticks = np.arange(0, PITCH_WID + 1, 10)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([str(int(x)) for x in xticks])
    ax.set_yticklabels([str(int(y)) for y in yticks])
    ax.tick_params(axis="both", labelsize=7, length=3, colors="#555",
                   bottom=True, left=True, labelbottom=True, labelleft=True)
    ax.grid(True, color="#ddd", lw=0.45, alpha=0.55, zorder=0)
    ax.set_xlabel("x (m)", fontsize=8, color="#555", labelpad=2)
    ax.set_ylabel("y (m)", fontsize=8, color="#555", labelpad=2)


# Annotator-map dot colours. Deliberately local to the player/roster maps: the
# action_map keeps viz.ARG/viz.FRA. Blue vs navy read as one colour at dot size,
# so opponents are red -- the two are distinct in hue AND in luminance.
ON_BALL = "#75AADB"      # light blue  - the on-ball player's team (T)
OPPONENT = "#D62728"     # red         - opponents (O)


def _draw_labelled_players(p, ax, labelled):
    for L, role, (x, y) in labelled:
        c = ON_BALL if role == "T" else OPPONENT
        p.scatter(x, y, ax=ax, s=255, color=c, edgecolors="k",
                  linewidth=0.9, zorder=4)
        ax.text(x, y, L, ha="center", va="center", zorder=5, fontsize=7.2,
                fontweight="bold", color="k" if role == "T" else "w")


def _team_list(labelled):
    return "ANNOTATOR FILLS\n(T=on-ball team, O=opponent)\n" + "\n".join(
        f"{L:>2} {role} ({x:3.0f},{y:2.0f}) -> #____" for L, role, (x, y) in labelled)


def _roster_text(label, squad):
    rows = []
    for item in squad:
        if len(item) == 3:
            jersey, name, pos = item
            rows.append(f"{jersey:>2} {name[:22]:22s} {pos}")
        else:
            jersey, name = item
            rows.append(f"{jersey:>2} {name}")
    return f"{label}\n" + "\n".join(rows)


def _annotate_actor(ax, actor, full_name):
    dx = -2.0 if actor[0] > PITCH_LEN * 0.55 else 2.0
    dy = -5.0 if actor[1] > PITCH_WID - 10 else 5.0
    ax.annotate(f"ON BALL = {full_name}", actor,
                xytext=(actor[0] + dx, actor[1] + dy),
                ha="right" if dx < 0 else "left",
                va="top" if dy < 0 else "bottom",
                fontsize=8, fontweight="bold", color="#7a5c00", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="#fff8dc", ec="none", alpha=0.85),
                clip_on=True)


def _rotate180(actor, tm, op, va):
    """Rotate the whole picture 180 degrees (x -> L-x AND y -> W-y).

    A rotation, not a left-right mirror: mirroring would swap the players' left
    and right wings, turning a left winger into a right winger. Rotating keeps
    the shape of the play intact.
    """
    return (_mirror_xy(np.asarray(actor, float).reshape((1, 2)))[0],
            _mirror_xy(tm), _mirror_xy(op),
            None if va is None else _mirror_xy(va))


def player_map_clean(res, visible_area, header, out, rotate180=False):
    """Annotator map: no side panels, no on-ball callout, gold star kept.

    rotate180 turns the map to match what the broadcast camera saw, so the
    annotator never has to mentally flip the picture against the video. Pass the
    value from camera.rotate_for_broadcast(). Callers that leave it False get the
    raw action frame.

    Returns ((letter, role, (x, y)) list, attacks_right).
    """
    actor, tm, op, mirror_frame = _orient_to_action_frame(res)
    va_mirror = bool(res["ff"].get("mirrored", False)) != mirror_frame
    va = _visible_area_xy(visible_area, va_mirror)

    attacks_right = res.get("goal_x", PITCH_LEN) > PITCH_LEN / 2
    if rotate180:
        actor, tm, op, va = _rotate180(actor, tm, op, va)
        attacks_right = not attacks_right

    letters = iter(string.ascii_uppercase + string.ascii_lowercase)

    def clamp(xy):
        return (float(np.clip(xy[0], 0.0, PITCH_LEN)),
                float(np.clip(xy[1], 0.0, PITCH_WID)))

    labelled = ([(next(letters), "T", clamp(xy))
                 for xy in sorted(tm, key=lambda xy: float(xy[0]))]
                + [(next(letters), "O", clamp(xy))
                   for xy in sorted(op, key=lambda xy: float(xy[0]))])

    p, fig, ax = viz.pitch(figsize=(11.5, 7.2))
    _show_pitch_axes(ax)
    if va is not None:
        ax.fill(va[:, 0], va[:, 1], color="wheat", alpha=0.45, zorder=1)
        ax.plot(va[:, 0], va[:, 1], color="tan", lw=1.0, zorder=1)

    _draw_labelled_players(p, ax, labelled)
    p.scatter(*actor, ax=ax, s=420, marker="*", color="gold", edgecolors="k",
              linewidth=1.2, zorder=6)

    tail, head = (0.42, 0.58) if attacks_right else (0.58, 0.42)
    ax.annotate("", xy=(head, 1.021), xytext=(tail, 1.021), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#7a5c00"))
    ax.text(0.5, 1.055, "on-ball team attacks this way",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=7.5, color="#7a5c00")

    ax.set_title(header + "\nBlue = on-ball team (T) · Red = opponents (O) · "
                 "Gold star = player on the ball · Shaded = on-camera",
                 fontsize=9, pad=34)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return labelled, attacks_right


def player_map(res, full_name, visible_area, header, out, rosters=None):
    """rosters: optional ((team_label, [(jersey, name), ...]),
                          (opp_label, [(jersey, name), ...])) squad panels."""
    actor, tm, op, mirror_frame = _orient_to_action_frame(res)
    # visible_area is stored in the RAW StatsBomb frame; the cached dots may
    # already be reconciled (ff["mirrored"]), so the polygon needs the flip the
    # dots got at parse time XOR whatever this renderer applied.
    va_mirror = bool(res["ff"].get("mirrored", False)) != mirror_frame
    va = _visible_area_xy(visible_area, va_mirror)

    # Same frame as the action_map: no display-only mirroring. The title
    # states which direction the on-ball team attacks.
    letters = iter(string.ascii_uppercase + string.ascii_lowercase)

    def clamp(xy):
        return (float(np.clip(xy[0], 0.0, PITCH_LEN)),
                float(np.clip(xy[1], 0.0, PITCH_WID)))

    tm_sorted = sorted(tm, key=lambda xy: float(xy[0]))
    op_sorted = sorted(op, key=lambda xy: float(xy[0]))
    labelled = ([(next(letters), "T", clamp(xy)) for xy in tm_sorted]
                + [(next(letters), "O", clamp(xy)) for xy in op_sorted])

    p, fig, ax = viz.pitch(figsize=(12.5, 7.4))
    _show_pitch_axes(ax)
    if va is not None:
        ax.fill(va[:, 0], va[:, 1], color="wheat", alpha=0.45, zorder=1)
        ax.plot(va[:, 0], va[:, 1], color="tan", lw=1.0, zorder=1)

    _draw_labelled_players(p, ax, labelled)
    p.scatter(*actor, ax=ax, s=420, marker="*", color="gold", edgecolors="k",
              linewidth=1.2, zorder=6)
    _annotate_actor(ax, actor, full_name)

    ax.text(1.01, 0.98, _team_list(labelled), transform=ax.transAxes,
            ha="left", va="top", fontsize=7, family="monospace",
             bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#888"))
    if rosters is not None:
        for (label, squad), rx in zip(rosters, (1.01, 1.31)):
            ax.text(rx, 0.40, _roster_text(label, squad), transform=ax.transAxes,
                    ha="left", va="top", fontsize=6.2, family="monospace",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbb"))
    attack = ("left→right" if res.get("goal_x", PITCH_LEN) > PITCH_LEN / 2
              else "right→left")
    ax.set_title(header + f"\nBlue = on-ball team (T), attacking {attack} · "
                 "Red = opponents (O) · Gold star = on-ball anchor · "
                 "Shaded = on-camera", fontsize=9)
    fig.savefig(out, dpi=105, bbox_inches="tight")
    plt.close(fig)
    return labelled
