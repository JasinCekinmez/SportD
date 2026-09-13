"""Plot helpers for the World-Cup-Final VAEP notebook (mplsoccer)."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from mplsoccer import Pitch

from pipeline import SP_X, SP_Y

# StatsBomb-ish team colours
ARG = "#75AADB"   # Argentina light blue
FRA = "#1d3f8f"   # France blue


def pitch(figsize=(11, 7), half=False):
    p = Pitch(pitch_type="custom", pitch_length=SP_X, pitch_width=SP_Y,
              line_color="#444", pitch_color="#f7f7f4", linewidth=1.2,
              half=half)
    fig, ax = p.draw(figsize=figsize)
    return p, fig, ax


def plot_buildup(seq, title=""):
    """Arrow map of an action sequence coloured by VAEP value."""
    p, fig, ax = pitch()
    vmax = max(0.05, seq.vaep_value.abs().max())
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.cm.RdYlGn
    for _, a in seq.iterrows():
        c = cmap(norm(a.vaep_value))
        if a.type_name in ("pass", "cross", "shot", "freekick_short", "freekick_crossed"):
            p.arrows(a.start_x, a.start_y, a.end_x, a.end_y, ax=ax, color=c,
                     width=2.5, headwidth=5, headlength=5, alpha=0.95, zorder=3)
        else:
            p.scatter(a.start_x, a.start_y, ax=ax, s=60, color=c, edgecolors="k",
                      linewidth=0.5, zorder=3)
    p.scatter(seq.iloc[-1].end_x, seq.iloc[-1].end_y, ax=ax, s=320, marker="*",
              color="gold", edgecolors="k", linewidth=1.0, zorder=5)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, label="VAEP value of action")
    ax.set_title(title, fontsize=13)
    return fig


def plot_shotmap(shots, xg, goals_mask, names, title=""):
    """Half-pitch shot map; size = xG, gold star = goal."""
    p, fig, ax = pitch(figsize=(9, 7), half=True)
    for (i, s), x, isgoal in zip(shots.iterrows(), xg, goals_mask):
        sx, sy = s.start_x, s.start_y
        # mirror to a single attacking half (goal at x=SP_X)
        if sx < SP_X / 2:
            sx, sy = SP_X - sx, SP_Y - sy
        col = "gold" if isgoal else ("#d62728" if x > 0.2 else "#1f77b4")
        p.scatter(sx, sy, s=120 + 1600 * x, ax=ax, color=col, alpha=0.7,
                  edgecolors="k", linewidth=0.7, marker="*" if isgoal else "o", zorder=3)
    ax.set_title(title, fontsize=13)
    return fig


def plot_freeze(action_row, ff, p_succ=None, title=""):
    """Freeze-frame around a pass: teammates, opponents, the pass arrow."""
    p, fig, ax = pitch()
    tm, op, actor = ff["teammates"], ff["opponents"], ff["actor"]
    if len(tm):
        p.scatter(tm[:, 0], tm[:, 1], ax=ax, s=140, color=ARG, edgecolors="k",
                  label="teammates", zorder=3)
    if len(op):
        p.scatter(op[:, 0], op[:, 1], ax=ax, s=140, color=FRA, edgecolors="k",
                  label="opponents", zorder=3)
    if actor is not None:
        p.scatter(actor[0], actor[1], ax=ax, s=240, color="gold", edgecolors="k",
                  marker="o", label="on the ball", zorder=4)
    p.arrows(action_row.start_x, action_row.start_y, action_row.end_x, action_row.end_y,
             ax=ax, color="k", width=2.5, headwidth=5, zorder=5)
    t = title
    if p_succ is not None:
        t += f"   (P_success = {p_succ:.2f})"
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(t, fontsize=13)
    return fig


def plot_decision_compact(pitch, ax, res, label=""):
    """Draw a single decision into an existing axis (for gallery small-multiples).

    opponents (blue) · on-the-ball (gold) · candidate passes coloured by EV ·
    a* optimal (green ring) · human's choice (red dashed ring).
    """
    pitch.draw(ax=ax)
    ff = res["ff"]; op = ff["opponents"]; ax_, ay = res["actor_xy"]
    pass_opts = [o for o in res["options"] if o["type"] == "pass"]
    evs = np.array([o["ev"] for o in pass_opts]) if pass_opts else np.array([0.0])
    vmax = max(abs(evs).max(), 1e-3)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax); cmap = plt.cm.RdYlGn
    if len(op):
        pitch.scatter(op[:, 0], op[:, 1], ax=ax, s=45, color=FRA, edgecolors="k",
                      linewidth=0.4, zorder=3)
    for o in pass_opts:
        pitch.arrows(ax_, ay, o["end_x"], o["end_y"], ax=ax, color=cmap(norm(o["ev"])),
                     width=1.4, headwidth=4, alpha=0.9, zorder=2)
    pitch.scatter(ax_, ay, ax=ax, s=90, color="gold", edgecolors="k", zorder=5)
    a = res["a_star"]
    if a["type"] == "pass":
        pitch.scatter(a["end_x"], a["end_y"], ax=ax, s=120, facecolors="none",
                      edgecolors="lime", linewidth=2.0, zorder=6)
    h = res["human"]
    if "pass" in h["type"]:
        pitch.scatter(h["end_x"], h["end_y"], ax=ax, s=140, facecolors="none",
                      edgecolors="red", linewidth=1.6, linestyle="--", zorder=6)
    ax.set_title(label, fontsize=8.5, pad=2)


def gallery(records, ncols=5, title=""):
    """Grid of compact decision plots. records: list of dicts with 'res' and 'label'."""
    n = len(records)
    nrows = int(np.ceil(n / ncols))
    p = Pitch(pitch_type="custom", pitch_length=SP_X, pitch_width=SP_Y,
              line_color="#666", pitch_color="#f7f7f4", linewidth=0.7)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.0, nrows * 2.1))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.axis("off")
    for ax, rec in zip(axes, records):
        plot_decision_compact(p, ax, rec["res"], rec["label"])
    # one shared legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0],[0], marker="o", color="w", markerfacecolor="gold", markeredgecolor="k", markersize=9, label="on the ball"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor=FRA, markeredgecolor="k", markersize=8, label="opponents"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor="none", markeredgecolor="lime", markersize=11, markeredgewidth=2, label="a* (optimal)"),
        Line2D([0],[0], marker="o", color="w", markerfacecolor="none", markeredgecolor="red", markersize=11, markeredgewidth=2, linestyle="--", label="human's choice"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, 1.0 + 0.4 / nrows))
    if title:
        fig.suptitle(title, y=1.0 + 1.2 / nrows, fontsize=13)
    fig.tight_layout()
    return fig


def plot_decision(res, short_name, actor_name="", title=""):
    """Visualise an Expected-VAEP decision: candidate receivers coloured by EV."""
    p, fig, ax = pitch()
    ff = res["ff"]
    op = ff["opponents"]
    ax_, ay = res["actor_xy"]
    if len(op):
        p.scatter(op[:, 0], op[:, 1], ax=ax, s=150, color=FRA, edgecolors="k",
                  label="opponents", zorder=3)
    # candidate passes coloured by EV
    pass_opts = [o for o in res["options"] if o["type"] == "pass"]
    evs = np.array([o["ev"] for o in pass_opts]) if pass_opts else np.array([0.0])
    vmax = max(abs(evs).max(), 1e-3)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = plt.cm.RdYlGn
    for o in pass_opts:
        c = cmap(norm(o["ev"]))
        p.arrows(ax_, ay, o["end_x"], o["end_y"], ax=ax, color=c, width=2.2,
                 headwidth=4, alpha=0.9, zorder=2)
        p.scatter(o["end_x"], o["end_y"], ax=ax, s=110, color=c, edgecolors="k",
                  zorder=3)
    # actor
    p.scatter(ax_, ay, ax=ax, s=260, color="gold", edgecolors="k", marker="o",
              label="on the ball", zorder=5)
    # mark a* and human
    a = res["a_star"]
    if a["type"] == "pass":
        p.scatter(a["end_x"], a["end_y"], ax=ax, s=260, facecolors="none",
                  edgecolors="lime", linewidth=2.5, zorder=6, label="a* (optimal)")
    h = res["human"]
    if "pass" in h["type"]:
        p.scatter(h["end_x"], h["end_y"], ax=ax, s=300, facecolors="none",
                  edgecolors="red", linewidth=2.0, linestyle="--", zorder=6,
                  label="human's choice")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, label="EV(pass→i)  [VAEP units]")
    ax.legend(loc="upper left", fontsize=9)
    sub = (f"V_optimal={res['v_optimal']:.3f}   V_human={res['v_human']:.3f}   "
           f"Δ={res['delta']:.3f}   |   shot EV={[o for o in res['options'] if o['type']=='shot'][0]['ev']:.3f}")
    ax.set_title((title + "\n" + sub) if title else sub, fontsize=12)
    return fig
