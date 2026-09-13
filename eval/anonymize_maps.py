"""Render identity-free player maps.

The upstream `player_map.png` is an ANNOTATOR stimulus, not a model stimulus. It prints
(render_maps.py):

  * `ON BALL = Luka Modric`      - the player's real name, on the pitch   (line 151)
  * both full team rosters       - jersey, name, position                 (lines 197-201)
  * the match minute in the title                                         (line 204)

Feeding that to a VLM hands it the fixture, the half and the minute - far more than the
broadcast scoreboard we mask out of the video. Argentina-Croatia 2022 is one of the
most-watched matches ever played; a model that recognises it can recall what happened
next instead of reasoning about what it sees. That is exactly the memorisation the
benchmark is trying to measure, so it must not be in the prompt.

This redraws the same geometry with no identifying text at all: lettered dots, the
on-ball star, the attacking direction. Nothing else.

The on-ball player's position is NOT in player_map.csv - render_maps.py drops the actor
from the teammate list - so it comes from the cache (`res["actor_xy"]`, already put into
ground_truth.csv by emit_answer_key.py).

    python anonymize_maps.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Rectangle

from dataset import load_events

HERE = Path(__file__).resolve().parent
OUT = HERE / "prepped"
LEN, WID = 105.0, 68.0
# The SAME blue/red the annotator map uses (render_maps.py:125). Do not "improve" this to
# blue-vs-navy: render_maps.py:123 already rejected that - "Blue vs navy read as one colour
# at dot size, so opponents are red - the two are distinct in hue AND in luminance." Keeping
# the palette identical also keeps bench.py's prompt ("Blue = on-ball team (T). Red = the
# opponents (O).") true of the image it is describing, so the anonymised map is a drop-in
# swap and nothing downstream has to change.
TEAM_C, OPP_C = "#75AADB", "#D62728"   # light blue = on-ball team, red = opponents


def draw_pitch(ax) -> None:
    ax.add_patch(Rectangle((0, 0), LEN, WID, fill=False, ec="#444", lw=1.2))
    ax.plot([LEN / 2, LEN / 2], [0, WID], color="#444", lw=1.2)
    ax.add_patch(plt.Circle((LEN / 2, WID / 2), 9.15, fill=False, ec="#444", lw=1.2))
    for x0, flip in ((0, 1), (LEN, -1)):
        ax.add_patch(Rectangle((x0, WID / 2 - 20.16), 16.5 * flip, 40.32,
                               fill=False, ec="#444", lw=1.2))
        ax.add_patch(Rectangle((x0, WID / 2 - 9.16), 5.5 * flip, 18.32,
                               fill=False, ec="#444", lw=1.2))
        ax.add_patch(Rectangle((x0, WID / 2 - 3.66), -2 * flip, 7.32,
                               fill=False, ec="#444", lw=1.2))
        # The penalty arc bulges AWAY from its own goal: outward from the spot at x=11
        # (left goal) or x=94 (right goal).
        ax.add_patch(Arc((x0 + 11 * flip, WID / 2), 18.3, 18.3, angle=0,
                         theta1=-53 if flip > 0 else 127, theta2=53 if flip > 0 else 233,
                         ec="#444", lw=1.2))
    ax.set_xlim(-3, LEN + 3)
    ax.set_ylim(-3, WID + 3)
    ax.set_aspect("equal")
    ax.set_xticks(range(0, 106, 15))
    ax.set_yticks(range(0, 69, 10))
    ax.tick_params(labelsize=7, colors="#666")
    ax.grid(True, color="#ddd", lw=0.4, alpha=0.6)
    ax.set_xlabel("x (m)", fontsize=8, color="#666")
    ax.set_ylabel("y (m)", fontsize=8, color="#666")
    for s in ax.spines.values():
        s.set_visible(False)


def render(event, actor, attack_dir, out: Path, answerable: set[str] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(11, 7.2))
    draw_pitch(ax)

    for r in event.players():
        x, y = int(r["x"]), int(r["y"])
        is_t = r["team"] == "T"
        # A teammate with no scored option (the goalkeeper, or someone within 2m of the
        # ball) is drawn but NOT lettered: they are really on the pitch and shape the
        # geometry, but they are not a legal answer. See Event.roster_text().
        legal = not is_t or answerable is None or r["letter"] in answerable
        ax.scatter(x, y, s=300 if legal else 170,
                   c=TEAM_C if is_t else OPP_C,
                   edgecolors="k", linewidths=0.9, zorder=4,
                   alpha=1.0 if legal else 0.55)
        if legal:
            ax.text(x, y, r["letter"], ha="center", va="center", zorder=5,
                    fontsize=8, fontweight="bold", color="k" if is_t else "w")

    ax.scatter(*actor, s=520, marker="*", c="gold", edgecolors="k",
               linewidths=1.2, zorder=6)

    goal_x = LEN if attack_dir == "left_to_right" else 0.0
    arrow = "attacking LEFT to RIGHT  (their goal: x = 105)" if goal_x else \
            "attacking RIGHT to LEFT  (their goal: x = 0)"
    ax.annotate("", xy=(goal_x, -1.8), xytext=(LEN / 2, -1.8),
                arrowprops=dict(arrowstyle="-|>", color="#b8860b", lw=1.6))

    ax.set_title(
        f"Blue = on-ball team (T), {arrow}\n"
        "Red = opponents (O)  ·  Gold star = the player on the ball",
        fontsize=9.5, pad=10)

    fig.savefig(out, dpi=105, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with (HERE / "ground_truth.csv").open(newline="", encoding="utf-8") as fh:
        gt = {r["uid"]: r for r in csv.DictReader(fh)}
    answerable: dict[str, set[str]] = {}
    with (HERE / "options.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["action"] != "SHOOT":
                answerable.setdefault(r["uid"], set()).add(r["action"])

    events = load_events()
    made = 0
    for e in events:
        g = gt.get(e.uid)
        if g is None:
            continue
        render(e, (float(g["actor_x"]), float(g["actor_y"])), g["attack_dir"],
               OUT / f"{e.uid}_anon_map.png", answerable.get(e.uid, set()))
        made += 1
    print(f"wrote {made}/{len(events)} identity-free maps to {OUT}/*_anon_map.png")
    print("no player names, no rosters, no match minute, no team names.")


if __name__ == "__main__":
    main()
