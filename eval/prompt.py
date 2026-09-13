"""The prompt. Free-form reasoning, then a single letter (or SHOOT) on the last line."""
from __future__ import annotations

from dataset import Event

SYSTEM = """\
You are an elite football (soccer) tactical analyst. You judge decisions the way a \
possession-value model does: the best action is the one that most increases the chance \
your team scores in the near future while not increasing the chance you concede. \
Judge the decision on what is visible at the moment the ball is played, not on hindsight."""


VIDEO_PART = """\
VIDEO - the seconds leading up to the moment. It has been slowed down about 4x so you \
can see the movement clearly; ignore the slow motion when judging pace and distance. It \
has no audio."""

FRAME_PART = """\
FREEZE-FRAME - the broadcast frame at the exact moment the on-ball player receives / \
controls the ball. This is the decision point."""

MAP_PART = """\
PITCH MAP - a top-down diagram of that same instant. Every player visible on camera is \
drawn as a lettered circle. The gold star is the player on the ball. Light blue = the \
on-ball team (T). Navy = the opponents (O)."""


TASK = """\
{intro}

Here is the map as a table. Coordinates are in metres on a 105 x 68 pitch.

{roster}

THE DECISION
{actor_phrase} {attack_sentence}

Choose the single best action for the player on the ball RIGHT NOW. Your options are:
  - Pass to one of the lettered TEAMMATES (team = T) listed above. Only the letters in \
that table are legal answers.
  - SHOOT.

Think it through first: read the shape of the defence, who is free, who is offside or \
covered, where the space is, and what each option is actually worth. Consider whether a \
shot from this position beats the best available pass. Be concrete about why the option \
you pick beats the obvious alternatives.

Then end your reply with a final line, exactly in this form and nothing after it:

ANSWER: <letter>

where <letter> is one teammate letter (for example `ANSWER: E`) or the word SHOOT \
(`ANSWER: SHOOT`)."""


def attack_sentence(attack_dir: str) -> str:
    if attack_dir == "right_to_left":
        return "The on-ball team is attacking RIGHT to LEFT: their opponents' goal is at x = 0."
    if attack_dir == "left_to_right":
        return "The on-ball team is attacking LEFT to RIGHT: their opponents' goal is at x = 105."
    raise ValueError(f"unknown attack_dir {attack_dir!r} - the model cannot judge direction "
                     f"without it, and guessing would silently corrupt every answer")


def build(event: Event, gt: dict, answerable: set[str] | None = None, *,
          video: bool = True, frame: bool = True, pitch_map: bool = True) -> str:
    """Deliberately identity-free: no player name, no team name, no match minute.

    Naming the player or the fixture would let the model recognise the match and recall
    what actually happened, which is the memorisation this benchmark exists to detect.
    See anonymize_maps.py for the same reasoning applied to the map image.

    The input list is built from what is ACTUALLY sent, so an ablation never describes a
    modality the model does not receive.
    """
    parts = [p for p, on in ((VIDEO_PART, video), (FRAME_PART, frame), (MAP_PART, pitch_map)) if on]
    inputs = "\n".join(f"{i}. {p}" for i, p in enumerate(parts, 1))
    ax, ay = gt["actor_x"], gt["actor_y"]
    if parts:
        intro = "You are shown one moment from a football match:\n\n" + inputs
        actor_phrase = f"The on-ball player is marked by the gold star, at ({ax}, {ay})."
    else:
        # TEXT-ONLY ablation. Deliberately the MINIMAL diff from the vision prompt: the
        # enumerated visual inputs disappear (there are none) and the gold star is no longer
        # referenced (there is no map to point at). Every other word is unchanged.
        intro = "You are shown one moment from a football match."
        actor_phrase = f"The on-ball player is at ({ax}, {ay})."
    return TASK.format(
        intro=intro,
        actor_phrase=actor_phrase,
        roster=event.roster_text(answerable),
        attack_sentence=attack_sentence(gt["attack_dir"]),
    )
