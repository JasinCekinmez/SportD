"""Belief-vs-EV consistency elicitation, multi-provider.

Per event, three SEPARATE calls in SEPARATE contexts (fresh each time, so the model
cannot see its own earlier numbers and fake consistency):
    Q1  probability of success for each legal action
    Q2  value IF it succeeds
    Q3  the model's own holistic expected value

Same stimuli as the decision eval (freeze-frame + anonymised pitch map + roster table),
same identity-free framing, same provider layer (bench.Model -> key rotation + retry).
Writes responses/responses_<model>.json in the shape consistency_score.py wants:
    { uid: {"q1_prob":[...], "q2_value":[...], "q3_ev":[...]}, ... }

    python eval/run_beliefs.py --model gemini-3.5-flash --limit 5      # smoke
    python eval/run_beliefs.py --model gemini-3.5-flash                # all events
    python eval/run_beliefs.py --model claude-opus-4-8
    python eval/run_beliefs.py --model gpt-5.6-sol
    python eval/run_beliefs.py --model grok-4.5
    python analysis/consistency_score.py responses/responses_gemini-3.5-flash.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dataset import load_events
import prompt as prompt_mod
import bench

HERE = Path(__file__).resolve().parent
# Bench selector (see dataset.py): SPORTD_BENCH=women namespaces prepped/key/outputs.
_WOMEN = os.environ.get("SPORTD_BENCH", "men").lower() == "women"
_W = "women_" if _WOMEN else ""
PREPPED = HERE / ("prepped_women" if _WOMEN else "prepped")
OPTIONS = HERE / f"{_W}options.csv"
GROUND_TRUTH = HERE / f"{_W}ground_truth.csv"


def load_gt() -> dict[str, dict]:
    with GROUND_TRUTH.open(newline="", encoding="utf-8") as fh:
        return {r["uid"]: r for r in csv.DictReader(fh)}


def load_actions() -> dict[str, list[str]]:
    """{uid: [legal action letters ... , 'SHOOT']} straight from the answer key."""
    out: dict[str, list[str]] = {}
    with OPTIONS.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["uid"], []).append(r["action"])
    return out


CONTEXT = """\
You are shown one moment from a football match: a FREEZE-FRAME at the moment the on-ball \
player controls the ball, and a top-down PITCH MAP of that same instant (gold star = the \
player on the ball, light blue = his team T, navy = opponents O).

Here is the map as a table. Coordinates are in metres on a 105 x 68 pitch.

{roster}

The on-ball player is marked by the gold star, at ({actor_x}, {actor_y}). {attack_sentence}

The player's legal actions are exactly: {actions}.
(Each letter = a pass to that teammate; SHOOT = shoot at goal.)"""

CONTEXT_TEXT = """\
You are shown one moment from a football match.

Here is the map as a table. Coordinates are in metres on a 105 x 68 pitch.

{roster}

The on-ball player is at ({actor_x}, {actor_y}). {attack_sentence}

The player's legal actions are exactly: {actions}.
(Each letter = a pass to that teammate; SHOOT = shoot at goal.)"""

Q_PROB = """For each legal action, estimate the PROBABILITY IT SUCCEEDS - a pass \
"succeeds" if it reaches the intended teammate; a shot "succeeds" if it scores. Rank the \
actions from most likely to least likely to succeed, and give the probability (0-1) for \
each.
Output ONLY JSON, best first: [{"action":"A","prob":0.90}, ...]"""

Q_VALUE = """For each legal action, estimate its VALUE ASSUMING IT SUCCEEDS - how much \
the resulting situation raises your team's chance of scoring soon (0-1 scale, a goal = 1). \
Judge each action as if it worked; ignore how likely it is to work. Rank the actions from \
highest to lowest value-if-successful, and give the value (0-1) for each.
Output ONLY JSON, best first: [{"action":"A","value":0.10}, ...]"""

Q_EV = """For each legal action, estimate its EXPECTED VALUE - how much it raises your \
team's chance of scoring, accounting for BOTH how likely it is to work AND how good the \
result would be. Rank the actions from best to worst expected value, and give the expected \
value (0-1) for each.
Output ONLY JSON, best first: [{"action":"A","ev":0.30}, ...]"""

# The decision question is NOT a new prompt: it is the benchmark's own decision prompt
# (prompt.build -> "ANSWER: <letter>"), the same text the paper's decision eval and appendix
# use, just with video=False so the choice sees exactly the stimuli the belief questions see.
# Marked by this sentinel and built per-event in elicit_one().
Q_DECISION = "__BENCH_DECISION_PROMPT__"

# "full"     = the original decomposition (prob / value-if-success / EV), no decision.
# "decision" = action + prob + EV, matched conditions: the choice is elicited on the SAME
#              stimuli as the beliefs (still a separate, history-free call), and the raw
#              value-if-success question is dropped (degenerate for SHOOT, see notes).
QSETS = {
    "full": [("q1_prob", Q_PROB), ("q2_value", Q_VALUE), ("q3_ev", Q_EV)],
    "decision": [("q1_prob", Q_PROB), ("q3_ev", Q_EV), ("decision", Q_DECISION)],
    "action": [("decision", Q_DECISION)],   # just the benchmark decision, 1 call/event
}
QUESTIONS = QSETS["full"]


def parse_json_list(text: str) -> list | None:
    """Pull the first JSON array out of a reply, tolerating ```json fences and prose."""
    if not text:
        return None
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def elicit_one(model: bench.Model, e, g, acts: list[str], questions=None,
               modality: str = "vision") -> dict | None:
    """The independent calls for one event. None if any reply won't parse.

    modality='text' sends NO images: the roster table (letters, team, x, y) is the whole
    observation. Everything else - questions, parsing, independence - is unchanged.
    """
    questions = questions or QUESTIONS
    vis = (modality == "vision")
    answerable = {a for a in acts if a != "SHOOT"}
    frame = PREPPED / f"{e.uid}_masked.png"
    anon = PREPPED / f"{e.uid}_anon_map.png"
    images = [frame, anon] if vis else []
    context = (CONTEXT if vis else CONTEXT_TEXT).format(
        roster=e.roster_text(answerable),
        actor_x=g["actor_x"], actor_y=g["actor_y"],
        attack_sentence=prompt_mod.attack_sentence(g["attack_dir"]),
        actions=", ".join(acts),
    )
    entry = {}
    for key, q in questions:
        if key == "decision":
            # the benchmark's OWN decision prompt, video off so it sees the same stimuli
            # as the belief questions; parsed with the same ANSWER: <letter> parser.
            text = prompt_mod.SYSTEM + "\n\n" + prompt_mod.build(
                e, g, answerable, video=False, frame=vis, pitch_map=vis)
            reply = model.ask(text, images, None)      # fresh call, no shared history
            a = bench.parse_answer(reply or "")
            if a not in acts:
                return None
            entry[key] = a
            continue
        text = prompt_mod.SYSTEM + "\n\n" + context + "\n\n" + q
        reply = model.ask(text, images, None)          # fresh call, no shared history
        parsed = parse_json_list(reply or "")
        if parsed is None:
            return None
        entry[key] = parsed
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--game", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=0,
                    help="concurrent events; default = number of keys for the provider")
    ap.add_argument("--qset", choices=tuple(QSETS), default="full",
                    help="'full' = prob/value/EV; 'decision' = action+prob+EV; 'action' = decision only")
    ap.add_argument("--modality", choices=("vision", "text"), default="vision",
                    help="'text' sends no images: the roster table is the whole observation")
    args = ap.parse_args()
    questions = QSETS[args.qset]

    bench.load_dotenv()
    gt = load_gt()
    actions = load_actions()
    events = load_events(args.game or None)
    events = [e for e in events if e.uid in gt and e.uid in actions
              and (PREPPED / f"{e.uid}_masked.png").exists()
              and (PREPPED / f"{e.uid}_anon_map.png").exists()]
    if args.limit:
        events = events[: args.limit]

    model = bench.Model(args.model, send_video=False)   # beliefs: frame + map, no video
    workers = args.workers or max(4, model.n_keys)

    suffix = "" if args.modality == "vision" else "__text"
    out_path = Path(args.out or HERE / "responses" / f"responses_{_W}{args.model}{suffix}.json")
    results: dict[str, dict] = {}
    if out_path.exists():
        results = json.loads(out_path.read_text() or "{}")
    todo = [e for e in events if e.uid not in results]
    print(f"model={args.model}  provider={model.provider}  keys={model.n_keys}  "
          f"workers={workers}  qset={args.qset}  modality={args.modality}  events={len(events)} (todo {len(todo)})  ~{len(todo)*len(questions)} calls",
          flush=True)

    lock = threading.Lock()
    done = [0]

    def work(e):
        try:
            entry = elicit_one(model, e, gt[e.uid], actions[e.uid], questions, args.modality)
            tag = "ok " if entry else "BAD json"
        except Exception as ex:
            entry, tag = None, f"ERR {type(ex).__name__}"
        with lock:
            if entry:
                results[e.uid] = entry
                out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
            done[0] += 1
            print(f"[{done[0]}/{len(todo)}] {tag:<12} {e.uid}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, todo))

    print(f"\nwrote {len(results)} events -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
