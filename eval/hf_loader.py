"""Load the SportsD benchmark directly from a Hugging Face download.

The released dataset (``addisonwu05/sportsd``) ships the fixed, already-prepped event list
--- anonymised action maps, HUD-masked clips, run-up frames and decision freeze-frames ---
plus the answer keys. This
loader reads ``manifest.csv`` and the answer keys, resolves every stimulus path, and returns
the canonical 1421-event list. It sidesteps the raw-media discovery in ``dataset.py`` (which
needs the Google-Drive broadcast tree) entirely: given an HF download, the benchmark runs on
any machine with no Drive dependency.

It FAILS LOUDLY on any shortfall --- missing manifest rows, missing stimulus files, or a
missing answer key --- so a partial download can never silently shrink the benchmark. That is
the fixed, intended event list the pipeline otherwise lacked.

The clips are the one optional stimulus: the runner sends the run-up frames, the decision
frame and the map, not the video, so a download made with ``--exclude "*.mp4"`` loads fine and
``HFEvent.clip`` is None. A clip that IS present must be non-empty. ``HFEvent.decision`` is
None only for a download older than the revision that added ``decision.png``; run_hf.py
refuses to run on those, because the paper prompt needs the decision frame.

Usage
-----
    hf download addisonwu05/sportsd --repo-type dataset --local-dir ./sportsd --exclude "*.mp4"
    SPORTD_HF=./sportsd python eval/hf_loader.py           # validate a download
    # or, in code:
    from hf_loader import load_hf_events
    events = load_hf_events("./sportsd")                   # 1421 HFEvent, fail-loud
"""
from __future__ import annotations

import collections
import csv
import os
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

EXPECTED = {"men": 726, "women": 695}          # the released benchmark, per split
EXPECTED_TOTAL = EXPECTED["men"] + EXPECTED["women"]   # 1421


@dataclass(frozen=True)
class HFEvent:
    """One benchmark decision, with every stimulus resolved and its answer key attached."""
    uid: str
    split: str                       # "men" | "women"
    stratum: str                     # low_vaep | medium_vaep | high_vaep
    anon_map: Path                   # lettered, identity-free action map
    clip: Path | None                # HUD-masked broadcast clip; None if not downloaded
    frames: tuple[Path, ...]         # masked run-up frames sampled from the clip
    decision: Path | None            # HUD-masked freeze-frame at the decision instant
    attack_dir: str                  # "left_to_right" | "right_to_left" (for the prompt)
    astar: str                       # optimal action letter (a*)
    human: str                       # the player's actual choice
    v_optimal: float
    v_human: float
    options: dict[str, float]        # action letter -> VAEP expected value (for scoring)

    def score(self, answer: str | None) -> dict:
        """Score any answer from the options table alone (matches the released scoring).

        V_optimal = max option EV, V_chance = mean option EV. Ground-truth annotations
        do not override candidate values. Invalid answers receive the worst option value.
        """
        ev = self.options
        v_opt = max(ev.values())
        v_ch = sum(ev.values()) / len(ev)
        valid = answer in ev
        v = ev[answer] if valid else min(ev.values())
        span = v_opt - v_ch
        return {"regret": v_opt - v,
                "skill": (v - v_ch) / span if span > 0 else 1.0,
                "valid": valid, "correct": valid and v == v_opt}


def _root(hf_dir: str | os.PathLike | None) -> Path:
    p = hf_dir or os.environ.get("SPORTD_HF")
    if not p:
        sys.exit("set SPORTD_HF=/path/to/sportsd (the dir containing manifest.csv), "
                 "or pass hf_dir to load_hf_events()")
    root = Path(p).expanduser().resolve()
    if not (root / "manifest.csv").is_file():
        sys.exit(f"no manifest.csv under {root} -- is this a SportsD HF download?")
    return root


def _ground_truth(root: Path, split: str) -> dict[str, dict]:
    f = root / "answer_key" / f"{split}_ground_truth.csv"
    if not f.is_file():
        sys.exit(f"missing answer key: {f}")
    with f.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    out = {r["uid"]: r for r in rows}
    if len(out) != len(rows):
        sys.exit(f"duplicate ground-truth UID: {f}")
    return out


def _options(root: Path, split: str) -> dict[str, dict[str, float]]:
    f = root / "answer_key" / f"{split}_options.csv"
    if not f.is_file():
        sys.exit(f"missing options: {f}")
    out: dict[str, dict[str, float]] = collections.defaultdict(dict)
    with f.open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            value = float(r["ev"])
            if not math.isfinite(value) or not re.fullmatch(r"[A-Z]|SHOOT", r["action"]):
                sys.exit(f"invalid option: {r['uid']}")
            # Match dict(zip(action, ev)) in the hosted scoring example: last row wins.
            out[r["uid"]][r["action"]] = value
    return out


def load_hf_events(hf_dir: str | os.PathLike | None = None,
                   split: str | None = None,
                   strict: bool = True) -> list[HFEvent]:
    """Return the canonical benchmark events from an HF download.

    ``split`` restricts to "men" or "women". ``strict`` (default) fails loudly on any
    shortfall; set it False to load whatever is present (for debugging a partial download).
    """
    root = _root(hf_dir)
    if split not in (None, "men", "women"):
        sys.exit(f"unknown split: {split}")
    splits = (split,) if split else ("men", "women")
    GT = {s: _ground_truth(root, s) for s in splits}
    OPT = {s: _options(root, s) for s in splits}
    seen = {s: set() for s in splits}

    events: list[HFEvent] = []
    problems: list[str] = []
    for r in csv.DictReader((root / "manifest.csv").open(encoding="utf-8")):
        s, uid = r["split"], r["uid"]
        if split and s != split:
            continue
        if s not in GT:
            sys.exit(f"unknown manifest split: {s}")
        if uid in seen[s]:
            sys.exit(f"duplicate manifest UID: {s}/{uid}")
        seen[s].add(uid)
        g = GT[s].get(uid)
        opt = OPT[s].get(uid)
        if g is None or not opt:
            problems.append(f"{uid}: no answer key")
            continue
        base = root / "data" / s / uid
        amap = root / r["map"]
        clip = root / r["clip"]
        for path in (base, amap, clip):
            if not path.resolve().is_relative_to(root):
                sys.exit(f"path outside download: {uid}")
        frames = tuple(sorted((base / "frames").glob("*.jpg")))
        decision = (root / r["decision"]) if r.get("decision") else None
        if decision is not None and not decision.resolve().is_relative_to(root):
            sys.exit(f"path outside download: {uid}")
        for p in (amap, *frames, *([decision] if decision else [])):
            if not p.is_file() or p.stat().st_size == 0:
                problems.append(f"{uid}: missing or empty {p.name}")
        if clip.is_file():
            if clip.stat().st_size == 0:
                problems.append(f"{uid}: empty {clip.name}")
        else:
            clip = None                       # clips are optional (excluded downloads)
        if not frames or len(frames) != int(r["n_frames"]):
            problems.append(f"{uid}: expected {r['n_frames']} frames, found {len(frames)}")
        if strict:
            try:
                from PIL import Image
            except ImportError:
                sys.exit("Image validation requires Pillow: pip install Pillow")
            for p in (amap, *frames, *([decision] if decision else [])):
                try:
                    with Image.open(p) as image:
                        image.load()
                except (OSError, ValueError, SyntaxError) as exc:
                    problems.append(f"{uid}: invalid image {p.name}: {exc}")
        events.append(HFEvent(
            uid=uid, split=s, stratum=g["stratum"],
            anon_map=amap, clip=clip, frames=frames, decision=decision,
            attack_dir=g.get("attack_dir", "left_to_right"),
            astar=g["astar_letter"], human=g["human_letter"],
            v_optimal=float(g["V_optimal"]), v_human=float(g["V_human"]),
            options=dict(opt)))

    if strict:
        for s in splits:
            if seen[s] != set(GT[s]) or seen[s] != set(OPT[s]):
                problems.append(f"{s}: manifest and answer-key UID sets differ")
        by = collections.Counter(e.split for e in events)
        if split is None and len(events) != EXPECTED_TOTAL:
            sys.exit(f"expected {EXPECTED_TOTAL} events, loaded {len(events)} "
                     f"-- the download is incomplete")
        for sp, n in EXPECTED.items():
            if split in (None, sp) and by.get(sp, 0) != n:
                sys.exit(f"{sp}: expected {n} events, got {by.get(sp, 0)} -- incomplete download")
        if problems:
            sys.exit(f"{len(problems)} stimulus/answer-key problems, e.g.:\n  "
                     + "\n  ".join(problems[:10]))
    return events


if __name__ == "__main__":
    evs = load_hf_events(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"OK: loaded {len(evs)} events  {dict(collections.Counter(e.split for e in evs))}")
    print("strata:", dict(collections.Counter(e.stratum for e in evs)))
    e = evs[0]
    print(f"sample {e.uid}: a*={e.astar} human={e.human} "
          f"n_options={len(e.options)} n_frames={len(e.frames)}")
    print(f"  map={e.anon_map.name} decision={e.decision.name if e.decision else '(absent)'} "
          f"clip={e.clip.name if e.clip else '(not downloaded)'}")
    print(f"  score(a*)   = {e.score(e.astar)}")
    print(f"  score(human)= {e.score(e.human)}")
