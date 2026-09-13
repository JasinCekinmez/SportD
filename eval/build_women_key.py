"""Build the WOMEN answer key, reusing emit_answer_key.process() unchanged.

The women caches (women_caches/) have the SAME schema as men, so the
only difference is the three paths (media / maps / caches). We repoint dataset + the
emit_answer_key CACHES reference to the women trees at runtime and write SEPARATE outputs
(women_ground_truth.csv / women_options.csv) so the men key is untouched.

    python build_women_key.py
"""
from __future__ import annotations
import csv
from collections import Counter
from pathlib import Path

import dataset as D
import emit_answer_key as EK

import os
REPO = D.REPO
# --- repoint everything to the WOMEN trees (men config left intact on disk) ---
D.MEDIA  = Path(os.environ.get("SPORTD_WOMEN_MEDIA", REPO.parent / "women_videos" / "women_annotation_videos"))
D.STIM   = Path(os.environ.get("SPORTD_WOMEN_STIM", REPO.parent / "women_videos" / "women_annotation_folder"))
D.CACHES = REPO / "women_caches"
EK.CACHES = D.CACHES          # emit_answer_key.load_caches() globs this (bound at its import)

HERE = Path(__file__).resolve().parent


def wteam(t: str) -> str:
    """Women cache team names carry a ' Women's' suffix ('Argentina Women's') that the
    stimulus filenames drop ('Argentina'). Strip it, then match men-style (NFC, no spaces)."""
    return D.nfc(t).replace("Women's", "").replace("Women", "").replace(" ", "").strip()


def women_load_caches() -> dict[str, dict]:
    """Like emit_answer_key.load_caches but keys team via wteam() (strips ' Women's')."""
    import glob, pickle
    out: dict[str, dict] = {}
    for path in sorted(glob.glob(str(D.CACHES / "*.pkl"))):
        try:
            d = pickle.load(open(path, "rb"))
        except Exception as exc:
            print(f"  ! {Path(path).name}: {type(exc).__name__}"); continue
        by = {}
        for r in d["recs"]:
            k = (r["minute"], r["second"], wteam(r["team"]), D.nfc(r["player"]).replace(" ", ""))
            by[k] = r
        out[d["folder"]] = by
    return out


def main() -> None:
    caches = women_load_caches()
    events = D.load_events()
    print(f"women media: {D.MEDIA}\nwomen maps : {D.STIM}\nwomen caches: {D.CACHES}")
    print(f"runnable women events (clip+frame+map): {len(events)} across "
          f"{len({e.game for e in events})} games")

    gt, opts, notes, unjoined = [], [], [], []
    for e in events:
        by = caches.get(e.game)
        if by is None:
            unjoined.append(f"{e.uid}: no cache for game {e.game}"); continue
        mm, ss = e.mmss
        rec = by.get((mm, ss, wteam(e.team), D.nfc(e.player).replace(" ", "")))
        if rec is None:
            unjoined.append(f"{e.uid}: no cache record"); continue
        try:
            g, o = EK.process(e, rec, notes)
        except Exception as ex:
            unjoined.append(f"{e.uid}: process() {type(ex).__name__}: {ex}"); continue
        gt.append(g); opts.extend(o)

    if unjoined:
        print(f"\nWARNING: {len(unjoined)}/{len(events)} events did not join:")
        for u in unjoined[:12]:
            print(f"  ! {u}")
        if len(unjoined) > 12:
            print(f"  ... and {len(unjoined) - 12} more")

    if not gt:
        raise SystemExit("nothing joined - refusing to emit")

    for name, rows in (("women_ground_truth.csv", gt), ("women_options.csv", opts)):
        with (HERE / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    n = len(gt)
    print(f"\nwrote women_ground_truth.csv ({n} events, {len({r['game'] for r in gt})} games) "
          f"and women_options.csv ({len(opts)} candidate actions)")
    print("  strata:", dict(Counter(r["stratum"] for r in gt)))
    shoot = sum(r["astar_letter"] == "SHOOT" for r in gt)
    imit = sum(r["human_letter"] == r["astar_letter"] for r in gt)
    print(f"  always-SHOOT match: {shoot}/{n} ({shoot/n:.0%}) | imitate-human match: "
          f"{imit}/{n} ({imit/n:.0%})")


if __name__ == "__main__":
    main()
