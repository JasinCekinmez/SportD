"""Locate every runnable benchmark event across all games.

An event is RUNNABLE only if all four stimuli exist:
    clip + freeze-frame  (annotation_videos 2/<GAME>/<stratum>/...)
    player_map.csv       (stimuli/<GAME>/<stratum>/...)
and its game has a cache in caches/ (for the answer key).

Two layout quirks the media tree actually has, both of which silently drop events if
you assume otherwise:

  * Some games nest media under clip/ and image/ subdirs; others dump the files straight
    into the stratum folder. We match on the file's extension, not its parent directory.
  * Filenames carry diacritics (Pašalić, Modrić) and the two trees do not agree on
    Unicode normalisation, so NFC-normalise every stem before comparing. Without this
    the accented players silently fail to join.
"""
from __future__ import annotations

import csv
import os
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent          # the SportsDecisionBench checkout
STIM = REPO / "stimuli"                                  # the CLEAN maps (no side panels, no ON BALL callout)
CACHES = REPO / "caches"                                 # scored decisions (answer key source)

# THE one media source: the broadcast clips + freeze-frames. They are not in git (see the
# Hugging Face release); by default we look for an `annotation_videos/` folder next to the
# checkout, or wherever SPORTD_MEDIA points. One source, no fallbacks.
MEDIA = Path(os.environ.get("SPORTD_MEDIA", REPO.parent / "annotation_videos"))

# Bench selector: default MEN. Set env SPORTD_BENCH=women to repoint every path (maps,
# caches, media) at the women trees (2023 Women's World Cup). Opt-in, so a men run is never
# affected. The women caches ship in the repo (women_caches/); the women maps/clips live
# under a sibling women_videos/ tree (or SPORTD_WOMEN_MEDIA / SPORTD_WOMEN_STIM).
if os.environ.get("SPORTD_BENCH", "men").lower() == "women":
    STIM = Path(os.environ.get("SPORTD_WOMEN_STIM", REPO.parent / "women_videos" / "women_annotation_folder"))
    CACHES = REPO / "women_caches"
    MEDIA = Path(os.environ.get("SPORTD_WOMEN_MEDIA", REPO.parent / "women_videos" / "women_annotation_videos"))

CLIP_EXT = {".mov", ".mp4"}
IMG_EXT = {".png", ".jpeg", ".jpg"}
STRATA = ("low_vaep", "medium_vaep", "high_vaep")
# Some exports nest annotated freeze-frames (answer burned in) under labeled_image/ next to
# image/. They share the clean frame's stem, so never scan them - the stimulus is the clean
# broadcast frame only.
SKIP_SUBDIRS = {"labeled_image"}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


@dataclass(frozen=True)
class Event:
    game: str
    stratum: str
    stem: str
    clip: Path
    frame: Path
    table: Path          # player_map.csv

    @property
    def uid(self) -> str:
        """Unique across games. Stems can collide (England appear in three fixtures)."""
        return f"{self.game}__{self.stem}"

    @property
    def minute(self) -> str:
        mm, ss = self.stem[:6].split("m")
        return f"{int(mm)}:{ss}"

    @property
    def mmss(self) -> tuple[int, int]:
        mm, ss = self.stem[:6].split("m")
        return int(mm), int(ss)

    @property
    def team(self) -> str:
        return self.stem[7:].split("_", 1)[0]

    @property
    def player(self) -> str:
        return self.stem[7:].split("_", 1)[1]

    def players(self) -> list[dict]:
        with self.table.open(newline="", encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))

    def teammates(self) -> list[dict]:
        return [r for r in self.players() if r["team"] == "T"]

    def roster_text(self, answerable: set[str] | None = None) -> str:
        """The player table as text - deliberately WITHOUT team_name.

        The CSV carries team_name ("Argentina" / "Croatia"), which names the fixture and
        would let the model recognise the match and recall what actually happened. T/O is
        all it needs to reason. See anonymize_maps.py for the same reasoning on the image.

        `answerable` is the set of letters that actually have a scored option. The upstream
        map and the upstream option set are built by two different functions with different
        exclusion rules - render_maps.player_map() letters every teammate except one within
        0.5m of the ball, while counterfactual.candidate_receivers() also drops the
        goalkeeper and anyone within 2.0m. So ~1% of lettered teammates have no EV and
        cannot be scored. Offering them as choices would let the model pick an answer we
        then mark "invalid" rather than wrong, which is not its fault. We list only the
        answerable ones; the rest still appear on the map as unlabelled dots, because they
        are really on the pitch and they shape the geometry.
        """
        lines = ["letter  team  x    y"]
        for r in self.players():
            if answerable is not None and r["team"] == "T" and r["letter"] not in answerable:
                continue
            lines.append(f"{r['letter']:<6}  {r['team']:<4}  {r['x']:>3}  {r['y']:>3}")
        return "\n".join(lines)


# Three naming quirks in the Drive tree. Each one silently drops real events if ignored.
#
# 1. Google Drive appends a localised "copy of" AFTER the extension:
#    "074m46_Morocco_Ounahi.mp4의 사본". It is stored NFD, so it only matches once
#    NFC-normalised. All 59 such files are ORPHANS - the only copy of that file - so
#    skipping them (which any naive splitext does) loses whole games, MAR_POR included.
COPY_SUFFIXES = ("의 사본", " - Copy", " copy")

# 2. Some games name media `<stem>_clip.mp4` / `<stem>_image.png` rather than
#    `<stem>.mp4` / `<stem>.png` (CMR_SRB, CMR_BRA).
MEDIA_SUFFIXES = ("_clip", "_image", "_frame")

# 3. JPN_CRO_GAME has 104 MAP files (player_map.png / action_map.png) misfiled into the
#    VIDEOS tree. A bare ".png" test accepts a pitch diagram as a broadcast freeze-frame
#    and would feed it to the model as footage. Exclude maps by name, everywhere.
MAP_MARKERS = ("_player_map", "_action_map")


def _clean(fname: str) -> str:
    n = nfc(fname)
    changed = True
    while changed:
        changed = False
        for suf in COPY_SUFFIXES:
            if n.endswith(suf):
                n, changed = n[: -len(suf)].strip(), True
    return n


def _parse(fname: str) -> tuple[str, str] | None:
    """(stem, slot) for a media file, or None if it is not broadcast media."""
    stem, ext = os.path.splitext(_clean(fname))
    ext = ext.lower()
    slot = "clip" if ext in CLIP_EXT else "frame" if ext in IMG_EXT else None
    if slot is None or any(m in stem for m in MAP_MARKERS):
        return None
    for suf in MEDIA_SUFFIXES:
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
    return nfc(stem), slot


def _scan_media() -> dict[tuple[str, str, str], dict[str, Path]]:
    found: dict[tuple[str, str, str], dict[str, Path]] = {}
    if not MEDIA.is_dir():
        return found
    for root, _, files in os.walk(MEDIA, followlinks=True):
        rel = Path(root).relative_to(MEDIA).parts
        if len(rel) < 2 or rel[1] not in STRATA:
            continue
        if len(rel) >= 3 and rel[2] in SKIP_SUBDIRS:   # annotated frames, never the stimulus
            continue
        game, stratum = rel[0], rel[1]
        for f in files:
            if f.startswith("."):
                continue
            parsed = _parse(f)
            if parsed:
                stem, slot = parsed
                found.setdefault((game, stratum, stem), {}).setdefault(slot, Path(root) / f)
    return found


def load_events(game: str | None = None) -> list[Event]:
    media = _scan_media()
    events: list[Event] = []
    for (g, stratum, stem), paths in sorted(media.items()):
        if game and g != game:
            continue
        if "clip" not in paths or "frame" not in paths:
            continue
        table = STIM / g / stratum / f"{stem}_player_map.csv"
        if not table.exists():
            continue
        events.append(Event(game=g, stratum=stratum, stem=stem,
                            clip=paths["clip"], frame=paths["frame"], table=table))
    return events


if __name__ == "__main__":
    import collections

    evs = load_events()
    print(f"{len(evs)} runnable events across {len({e.game for e in evs})} games")
    by = collections.Counter(e.stratum for e in evs)
    print("  strata:", {k: by[k] for k in STRATA})
    print()
    per = collections.Counter(e.game for e in evs)
    for g, n in per.most_common():
        s = collections.Counter(e.stratum for e in evs if e.game == g)
        print(f"  {g:<16} {n:>3}   low={s['low_vaep']:<2} med={s['medium_vaep']:<2} "
              f"high={s['high_vaep']}")

    media = _scan_media()
    no_clip = sum(1 for v in media.values() if "clip" not in v)
    no_frame = sum(1 for v in media.values() if "frame" not in v)
    no_map = [k for k, v in media.items() if len(v) == 2
              and not (STIM / k[0] / k[1] / f"{k[2]}_player_map.csv").exists()]
    print(f"\nsource: {MEDIA}")
    print(f"not yet runnable: {no_clip} no clip, {no_frame} no freeze-frame, "
          f"{len(no_map)} complete media but no player_map.csv")
    if no_map:
        import collections
        print("  missing player_map.csv:",
              dict(collections.Counter(g for g, _, _ in no_map)))

    if not evs:
        sys.exit(f"0 runnable events -- no media under {MEDIA}. Point SPORTD_MEDIA at the "
                 "broadcast tree, or run the benchmark from the Hugging Face release with "
                 "eval/run_hf.py (no media tree needed).")
