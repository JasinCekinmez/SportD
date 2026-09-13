"""Build an annotator handoff package: player maps ONLY (action maps carry
Delta/a* and must never reach annotators) + the filtered fill template.

    python build_handoff.py                # batch 1 = BATCH1 games
    python build_handoff.py GAME1 GAME2    # explicit game folders
"""
import csv, glob, os, shutil, sys

BATCH1 = ["CRC_GER_GAME", "NED_USA_GAME", "ESP_CRC_GAME", "POL_ARG_GAME",
          "JPN_CRO_GAME", "CRO_CAN_GAME", "CMR_BRA_GAME", "FRA_POL_GAME",
          "CRO_BEL_GAME", "GER_JPN_GAME"]

OUT = "handoff_batch1"

INSTRUCTIONS = """\
# Jersey annotation instructions

Each frozen moment comes as TWO images with the same base name:

  <name>_player_map.png  - the clean map. Read the player positions off this.
  <name>_roster_map.png  - the same moment, plus the squad panels listing every
                           player on the pitch at that minute (jersey, name,
                           position). Use it to look numbers up.

The dots, letters and positions are IDENTICAL in both -- the roster map just
adds the reference panels. Work from whichever you prefer.

The gold star is the on-ball player (named in the map title). Every other
visible player is a lettered dot: blue = the on-ball player's team (T), navy
= opponents (O).

An arrow above each map, and the map title, state which way the on-ball team
is attacking. TRUST THE ARROW, NOT THE CAMERA -- the broadcast view may be
mirrored or rotated relative to the map, so match on the shape of the player
positions, not on which way the play appears to run on screen.

Your task: for every lettered dot, identify the player's jersey number from
the match video around the game clock shown in the map title (scrub a few
seconds either side of the timestamp). Your answer must be one of the players
listed in the roster panels for that team.

Fill the template CSV (one row per letter, `x,y` locate the dot on the map's
axes):

- `jersey`  - the shirt number, digits only.
- `visibility` - exactly one of:
    - `clear`   - you read the number (or the player is unmistakable).
    - `partial` - number not readable; inferred from position/build/kit.
    - `unseen`  - cannot identify. Leave `jersey` EMPTY in this case only.
- `notes` - optional free text (e.g. "occluded by referee").

Rules:
- `jersey` filled if and only if `visibility` is not `unseen`.
- One number per letter; the same jersey must not appear twice within the
  same team on one map. If two dots could swap, mark the less certain one
  `partial` and note it.
- Do not guess from the roster alone -- if the video doesn't support an
  identification, use `unseen`.
- If the map itself looks wrong (e.g. a dot with no plausible player), note
  it and move on.
"""


def main(games):
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    copied = 0
    for g in games:
        for kind in ("_player_map.png", "_roster_map.png"):
            for src in sorted(glob.glob(os.path.join("stimuli", g, "*", "*" + kind))):
                stratum = os.path.basename(os.path.dirname(src))
                dst_dir = os.path.join(OUT, g, stratum)
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(src, dst_dir)
                copied += 1

    keep = set(games)
    with open("annotation_template.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["game"] in keep]
        fields = list(rows[0].keys())
    with open(os.path.join(OUT, "annotation_template_batch1.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(OUT, "INSTRUCTIONS.md"), "w") as f:
        f.write(INSTRUCTIONS)

    leaked = glob.glob(os.path.join(OUT, "*", "*", "*action_map*"))
    assert not leaked, f"action maps leaked into handoff: {leaked[:3]}"
    print(f"{OUT}/: {copied} player maps, {len(rows)} template rows, "
          f"{len(games)} games")


if __name__ == "__main__":
    main(sys.argv[1:] or BATCH1)
