"""Stage the SportsD public release for the Hugging Face Hub.

Ships three things, nothing else:
  1. STIMULI  - anonymized action map + HUD-masked clip + 8 masked run-up frames + the
                HUD-masked decision freeze-frame per event (everything bench.py's map
                prompt sends, so eval/run_hf.py reproduces the paper protocol)
  2. ANSWER KEYS - ground_truth + options (men and women), the machine-readable labels
  3. MODEL RESPONSES - the per-action belief/value/EV probes for every model

Identity safety: only the *_anon_map.png, *_masked.mp4, *_masked.png and 0.55s_masked frames
are shipped. The raw (un-masked, identity-revealing) maps/clips are never staged.

Join: the canonical uid is `<GAME>__<stem>` (with diacritics) from ground_truth.csv.
Media filenames are inconsistently ASCII-folded and men's maps drop the game prefix,
so we fold both sides (NFKD, drop combining marks, drop spaces/dots) and match.

Staging uses hardlinks (same filesystem) so no disk is duplicated.
"""
from __future__ import annotations
import csv, glob, json, os, shutil, sys, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "hf_stage")
# The prepped media trees bench.py writes (eval/prepped, eval/prepped_women); override when
# they live outside this checkout.
PREPPED_MEN = os.environ.get("SPORTD_PREPPED", os.path.join(HERE, "prepped"))
PREPPED_WOMEN = os.environ.get("SPORTD_PREPPED_WOMEN", os.path.join(HERE, "prepped_women"))


def fold(s: str) -> str:
    """Aggressive match key: strip diacritics, spaces, dots, lowercase."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    # the renamer deletes non-decomposable non-ASCII letters (æ, ø): "Mæhle" -> "Mhle".
    # drop any remaining non-ASCII so both sides fold identically.
    s = s.encode("ascii", "ignore").decode()
    return s.replace(" ", "").replace(".", "").replace("_", "").lower()


def read_uids(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        return [r["uid"] for r in csv.DictReader(f)]


def index_maps(prepped, has_game_prefix):
    """fold-key -> abs path of *_anon_map.png"""
    idx = {}
    for p in glob.glob(os.path.join(prepped, "*_anon_map.png")):
        name = os.path.basename(p)[: -len("_anon_map.png")]
        idx[fold(name)] = p
    return idx


def index_clips(prepped):
    idx = {}
    for p in glob.glob(os.path.join(prepped, "*_0.55s_masked.mp4")):
        name = os.path.basename(p)[: -len("_0.55s_masked.mp4")]
        idx[fold(name)] = p
    return idx


def index_decisions(prepped):
    """fold-key -> abs path of the HUD-masked decision freeze-frame (*_masked.png)."""
    idx = {}
    for p in glob.glob(os.path.join(prepped, "*_masked.png")):
        name = os.path.basename(p)[: -len("_masked.png")]
        idx[fold(name)] = p
    return idx


def index_framedirs(prepped):
    idx = {}
    root = os.path.join(prepped, "frames")
    for d in os.listdir(root):
        sub = os.path.join(root, d, "0.55s_masked")
        if os.path.isdir(sub):
            idx[fold(d)] = sub
    return idx


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def stage_split(split, prepped, gt_csv, map_needs_stem):
    uids = read_uids(gt_csv)
    maps = index_maps(prepped, not map_needs_stem)
    clips = index_clips(prepped)
    frames = index_framedirs(prepped)
    decisions = index_decisions(prepped)
    rows, miss = [], {"map": 0, "clip": 0, "frames": 0, "decision": 0}
    for uid in uids:
        # match key: for men maps the file is <stem> only; try full uid then stem
        full = fold(uid)
        stem = fold(uid.split("__", 1)[1]) if "__" in uid else full
        base = os.path.join(OUT, "data", split, uid)
        row = {"uid": uid, "split": split, "map": "", "clip": "", "n_frames": 0, "decision": ""}

        mp = maps.get(full) or maps.get(stem)
        if mp:
            link(mp, os.path.join(base, "anon_map.png"))
            row["map"] = f"data/{split}/{uid}/anon_map.png"
        else:
            miss["map"] += 1

        cp = clips.get(full) or clips.get(stem)
        if cp:
            link(cp, os.path.join(base, "clip.mp4"))
            row["clip"] = f"data/{split}/{uid}/clip.mp4"
        else:
            miss["clip"] += 1

        dp = decisions.get(full) or decisions.get(stem)
        if dp:
            link(dp, os.path.join(base, "decision.png"))
            row["decision"] = f"data/{split}/{uid}/decision.png"
        else:
            miss["decision"] += 1

        fd = frames.get(full) or frames.get(stem)
        if fd:
            fs = sorted(glob.glob(os.path.join(fd, "*.jpg")))
            for f in fs:
                link(f, os.path.join(base, "frames", os.path.basename(f)))
            row["n_frames"] = len(fs)
        if not row["n_frames"]:
            miss["frames"] += 1
        rows.append(row)
    return rows, miss, len(uids)


def stage_keys():
    dst = os.path.join(OUT, "answer_key")
    os.makedirs(dst, exist_ok=True)
    pairs = [
        ("ground_truth.csv", "men_ground_truth.csv"),
        ("options.csv", "men_options.csv"),
        ("women_ground_truth.csv", "women_ground_truth.csv"),
        ("women_options.csv", "women_options.csv"),
    ]
    for src, name in pairs:
        s = os.path.join(HERE, src)
        if os.path.exists(s):
            shutil.copy2(s, os.path.join(dst, name))


def stage_responses():
    dst_m = os.path.join(OUT, "responses", "men")
    dst_w = os.path.join(OUT, "responses", "women")
    os.makedirs(dst_m, exist_ok=True)
    os.makedirs(dst_w, exist_ok=True)
    n = 0
    for p in glob.glob(os.path.join(HERE, "responses", "responses_*.json")):
        b = os.path.basename(p)
        if "smoke" in b:
            continue
        if b.startswith("responses_women_"):
            model = b[len("responses_women_"):]
            shutil.copy2(p, os.path.join(dst_w, "responses_" + model))
        else:
            model = b[len("responses_"):]
            shutil.copy2(p, os.path.join(dst_m, "responses_" + model))
        n += 1
    return n


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    men_rows, men_miss, men_n = stage_split(
        "men", PREPPED_MEN,
        os.path.join(HERE, "ground_truth.csv"), map_needs_stem=True)
    wom_rows, wom_miss, wom_n = stage_split(
        "women", PREPPED_WOMEN,
        os.path.join(HERE, "women_ground_truth.csv"), map_needs_stem=False)
    stage_keys()
    n_resp = stage_responses()

    manifest = os.path.join(OUT, "manifest.csv")
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "split", "map", "clip", "n_frames", "decision"])
        w.writeheader()
        w.writerows(men_rows + wom_rows)

    print(f"MEN   n={men_n}  missing {men_miss}")
    print(f"WOMEN n={wom_n}  missing {wom_miss}")
    print(f"response files staged: {n_resp}")
    print(f"manifest rows: {len(men_rows)+len(wom_rows)}  -> {manifest}")


if __name__ == "__main__":
    main()
