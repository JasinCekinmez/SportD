"""Which benchmark the pipeline is building: the men's set (default) or the women's.

Select with the SDB_BENCH env var:

    SDB_BENCH=men    (default)  Euro 2020+2024      -> FIFA World Cup 2022
    SDB_BENCH=women             Women's Euro 22+25  -> FIFA Women's World Cup 2023

Both follow the same shape: train the value stack on the continental tournament,
evaluate on the World Cup, so every scored decision is out of sample. The two
never share a competition id, so there is no leakage in either direction.

Every path is anchored to the repo root, so the pipeline scripts work from any
working directory. Defaults reproduce the men's run exactly: the frozen stimuli/
tree and its manifest must keep verifying, so nothing here may change men's paths
or ids.

Women's World Cup 2019 (comp 72, season 30) is deliberately absent: it carries no
360 freeze-frames in the open-data release, and the whole annotator package is
built from freeze-frames. 2023 is the only women's World Cup that can be used.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BENCH = os.environ.get("SDB_BENCH", "men").strip().lower()

# Where the big regenerable intermediates go. all_events/ is ~3 GB of PNGs that
# cull.py copies from and nothing reads afterwards. Point SDB_WORK_ROOT at scratch
# to keep them off a small home quota; unset, they live in the repo (gitignored).
WORK_ROOT = os.environ.get("SDB_WORK_ROOT", "").strip()


def _repo(rel: str) -> str:
    return str(REPO / rel)


def _work(rel: str) -> str:
    return os.path.join(WORK_ROOT, rel) if WORK_ROOT else _repo(rel)


_CONFIGS = {
    "men": dict(
        train_comp_id=55,
        train_seasons=(43, 282),        # Euro 2020, Euro 2024
        eval_comp_id=43,
        eval_season_id=106,             # FIFA World Cup 2022
        stack_path="stack.pkl",
        caches="caches",
        all_events="all_events",
        culled="culled",
        filtered="annotation",
        annotation="stimuli",           # the tracked men's package
        template="annotation_template.csv",
        logs="logs",
        # The edges every men's game on disk was actually stratified with (the
        # 2026-07-09 freeze). Recomputing quantiles over the current caches would
        # misreport them.
        frozen_terciles=(0.0, 0.03300407568109657),
        exclude_train_games={},
    ),
    "women": dict(
        train_comp_id=53,
        train_seasons=(106, 315),       # Women's Euro 2022, Women's Euro 2025
        eval_comp_id=72,
        eval_season_id=107,             # FIFA Women's World Cup 2023
        stack_path="women_stack.pkl",
        caches="women_caches",
        all_events="women_all_events",
        culled="women_culled",
        filtered="women_annotation",
        annotation="women_stimuli",     # not tracked: the women's maps ship on Hugging Face
        template="women_annotation_template.csv",
        logs="women_logs",
        # Nothing frozen yet: the women's edges come from the cull that built the
        # set, which cull.py records in <culled>/tercile_edges.json. Pin them here
        # once the set is frozen, exactly as the men's are.
        frozen_terciles=None,
        # England vs Sweden, Euro 2022 semi-final. Its three-sixty JSON carries a
        # 16 KiB run of NUL bytes mid-file, so it will not parse. The damage is
        # upstream (StatsBomb's published blob is byte-identical), so re-cloning
        # cannot fix it. Excluded rather than hand-repaired: a patched data file
        # would make the stack unreproducible from a clean open-data clone.
        exclude_train_games={3845506: "corrupt three-sixty JSON (upstream NUL run)"},
    ),
}

if BENCH not in _CONFIGS:
    raise SystemExit(f"SDB_BENCH={BENCH!r} is not one of {sorted(_CONFIGS)}")

_C = _CONFIGS[BENCH]

TRAIN_COMP_ID = _C["train_comp_id"]
TRAIN_SEASONS = _C["train_seasons"]
EVAL_COMP_ID = _C["eval_comp_id"]
EVAL_SEASON_ID = _C["eval_season_id"]

STACK_PATH = _repo(_C["stack_path"])
CACHES = _repo(_C["caches"])
# Regenerable and large -> relocatable via SDB_WORK_ROOT. The caches, the
# annotation package and the template stay in the repo: they are the deliverable.
ALL_EVENTS = _work(_C["all_events"])
CULLED = _work(_C["culled"])
FILTERED = _repo(_C["filtered"])
ANNOTATION = _repo(_C["annotation"])
TEMPLATE = _repo(_C["template"])
LOGS = _repo(_C["logs"])
FROZEN_TERCILES = _C["frozen_terciles"]
EXCLUDE_TRAIN_GAMES = _C["exclude_train_games"]

CACHE_GLOB = os.path.join(CACHES, "*.pkl")
TERCILE_EDGES_PATH = os.path.join(CULLED, "tercile_edges.json")


# FIFA three-letter codes for the folder names driver.py builds. The men's map
# covers WC-2022; the women's covers WWC-2023, whose StatsBomb team names all
# carry a "Women's" suffix ("Spain Women's") -- and one carries "W" instead
# ("Zambia W"). Without an explicit map the name[:3] fallback yields JAP/NET/SPA
# /SWI/UNI and calls China PR "CHI", which conventionally means Chile.
_FIFA_MEN = {
    "Qatar": "QAT", "Ecuador": "ECU", "England": "ENG", "Iran": "IRN",
    "Senegal": "SEN", "Netherlands": "NED", "United States": "USA",
    "Wales": "WAL", "Argentina": "ARG", "Saudi Arabia": "KSA",
    "Denmark": "DEN", "Tunisia": "TUN", "Mexico": "MEX", "Poland": "POL",
    "France": "FRA", "Australia": "AUS", "Morocco": "MAR", "Croatia": "CRO",
    "Germany": "GER", "Japan": "JPN", "Spain": "ESP", "Costa Rica": "CRC",
    "Belgium": "BEL", "Canada": "CAN", "Switzerland": "SUI",
    "Cameroon": "CMR", "Uruguay": "URU", "South Korea": "KOR",
    "Portugal": "POR", "Ghana": "GHA", "Brazil": "BRA", "Serbia": "SRB",
}

_FIFA_WOMEN = {
    "Argentina": "ARG", "Australia": "AUS", "Brazil": "BRA", "Canada": "CAN",
    "China PR": "CHN", "Colombia": "COL", "Costa Rica": "CRC",
    "Denmark": "DEN", "England": "ENG", "France": "FRA", "Germany": "GER",
    "Haiti": "HAI", "Italy": "ITA", "Jamaica": "JAM", "Japan": "JPN",
    "Korea Republic": "KOR", "Morocco": "MAR", "Netherlands": "NED",
    "New Zealand": "NZL", "Nigeria": "NGA", "Norway": "NOR", "Panama": "PAN",
    "Philippines": "PHI", "Portugal": "POR", "Republic of Ireland": "IRL",
    "South Africa": "RSA", "Spain": "ESP", "Sweden": "SWE",
    "Switzerland": "SUI", "United States": "USA", "Vietnam": "VIE",
    "Zambia": "ZAM",
}

FIFA = _FIFA_MEN if BENCH == "men" else _FIFA_WOMEN


def strip_gender_suffix(name: str) -> str:
    """'Spain Women's' -> 'Spain'; 'Zambia W' -> 'Zambia'; men's names unchanged."""
    for suffix in (" Women's", " Women", " W"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def team_code(name: str) -> str:
    """FIFA code for a StatsBomb team name, gender suffix tolerated."""
    base = strip_gender_suffix(name)
    return FIFA.get(base, FIFA.get(name, base[:3].upper()))


def describe() -> str:
    return (f"SDB_BENCH={BENCH}: train comp {TRAIN_COMP_ID} seasons "
            f"{list(TRAIN_SEASONS)} -> eval comp {EVAL_COMP_ID} season "
            f"{EVAL_SEASON_ID} | stack={os.path.relpath(STACK_PATH, REPO)} "
            f"caches={os.path.relpath(CACHES, REPO)} out={os.path.relpath(ANNOTATION, REPO)}")
