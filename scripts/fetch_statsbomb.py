#!/usr/bin/env python3
"""Fetch just the StatsBomb open-data seasons a benchmark needs, file by file.

A full clone of github.com/statsbomb/open-data is many GB and the pack stream is
often cut off mid-transfer. The pipeline needs only a few seasons, so this
downloads exactly those, one small HTTPS GET per file, into the standard layout
that `valuation/pipeline.py` reads (STATSBOMB_DATA, default <repo>/open-data/data).

    python scripts/fetch_statsbomb.py --bench men      # Euro 2020, Euro 2024, World Cup 2022
    python scripts/fetch_statsbomb.py --bench women    # Women's Euro 2022 + 2025, Women's World Cup 2023
    python scripts/fetch_statsbomb.py --competition 43 --season 106 [--limit 10]
    python scripts/fetch_statsbomb.py --all-360        # every season that ships 360 frames

Re-runnable: files already present and non-empty are skipped.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("STATSBOMB_DATA", os.path.join(REPO, "open-data", "data"))

# (competition_id, season_id) per bench: the two training tournaments, then the World Cup.
BENCH_SEASONS = {
    "men": [(55, 43), (55, 282), (43, 106)],
    "women": [(53, 106), (53, 315), (72, 107)],
}


def _get(url: str, retries: int = 5) -> bytes:
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed after {retries} tries: {url} ({last})")


def _fetch_to(rel: str, skip_existing: bool = True) -> bool:
    """Download data/<rel> -> ROOT/<rel>. Returns True if a download happened."""
    dest = os.path.join(ROOT, rel)
    if skip_existing and os.path.exists(dest) and os.path.getsize(dest) > 0:
        return False
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    data = _get(f"{RAW}/{rel}")
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dest)
    return True


def fetch_competitions() -> list[dict]:
    _fetch_to("competitions.json", skip_existing=False)
    with open(os.path.join(ROOT, "competitions.json")) as f:
        return json.load(f)


def fetch_season(competition_id: int, season_id: int, limit: int | None = None) -> int:
    rel_matches = f"matches/{competition_id}/{season_id}.json"
    _fetch_to(rel_matches, skip_existing=False)
    with open(os.path.join(ROOT, rel_matches)) as f:
        match_list = json.load(f)
    have_360 = sum(1 for m in match_list if m.get("match_status_360") == "available")
    print(f"  season {competition_id}/{season_id}: {len(match_list)} matches "
          f"({have_360} with 360)", flush=True)

    mids = [m["match_id"] for m in match_list][: limit or None]
    got = 0
    for n, mid in enumerate(mids, 1):
        for kind in ("events", "lineups", "three-sixty"):
            try:
                got += _fetch_to(f"{kind}/{mid}.json")
            except RuntimeError as e:
                if kind != "three-sixty":         # 360 may legitimately not exist
                    print(f"    WARN {kind}/{mid}: {e}", flush=True)
        if n % 10 == 0 or n == len(mids):
            print(f"    {n}/{len(mids)} matches done ({got} files fetched)", flush=True)
    return len(mids)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bench", choices=sorted(BENCH_SEASONS),
                    help="fetch every season the men's or women's benchmark needs")
    ap.add_argument("--competition", type=int)
    ap.add_argument("--season", type=int)
    ap.add_argument("--all-360", action="store_true", help="fetch every season with 360 data")
    ap.add_argument("--limit", type=int, default=None, help="cap matches per season (smoke test)")
    args = ap.parse_args()

    comps = fetch_competitions()
    print(f"competitions.json: {len(comps)} season rows -> {ROOT}")
    if args.bench:
        targets = BENCH_SEASONS[args.bench]
    elif args.all_360:
        targets = [(c["competition_id"], c["season_id"]) for c in comps
                   if c.get("match_available_360")]
        print(f"fetching {len(targets)} seasons with 360 data")
    elif args.competition is not None and args.season is not None:
        targets = [(args.competition, args.season)]
    else:
        ap.error("provide --bench, or --competition and --season, or --all-360")

    total = 0
    for cid, sid in targets:
        total += fetch_season(cid, sid, limit=args.limit)
    print(f"\nDone. {total} matches across {len(targets)} season(s) -> {ROOT}")
    print("export STATSBOMB_DATA=" + ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
