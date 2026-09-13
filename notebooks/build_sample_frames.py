"""Render a small REVIEW SAMPLE of per-player position + annotator frames, split
into two divergence clusters so we can eyeball whether the artifacts are right:

  sample_frames/low_divergence/   -- human ≈ optimal  (Δ ≈ 0, "good moves")
  sample_frames/high_divergence/  -- a clearly better option existed (large Δ)

Δ = V_optimal − V_human comes from the Expected-VAEP scorer, already computed for
every attacking decision of the Final and cached in divergence_cache.pkl.

We ALSO require the scene to be *decision-relevant*: the candidate actions must
disagree in value. If every option is worth about the same, the choice is pointless,
so we drop scenes whose option-EV spread (std over all options, = √variance) is below
MIN_EV_STD. Most scenes are flat (median std ≈ 0.007); std ≥ 0.05 keeps the ~40 scenes
where the decision actually matters. This makes even the low-Δ cluster meaningful:
"human picked the best among options that genuinely differ."

We map each surviving decision back to its StatsBomb event and render the truth plot +
annotator binding sheet (frames_export.py), stamping Δ and the option-EV spread onto the
image. This is NOT the full-tournament run -- just N per cluster for review.

Usage:
    python build_sample_frames.py [N_per_cluster] [MIN_EV_STD]   (defaults 6, 0.05)
"""
import os
import sys
import pickle

import numpy as np

import warnings
warnings.filterwarnings("ignore")

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "valuation"))  # value-model code
import pipeline as P
import frames_export as FE

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6
MIN_EV_STD = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05  # option-EV spread floor
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_frames")
MIN_OPTIONS = 4        # require a real choice set so the frame is non-degenerate


def load_final_event_map():
    """SPADL-action index -> StatsBomb event_id, matching build_divergence.py's frame."""
    loader = P.make_loader()
    games = loader.games(P.COMP_ID, P.SEASON_ID)
    grow = {int(r.game_id): r for _, r in games.iterrows()}
    acts, ev = P.load_actions(loader, grow[P.FINAL_ID], with_events=True)
    acts = acts.merge(ev[["event_id", "freeze_frame_360"]],
                      left_on="original_event_id", right_on="event_id", how="left")
    # cache stores idx = row position in this merged frame
    return {i: acts.iloc[i]["original_event_id"] for i in range(len(acts))}


def pick(pool, want_high, n):
    """N decisions from the top (high Δ) or bottom (low Δ) of a pre-filtered pool."""
    pool = sorted(pool, key=lambda r: r["delta"], reverse=want_high)
    # de-dup by (minute, second, player) so we don't render the same instant twice
    seen, out = set(), []
    for r in pool:
        key = (r["minute"], r["second"], r["player"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) >= n:
            break
    return out


def _n_opts(r):
    return sum(1 for o in r["res"]["options"] if o["type"] == "pass")


def _ev_std(r):
    """Spread (std = √variance) of EV across ALL candidate actions (passes + shot)."""
    return float(np.std([o["ev"] for o in r["res"]["options"]]))


def render_cluster(recs, cluster, evmap):
    out_dir = os.path.join(OUT, cluster)
    os.makedirs(out_dir, exist_ok=True)
    for rank, r in enumerate(recs, 1):
        eid = evmap.get(r["idx"])
        if eid is None:
            print(f"  [skip] idx {r['idx']} has no event mapping")
            continue
        try:
            d = FE.decision_view(P.FINAL_ID, eid)
        except Exception as e:
            print(f"  [skip] {eid[:8]}: {e}")
            continue
        roster = FE.load_roster(P.FINAL_ID)
        std = _ev_std(r)
        note = (f"Δ={r['delta']:.3f}  |  option-EV spread(std)={std:.3f}  |  "
                f"V_human={r['v_hum']:.3f}  V_optimal={r['v_opt']:.3f}\n"
                f"human: {r['took']}   →  a*: {r['optimal']}")
        stem = f"{rank:02d}_d{r['delta']:.3f}_s{std:.3f}_{r['minute']:03d}m{r['second']:02d}_{r['player'].replace(' ','')}"
        FE.render_truth(d, roster, os.path.join(out_dir, stem + "_truth.png"), note=note)
        FE.render_annotator(d, roster, os.path.join(out_dir, stem + "_annotator.png"), note=note)
        rec = FE.annotation_record(P.FINAL_ID, eid, d, roster,
                                   engine={"v_optimal": r["v_opt"], "v_human": r["v_hum"],
                                           "delta": r["delta"]})
        rec["engine"]["ev_std"] = std
        rec["human_took"] = r["took"]
        rec["engine_optimal"] = r["optimal"]
        with open(os.path.join(out_dir, stem + ".json"), "w") as f:
            import json
            json.dump(rec, f, indent=2)
        print(f"  {cluster:16s} #{rank}  Δ={r['delta']:.3f}  std={std:.3f}  "
              f"{r['player']} {r['minute']}:{r['second']:02d}")


if __name__ == "__main__":
    recs = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                          "divergence_cache.pkl"), "rb"))
    print(f"loaded {len(recs)} scored decisions; mapping idx -> event_id ...", flush=True)
    evmap = load_final_event_map()
    # keep only decision-relevant scenes: a real choice set AND options that disagree
    pool = [r for r in recs if _n_opts(r) >= MIN_OPTIONS and _ev_std(r) >= MIN_EV_STD]
    print(f"{len(pool)} of {len(recs)} scenes pass the variance filter "
          f"(option-EV std ≥ {MIN_EV_STD}, ≥ {MIN_OPTIONS} options)", flush=True)
    low = pick(pool, want_high=False, n=N)
    high = pick(pool, want_high=True, n=N)
    print(f"selected {len(low)} low-Δ and {len(high)} high-Δ decisions; rendering ...", flush=True)
    render_cluster(low, "low_divergence", evmap)
    render_cluster(high, "high_divergence", evmap)
    print(f"\ndone -> {OUT}")
