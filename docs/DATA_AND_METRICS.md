# Data & Metrics reference

> Reference notes for the value stack. The demo numbers below (15 knockout matches, the
> 2022 final held out) describe `notebooks/World_Cup_Final_VAEP.ipynb`; the benchmark itself
> uses the Euro-trained stack from `valuation/train_stack.py`.

A standing reference so we don't re-derive this each session: **where the World-Cup
data lives, how it's organized, and how every metric in this repo is tabulated and
used.** Pair it with the code map in the top-level `README.md`.

---

## 1 · Where the data is

The value stack reads the **StatsBomb open data** clone (events, lineups, 360 freeze-frames).
It is fetched separately and never committed. Point the code at its `data/` folder:

```bash
git clone --depth 1 https://github.com/statsbomb/open-data.git
export STATSBOMB_DATA=/path/to/open-data/data
```

`valuation/pipeline.py:DATA_ROOT` reads that variable (falling back to `./open-data/data`
at the repo root). Use the Python 3.10 environment from `requirements.txt`.

---

## 2 · How the data is organized


### Key record formats

**Event** (`events/<mid>.json`, list):
```jsonc
{ "id": "<uuid>",              // event_uuid — joins to 360 and to SPADL original_event_id
  "type": {"name": "Pass"},    // Pass | Shot | Carry | Ball Receipt* | Pressure | ...
  "period": 2, "minute": 96, "second": 37,
  "player": {"name": "..."}, "team": {"name": "Argentina"},
  "location": [x, y],          // StatsBomb pitch: 120 x 80, y runs top->bottom
  "extra": {"pass": {"recipient": {"name": "..."}}, "shot": {...}, ...} }
```

**360 frame** (`three-sixty/<mid>.json`, list; join on `event_uuid`):
```jsonc
{ "event_uuid": "<uuid>",
  "visible_area": [x1,y1, x2,y2, ...],      // camera polygon (flat ring), 120x80
  "freeze_frame": [
     {"location": [x,y], "teammate": true, "actor": true,  "keeper": false},
     {"location": [x,y], "teammate": false, "actor": false, "keeper": true }, ... ] }
```
360 frames are **anonymous**: each dot is a location + `teammate` flag (relative to
the actor) + `actor`/`keeper` flags — **no player identities**. Only the on-ball
player is named (via the event); the frame marks them `actor: true`. This is the whole
reason the annotator tooling exists (bind anonymous dots → jersey #s from broadcast).

**Lineup** (`lineups/<mid>.json`, 2 teams):
```jsonc
{ "team_name": "Argentina", "team_id": 779,
  "lineup": [ {"player_id":.., "player_name":"..", "player_nickname":"..",
               "jersey_number": 10,
               "positions": [ {"position":"Right Wing", "from":"00:00", "to":"115:32",
                               "from_period":1, "to_period":4,
                               "start_reason":"Starting XI", "end_reason":".."} ]} ] }
```
`positions` gives jersey→role and on/off timing. We classify each player **starter**
(has a `Starting XI` position) / **sub** (came on) / **unused** (no positions). Precise
on-pitch-at-second timing is avoided — the StatsBomb period clocks here are quirky.

### Coordinate systems (important)

| Frame | Pitch | y direction | Used by |
|---|---|---|---|
| **StatsBomb** | 120 × 80 | top→bottom | raw events, 360 frames, `annotation.py`, `frames_export.py` |
| **SPADL** | 105 × 68 | bottom→top | `socceraction` actions, VAEP, the value stack |

`socceraction`'s `convert_to_actions` rescales x and **flips y**. So freeze-frame
coords must be flipped the same way to line up (`pipeline.sb_to_spadl_xy`). SPADL is
**not** direction-normalized, so a per-row `goal_x` (0 or 105 = the goal that team
attacks) is inferred from shot locations (`models.attacking_goal_x`) for any
"toward-goal" feature.

**SPADL action row** (the atomic unit; one on-ball event) — cols in `pipeline.SPADL_COLS`:
`game_id, original_event_id, period_id, time_seconds, team_id, player_id,
start_x, start_y, end_x, end_y, type_id/name, result_id/name, bodypart_id/name,
action_id`. Loaded via `pipeline.load_actions`; freeze frames + `goal_x` are merged on
`original_event_id` in the `load_full` helpers of `notebooks/build_all.py` / `notebooks/build_divergence.py`.

---

## 3 · How the metrics are tabulated

The "value stack". Everything lives in
one currency so the pieces compose additively.

### VAEP — the value currency  (`pipeline.py`)
`socceraction`'s VAEP. For any game state,
```
V(state) = P_score − P_concede
```
= P(the acting team scores in the next few actions) − P(they concede). An action's VAEP
value is the change in `V` it produces. Trained (`fit_vaep`, seed 42, XGBoost, depth 3,
100 trees) on the 15 knockout matches over the feature set in `pipeline._XFNS`
(action-type/bodypart/result one-hots, goalscore, start/end location & polar, movement,
space_delta, time_delta, `nb_prev_actions=3` of context). The Final is rated
out-of-sample.

### xG — the shot term  (`models.py`)
Small gradient-boosted `P(goal | shot)` from shot geometry: `dist_to_goal`,
`shot_angle` (visible goal mouth, 7.32 m), `is_header`, `x_to_goal`, `y_off_center`
(`XG_FEATURES`). Trained on knockout shots. **Final AUC ≈ 0.94.**

### Pass-success — the un-xPass surrogate  (`models.py`)
Small GBT `P_success(i)` from 360 lane geometry: `length`, `progression`,
`end_dist_goal`, `start_dist_goal`, `opp_in_lane` (defenders within 3 m of the passing
lane, between passer and target), `opp_near_dest`, nearest-opp distances,
`n_def_goalside_dest` (`PASS_FEATURES`). Trained on knockout passes with a 360 frame.
**Final AUC ≈ 0.82.**

### Expected-VAEP — valuing options not taken  (`counterfactual.py`)
At a decision (pass/shot), enumerate candidate receivers from the 360 frame, **synthesize**
the SPADL action each option would produce, score the resulting state with VAEP's raw
`P_score`/`P_concede`, and combine:

```
EV(pass→i) = P_succ(i)·V(state | i receives) + (1 − P_succ(i))·V(state | intercept)
EV(shoot)  = xG·V(goal=1.0)               + (1 − xG)·V(reset)
a*         = argmax over { EV(pass→i) ∀i , EV(shoot) , the human's actual action }
Δ          = V_optimal − V_human            (≥ 0 by construction)
```

Key trick: the state where a *non-taken* pass lands never happened, so
it's synthesized — a SPADL pass to receiver *i*'s **real freeze-frame location**, with the
**real preceding actions** as context, truncated to `[0..k]` (features look backward). The
**turnover branch is synthesized as a *failed* action by the acting team**, so VAEP returns
a naturally negative value — sign discipline with no manual flipping. When the human's
action is the argmax, **Δ = 0** (a genuine "human was optimal" control).

`Δ` is the headline selection signal: **low Δ = good move (human ≈ optimal); high Δ =
value left on the table.**

### Where results are cached
- `notebooks/build_all.py` → `artifacts.pkl` (trained models + rated Final + eval; **not
  committed**; regenerate it with the script).
- `notebooks/build_divergence.py` → `notebooks/divergence_cache.pkl` — **342 scored attacking decisions of
  the Final**, ranked by Δ. Record: `idx` (SPADL row index into the Final's merged
  actions), `minute/second/player/team`, `took` (human action), `optimal` (a*
  description), `v_hum/v_opt/delta`, and full `res` (all option EVs, `a_star`, `human`,
  parsed freeze frame). Δ distribution: min 0.000 · median 0.019 · max 0.362; **49 with
  Δ>0.05, 26 with Δ>0.10**. The single biggest is Messi's 96:37 shot (Δ=0.362) with an
  open forward pass worth ~0.40 available.

---

## 4 · Frame / annotation tooling

Turns a decision into an annotator-ready pair of images + a record.

| File | Role |
|---|---|
| `annotation.py` | single-decision binding map + record (raw 120×80); `decision_view`, `load_raw`, `annotator_map` |
| `frames_export.py` | batch renderer — per decision: **truth** plot + **annotator** sheet + JSON, with a pre-filled roster panel; resumable; `export_match` |
| `build_sample_frames.py` | selects **low-Δ and high-Δ clusters** from `divergence_cache.pkl` and renders a small review sample into `sample_frames/` |

**Two artifacts per decision:**
- `truth/…png` — every player's position; only the on-ball player named (gold ★);
  teammate dots lettered A/B/C…; opponents = navy X; 360 visible area shaded; roster panel.
- `annotator/…png` + `.json` — same map framed as a task: each lettered dot has blanks
  `# ___  name ______`; the JSON `identities` map is the machine-readable version. Both
  carry both squads' **roster** (jersey→name, starter `·`/sub `+`/unused `·`) so the
  human picks from a known list. `annotation_record(..., engine=)` can attach
  `v_optimal/v_human/delta`.

**Run the review sample** (writes `sample_frames/{low_divergence,high_divergence}/`,
N per cluster):
```bash
python notebooks/build_sample_frames.py 6
```

**Full match / tournament run** (heavy — 58,839 decisions across the WC; write to
scratch, not the repo). `frames_export.export_match(match_id, out_root)` is resumable
(skips decisions already rendered); loop it over the match ids from
`matches/43/106.json`. Budget ~0.3–0.6 s/frame → prefer a background job or a Slurm array
(one match id per task).
