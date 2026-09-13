# eval: the VLM benchmark

Runs a vision-language model on every SportD event, scores its answer against the value model, and produces the paper's tables and figures. See the top-level README for setup, keys, and the value model.

## Run from the hosted release

For a fresh setup, use `run_hf.py` with the Hugging Face download; see the [top-level quick start](../README.md#2-run-the-benchmark-on-a-vlm). Install `pip install -r eval/requirements.txt`; download the release with `--exclude "*.mp4"` (the runner never sends the clip). The runner sends the paper protocol (run-up frames, decision freeze-frame, map, and the `bench.py` map prompt), reads the repo-root `.env`, defaults to the men’s split, and supports `--split women`, `--split all`, and `--dry-run` (no key or API calls). The remaining instructions here describe the advanced raw-media runner, `bench.py`.

## What happens per event

1. **Stimuli.** The run-up clip is HUD-masked and sampled into stills (one every 0.5 s of match time), the decision frame is masked, and the map is re-rendered identity-free (`prep_media.py`, `anonymize_maps.py`).
2. **Prompt.** The model is asked what the player on the ball should do now and must end with `ANSWER: <letter>` or `ANSWER: SHOOT`. `bench.py` carries the decision prompt (`--prompt map`, the default and the prompt every committed run uses; `--prompt table` is a legacy variant with a coordinate roster), the labeled-frame control (`--labeled`, paper Appendix E), and the three deliberation paragraphs (`--risk-bias neutral` / `seek` / `avoid`). `prompt.py` is the separate belief-elicitation prompt used by `run_beliefs.py`. Gemini receives the run-up as native video; every other model receives the sampled frames.
3. **Score.** Every metric uses one rule, the options rule: the optimum is the highest-value option in `options.csv`, the chosen action is worth its own option value, and accuracy, regret, skill, and rank all follow from that (`metrics.py`). The public runner's loader scores identically. Outcome variance and risk percentile come from `risk.py`.

Answers that fail to parse are scored as the worst option so a model cannot improve by refusing hard events; API failures are logged as `errored` and excluded.

## Files

| File | Role |
|---|---|
| `bench.py` | the raw-media runner: media prep, provider clients with key rotation, the decision prompts, parse, score, resume |
| `run_hf.py`, `hf_loader.py`, `test_hf.py` | the public runner over the Hugging Face release, its loader / validator, and their tests |
| `prompt.py` | the belief-elicitation prompt (identity-free) used by `run_beliefs.py` |
| `dataset.py` | locates every runnable event: clip + decision frame + player table + cache |
| `metrics.py` | regret, skill, rank / top-k, paired comparison with the real player |
| `risk.py` | per-action success probability, upside, spread, outcome variance |
| `emit_answer_key.py` | builds `ground_truth.csv` + `options.csv` from `../caches/` |
| `build_women_key.py` | the same for the women's set from `../women_caches/` |
| `run_beliefs.py` | belief elicitation: success probability, value, expected value, each in a fresh context; writes `responses/responses_<model>.json` |
| `prep_media.py`, `anonymize_maps.py`, `remake_player_maps.py` | stimulus preparation |
| `build_hf_release.py` | stages the public Hugging Face release |
| `analysis/` | tables and figures (below) |

## Answer keys

`ground_truth.csv` and `women_ground_truth.csv`, one row per event:

```
uid, game, stratum, stem, minute, event_uuid, astar_type, astar_letter, human_took,
human_letter, V_optimal, V_human, Delta, sd, margin, n_pass_options, actor_x, actor_y,
attack_dir, mirrored
```

`options.csv` and `women_options.csv`, one row per candidate action:

```
uid, game, stratum, action, type, ev, is_a_star
```

Join on `uid`. `regret_tier` is the paper's tier of the real player's choice under the options rule (`low`: the player chose a highest-value option; `medium`: regret at most 0.034; `high`: larger). `stratum` is the construction-time sampling stratum and is not the paper tier. The keys match `answer_key/` in the Hugging Face release, plus the `regret_tier` column.

## Running

Three flags select the condition. `--prompt map` (the default) is the decision prompt behind every committed run; `--prompt table` is a legacy variant with a coordinate roster that no committed run uses. `--risk-bias` picks the deliberation paragraph: `neutral` (the default), `seek` (favour attacking upside), or `avoid` (favour keeping the ball). `--labeled` replaces the anonymised map with the real broadcast frame with every player lettered (Appendix E). Every committed run is reproduced byte-for-byte by the flags its row names:

| committed folder | flags | events |
|---|---|---:|
| `anon_<model>_0.55s` | `--prompt map` (default) | 726 |
| `women_anon_<model>_0.55s` | `SPORTD_BENCH=women`, `--prompt map` | 695 |
| `risk_<model>_0.55s_seek` / `_avoid` | `--risk-bias seek` / `avoid` | 726 |
| `labeled_<model>_0.55s` | `--labeled` | 529 |

```bash
python bench.py --model gpt-5.6-sol --tag anon --limit 5     # smoke test
python bench.py --model gpt-5.6-sol --tag anon               # men, map prompt (default)
python bench.py --model gemini-3.5-flash --tag anon --frames-only   # stills for every model
python bench.py --model gpt-5.6-sol --tag risk --risk-bias seek     # -> risk_..._seek/
python bench.py --model gpt-5.6-sol --tag risk --risk-bias avoid    # -> risk_..._avoid/
python bench.py --model gpt-5.6-sol --tag labeled --labeled         # Appendix E control
SPORTD_BENCH=women python bench.py --model gpt-5.6-sol --tag anon   # women's benchmark

python run_beliefs.py --model gpt-5.6-sol                    # beliefs, men -> responses/
SPORTD_BENCH=women python run_beliefs.py --model gpt-5.6-sol
```

Model ids: native ids (`gpt-5.6-sol`, `claude-opus-4-8`, `gemini-3.5-flash`, `grok-4.5`) go to the vendor SDK; open-weight models use their bare Together id (for example `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP4`); `or/<vendor>/<model>` goes directly to OpenRouter and `openrouter/<vendor>/<model>` through a LiteLLM proxy. The routing table is `bench.py:PROVIDERS`; the key names are in `../.env.example`. Runs are resumable: rerun the same command and only missing events are sent.

Media location: by default `../../annotation_videos/` next to the checkout; override with `SPORTD_MEDIA` (and `SPORTD_WOMEN_MEDIA` / `SPORTD_WOMEN_STIM` for the women's set).

## Results

```
results/<tag>_<model>_<interval>s[_framesonly][_seek|_avoid]/
  events/<uid>.json     answer, score, full prompt, full reply
  results.csv           one scored row per event
  results.jsonl         the full per-event records, one per line
  summary.json          aggregate metrics
```

`results.csv`, `results.jsonl`, and `summary.json` are derived from `events/`; `analysis/recompute_run_summaries.py <folder>` rebuilds them without API calls.

Tags in this repo: `anon` (the default condition, full men's set), `women_anon` (the women's set, including the older-generation models used only in the convergence figure), `risk_*_seek` / `risk_*_avoid` (risk-steering deliberation prompts, men's set), `labeled` (the labeled-frame control, the men's events that have a labeled broadcast frame). The `labeled` condition needs the raw media tree and cannot be rerun from the Hugging Face release.

## Analysis

All scripts in `analysis/` can be run from anywhere; they resolve paths through `analysis/_paths.py` and write figures to `figures/`.

```bash
python analysis/make_paper_figs.py          # headline, risk ladder, rank curve, progression
```

`make_paper_figs.py` runs from the committed `results/` folders alone. The remaining scripts (`recompute_tables.py`, `analyze_beliefs.py`, `women_paper_check.py`, `risk_steer.py`, `steer_fig.py`, `belief_fig_local.py`, ...) also read the per-action master tables (`data/processed/actions*.csv`, committed); the risk and progression figures additionally need the broadcast media tree (`SPORTD_MEDIA`), which is not part of this release.

`analysis.ipynb` is the exploratory notebook behind the analysis scripts.
