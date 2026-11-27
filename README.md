# SportD: How do VLMs physically strategize?

**PhysUnderstand @ NeurIPS 2026 Oral**

<a href="https://neurips.cc/"><img src="assets/badges/neurips.png" alt="PhysUnderstand @ NeurIPS 2026 Oral" height="28"></a>
[![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2607.14616)
<a href="https://huggingface.co/datasets/addisonwu05/sportsd"><img src="assets/badges/dataset.png" alt="Dataset" height="28"></a>
<a href="requirements.txt"><img src="assets/badges/python.png" alt="Python 3.10" height="28"></a>

[Jasin Cekinmez](https://jasincekinmez.github.io/)\*, [Addison J. Wu](https://addisonwu05.github.io/)\*, [Haotian Xia](https://haotianxia.github.io), Kyumin Andrew Shim, Anay Putty, Jinglin Xiao, Zhuohan Liu, Leo Liu, [Weining Shen](https://faculty.sites.uci.edu/weinings/)

\* Equal contribution.

<img src="assets/logos/princeton.png" alt="Princeton University" height="44">&nbsp;&nbsp;
<img src="assets/logos/rice.png" alt="Rice University" height="44">&nbsp;&nbsp;
<img src="assets/logos/uci.png" alt="UC Irvine" height="44">&nbsp;&nbsp;
<img src="assets/logos/nyu.png" alt="New York University" height="44">&nbsp;&nbsp;
<img src="assets/logos/ucsb.png" alt="UC Santa Barbara" height="44">

![The SportD task: run-up frames, a top-down map, and one decision](assets/figure1.png)

*From the run-up clip, the decision frame, and a top-down map, a VLM chooses one action: a pass to a lettered teammate, or a shot. Every candidate action carries a value from a possession-value model, so every answer is scored, not just the right one.*

**SportD** asks whether vision-language models can **act** well inside a scene, not just describe it. Soccer gives us real, high-stakes decisions with quantifiable consequences: **1,421 on-ball moments** from the 2022 men's and 2023 women's World Cups, each valued with a VAEP possession-value model. Across five frontier VLMs we find that models pick the optimal action only about 27% of the time, less often than the professionals who were on the pitch, and that their errors have a consistent shape: they play safe.

---

## Findings (from the paper)

- **VLMs decide worse than professional players.** On average, VLMs find the optimal action on 27% of decisions against 35% for the real player, and the gap holds at every rank threshold and, more sharply, in skill.
- **VLMs are risk-averse.** Models choose lower-variance actions and pass far less progressively than either the optimal action or the real player. Risk tolerance has *converged* across model generations rather than diversified.
- **They estimate likelihood well but value poorly.** Frontier models place the highest-success-probability action in their top third on 72 to 85% of events, but the most valuable action only 50 to 58% of the time.
- **They conflate the two.** Every VLM assigns higher value to actions that are more likely to succeed (ρ = +0.30 to +0.52), while the value model shows no such relationship (ρ = −0.08).
- **Risk-taking can be steered.** Prompting for ambitious play raises every closed model's skill and lifts GPT 5.6 Sol to the players' level; prompting for safety lowers it.

## The task

Each event freezes one on-ball moment. The model sees three things and answers once:

| Input | What it is |
|---|---|
| **Run-up** | still frames from the ~5 seconds before the decision, one every 0.5 s |
| **Decision frame** | the broadcast frame at the instant the ball is played (scoreboard masked) |
| **Player map** | a top-down view of that instant: lettered circles for every visible player, a gold star on the ball, an arrow for the attacking direction |

The action set is every visible teammate plus the shot:

```
A_d = { SHOOT } ∪ { pass to teammate t : t ∈ T_d }        (median event: ~6 options)
```

The model reasons freely, then ends with `ANSWER: <letter>` or `ANSWER: SHOOT`. Prompts are identity-free: no player names, team names, or match minute. Full prompt text is in the paper appendix and in [`eval/bench.py`](eval/bench.py).

## How actions are valued

Every candidate action gets an **expected value** from a VAEP possession-value stack (Decroos et al., 2019). VAEP scores a game state as `V = P_score − P_concede` over the next ten actions; an action's value is the change in `V` it causes. The men's stack is trained on Euro 2020 and Euro 2024, the women's on Euro 2022 and Euro 2025, so every World Cup number is out of sample.

```
V(a)     = p_a · v_a⁺ + (1 − p_a) · v_a⁻              expected value of action a
             pass: p_a = completion probability, v± = value of keeping / losing possession there
             shot: p_a = expected-goal probability, v⁺ = 1

Regret   = V* − V(chosen)                             value lost vs. the best available action
Skill    = (V(chosen) − V̄) / (V* − V̄)               1 = optimal, 0 = a random pick, < 0 = worse
Risk(a)  = p_a (1 − p_a) (v_a⁺ − v_a⁻)²               outcome variance of action a
```

Events are grouped into three tiers by the **real player's** regret, so results can be read as a function of how hard the decision was for a professional (Table 3): `low` = the player chose a highest-EV option (regret 0); `medium` = regret at most 0.034; `high` = larger regret. Regret is `max option EV − EV(player's choice)` over the released options table. Pooled over the 1,421 events this gives **low 499 / medium 482 / high 440**. The keys carry the tier as `regret_tier`; `stratum` (`low_vaep`/`medium_vaep`/`high_vaep`) is the sampling stratum used when the events were selected. The scorer is [`valuation/counterfactual.py`](valuation/counterfactual.py); the metrics are [`eval/metrics.py`](eval/metrics.py) and [`eval/risk.py`](eval/risk.py).

**Scoring note.** Accuracy, skill, regret, and rank/top-*X*% are all scored by the options rule: the optimum is the highest-EV option in the released options table (ties count) and the chosen value is that option's EV. This is exactly what `eval/run_hf.py`, `eval/hf_loader.py`, and `eval/metrics.py` implement and what the paper reports. The risk-percentile metric is separate --- it is outcome variance, not value, so it does not depend on which action is the optimum.

## Results

The full results (all 1,421 decisions, five VLMs, per-tournament and per-tier breakdowns, belief elicitation, risk steering) are in the [paper](https://arxiv.org/abs/2607.14616). The model runs committed in this repo under `eval/results/` are:

The **five headline models** in Tables 1 (pooled, n=1421) and 2 (per-tournament) are committed for both tournaments, under these slugs:

| paper name | slug |
|---|---|
| GPT 5.6 Sol | `gpt-5.6-sol` |
| Gemini 3.5 Flash | `gemini-3.5-flash` |
| Claude Opus 4.8 | `claude-opus-4-8` |
| Qwen3-VL-8B | `qwen3-vl-8b` |
| Llama-4-Maverick | `openrouter_meta-llama_llama-4-maverick` |

| folder | condition | events |
|---|---|---:|
| `anon_<model>_0.55s` | **map prompt** (`--prompt map`), men's set. The men's columns of Tables 1 & 2. The whole benchmark (men and women) is on the map prompt; the coordinate-table prompt (`--prompt table`) is the original men's variant, kept as an option but no longer used by any committed run. | 726 |
| `women_anon_<model>_0.55s` | **map prompt** (`--prompt map`, no coordinate table; teammate letters inline), women's set. The women's columns of Tables 1 & 2. | 695 |
| `risk_<model>_0.55s_{seek,avoid}` | map prompt + risk-steering deliberation (`--prompt map --risk-bias seek` / `avoid`), men's set. The risk-steering result. | 726 |

The men's `anon_*` and women's `women_anon_*` folders together reproduce Tables 1 and 2 exactly (accuracy and skill; the risk-percentile column additionally needs the broadcast media tree, `SPORTD_MEDIA`). Older-generation models (`gpt-4o`, `gemini-2.5-flash`, `claude-haiku-4-5`) are committed for both tournaments and are used only in the cross-generation convergence figure; `gemini-3.1-pro-preview` is women's-only.

The men's set is **726 events across 39 games**.

The `--prompt` (template) and `--risk-bias` (deliberation paragraph) flags are independent; each committed run above is reproduced byte-for-byte by the flag pair its row names. `eval/analysis/recompute_run_summaries.py` rebuilds a folder's `results.csv` / `results.jsonl` / `summary.json` from its per-event JSONs without API calls.

Each folder holds one JSON per event (full prompt and reply), `results.csv`, and `summary.json`. `eval/analysis/make_paper_figs.py` regenerates the headline and rank-curve figures from these folders alone; the risk and progression figures also need the broadcast media tree (`SPORTD_MEDIA`) and are skipped without it.

---

## Repository layout

```
valuation/        the value model and benchmark construction (men's by default; SDB_BENCH=women for the women's)
  bench_config.py   which benchmark the pipeline builds: competitions, stack, caches, output paths
  pipeline.py       StatsBomb loading, SPADL conversion, VAEP training helpers
  models.py         xG model, pass-completion model, 360 freeze-frame geometry, turnover values
  counterfactual.py Expected-VAEP scorer: values every candidate action, finds a*, computes regret
  train_stack.py    trains the VAEP / xG / pass / turnover stack once  -> stack.pkl (hash-stamped)
  driver.py         scores every decision in all 64 World Cup games -> caches/<id>.pkl (resumable, stack-aware)
  cull.py           stratifies scored decisions by regret tier and variance
  render_maps.py    renders the action map and the lettered player map for each decision
  verify.py         verification battery (orientation, symmetry, xG / pass calibration, ...)
  test_*.py         unit tests
eval/             the VLM benchmark
  bench.py          runs a model on every event (frames + decision frame + map -> ANSWER)
  run_beliefs.py    elicits per-action success probability / value / expected value
  prompt.py         the belief-elicitation prompt (run_beliefs.py); the decision prompts live in bench.py
  metrics.py        regret, skill, rank metrics       risk.py   outcome variance, risk percentile
  emit_answer_key.py, build_women_key.py               ground_truth.csv + options.csv from the caches
  ground_truth.csv, options.csv, women_*.csv           the answer keys
  results/          the committed model runs (one folder per model x condition, one JSON per event)
  responses/        belief-elicitation outputs (responses_<model>.json)
  analysis/         tables and paper figures (recompute_tables.py, make_paper_figs.py, ...)
notebooks/        World_Cup_Final_VAEP.ipynb: the value stack walked through on the 2022 final
caches/           scored decisions for the 2022 men's World Cup (64 games, one pickle per game)
women_caches/     scored decisions for the 2023 women's World Cup
stimuli/          lettered maps + per-decision player tables for the men's events
                  (the women's maps ship with the Hugging Face release)
stack.pkl         the trained men's value stack (Euro 2020 + 2024)
women_stack.pkl   the trained women's value stack (Women's Euro 2022 + 2025)
eval/xt_grid.npy  fitted expected-threat grid on the men's training tournaments (external robustness check)
scripts/          build_bench.sh (the rebuild, either bench), build_bench.slurm, fetch_statsbomb.py
docs/             data & metrics reference, annotator instructions
```

## Setup

Python 3.10. The value stack needs `socceraction`, `xgboost` (with `libomp` on macOS), `mplsoccer`; the eval needs the provider SDKs.

```bash
git clone https://github.com/JasinCekinmez/SportD.git && cd SportD
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r eval/requirements.txt                    # eval only
```

API keys live in `.env` at the repo root (gitignored). Each provider reads every key matching its prefix and rotates across them, so add capacity by adding suffixed keys:

```
GEMINI_API_KEY=...      GEMINI_API_KEY_2=...
OPENAI_API_KEY=...
ANTHROPIC_API_KEY=...
TOGETHER_API_KEY=...                       # open-weight models (Qwen, Llama)
```

The value stack reads the [StatsBomb open data](https://github.com/statsbomb/open-data). Clone it once and point `STATSBOMB_DATA` at its `data/` folder:

```bash
git clone --depth 1 https://github.com/statsbomb/open-data.git
export STATSBOMB_DATA=/path/to/open-data/data
```

Or fetch only the seasons a benchmark needs, file by file, into the default location (`open-data/data`, gitignored):

```bash
python scripts/fetch_statsbomb.py --bench men       # Euro 2020, Euro 2024, World Cup 2022
python scripts/fetch_statsbomb.py --bench women     # Women's Euro 2022 + 2025, Women's World Cup 2023
```

## Quick start

### 1. Score any model from the released dataset

The [Hugging Face release](https://huggingface.co/datasets/addisonwu05/sportsd) ships the stimuli, the answer keys, and every model's belief probes. You only need `options.csv` to score a new set of answers:

```python
import pandas as pd

opt = pd.read_csv("answer_key/men_options.csv")
ev = {u: dict(zip(g.action, g.ev)) for u, g in opt.groupby("uid")}   # uid -> {action: EV}

def score(uid, answer):
    e = ev[uid]; v_opt = max(e.values()); v_chance = sum(e.values()) / len(e)
    return dict(regret=v_opt - e[answer],
                skill=(e[answer] - v_chance) / (v_opt - v_chance),
                correct=e[answer] == v_opt)
```

`ground_truth.csv` carries the real player's choice, the optimal action, and the regret tier for each event, keyed by the same `uid`.

### 2. Run the benchmark on a VLM

The self-contained way runs straight from the Hugging Face release on any machine, with any OpenAI-compatible model and only an API key — no Google-Drive media, no local pipeline:

```bash
pip install -r eval/requirements.txt
hf download addisonwu05/sportsd --repo-type dataset --local-dir ./sportsd \
    --revision c16a7d8c0e8d30ccc71bdc85669aefea5274f3e4 --exclude "*.mp4"    # ~1.7 GB; the clips (4.2 GB) are not needed to run

# validate the download (fails loudly on any shortfall from the 1,421 events)
SPORTD_HF=./sportsd python eval/hf_loader.py

# check the selected split without an API key or paid calls
python eval/run_hf.py --hf ./sportsd --model gpt-4o --limit 5 --dry-run

# run + score (OpenAI); keys may also be placed in the repo-root .env
OPENAI_API_KEY=sk-... python eval/run_hf.py --hf ./sportsd --model gpt-4o --limit 20
OPENAI_API_KEY=sk-... python eval/run_hf.py --hf ./sportsd --model gpt-4o            # all men's events
SPORTD_HF=./sportsd     python eval/run_hf.py --model gpt-4o --split women            # the women's benchmark

# or any OpenAI-compatible endpoint (OpenRouter, vLLM, ...)
OPENROUTER_API_KEY=sk-or-... python eval/run_hf.py --hf ./sportsd \
    --model qwen/qwen3-vl-8b-instruct \
    --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY
```

`run_hf.py` sends the model exactly what the paper's protocol sends: the run-up frames, the HUD-masked decision freeze-frame, the anonymised action map, and the byte-identical map prompt from `bench.py` (never the clip, which is why the download can skip it). It parses the `ANSWER:` line and scores every answer against the released key (resumable; results in `hf_results/<model>/<split>_<config-hash>/`). Underneath, `hf_loader.load_hf_events("./sportsd")` returns the fixed 1,421-event list with every stimulus resolved and its answer key attached.

> **Comparability.** `run_hf.py` reproduces the committed runs' inputs and prompt text (`eval/test_hf.py` checks the prompt byte-for-byte against the committed GPT run), so its numbers are comparable to Table 1. The one difference is transport: it sends still frames to every model over an OpenAI-compatible endpoint, whereas the committed Gemini runs sent the clip as native video through Google's SDK. Sampling noise between two runs of the same model is larger than that gap.

The default split is `men`; use `--split women` or `--split all` explicitly. Strict validation checks unique event coverage, manifest frame counts, nonempty media, and decodable images before requests. Scores follow the [hosted options-only definition](https://huggingface.co/datasets/addisonwu05/sportsd#scoring-a-new-model): the maximum option EV defines the optimum, including ties. Unparseable or illegal answers count as the worst option; API failures are reported separately and retried on rerun. A run with API failures exits nonzero, and an all-error summary uses `null` metrics.

Rerunning resumes completed responses only when endpoint, prompt/code configuration, dataset answer keys, and image contents match. Changing the split or configuration creates a separate results directory. Legacy `hf_results/<model>/events/` caches are not reused by this version. `summary.json` reports the events selected by the current invocation (including any `--limit`).

<details>
<summary><b>Advanced:</b> reproduce the exact paper run from the raw broadcast tree</summary>

`eval/bench.py` reproduces the paper prompts verbatim (the default `map` prompt is what every committed run uses; the legacy `table` prompt carries a per-decision coordinate table --- see the prompt flags below) from the *un-prepped* broadcast tree — not the HF release. It expects the media laid out as `annotation_videos/<GAME>/<tier>/[clip|image]/<stem>.{mp4,png}` (point `SPORTD_MEDIA` at it), with the clean maps under `stimuli/` and the caches under `caches/`. Results are resumable and land in `eval/results/<tag>_<model>_<interval>s/`.

```bash
cd eval
python bench.py --model gpt-5.6-sol --tag anon --limit 5      # smoke test
python bench.py --model gpt-5.6-sol --tag anon                # men, map prompt (default)
python bench.py --model gemini-3.5-flash --tag anon --frames-only   # stills for every model
SPORTD_BENCH=women python bench.py --model gpt-5.6-sol --tag anon --prompt map   # women's benchmark
```

**Prompt template and risk steering (two independent flags).** `--prompt` selects the template
and `--risk-bias` selects one deliberation paragraph; the committed runs are reproduced
byte-for-byte by the pair each used:

```bash
# men main runs (anon_): map prompt + neutral paragraph  [default]
python bench.py --model gpt-5.6-sol --tag anon --risk-bias neutral
# women runs: same map prompt + neutral paragraph
SPORTD_BENCH=women python bench.py --model gpt-5.6-sol --tag anon
# risk-steering arms (risk_*_seek / risk_*_avoid): map prompt + seek/avoid paragraph
python bench.py --model gpt-5.6-sol --tag risk --risk-bias seek     # -> risk_..._seek/
python bench.py --model gpt-5.6-sol --tag risk --risk-bias avoid    # -> risk_..._avoid/
```

`--risk-bias seek`/`avoid` swaps only the single deliberation sentence (toward attacking upside,
or possession retention); the prompt template is `map` for every committed run (the `table`
variant is legacy). **Video input:** Gemini receives the run-up as native video; every other
model receives it as sampled still frames (`--frames-only` forces frames for all, for a
like-for-like comparison). The labeled-frame control (Appendix E) is `--labeled`.

**Model routing / gateways.** The `--model` id picks the provider (`bench.py:PROVIDERS`). Native ids
(`gpt-*`, `claude-*`, `gemini-*`, `grok-*`) go straight to the vendor SDK. Open-weight models on Together
are named by their bare Together id, which starts with the vendor org (`meta-llama/`, `Qwen/`, `mistralai/`,
`deepseek-ai/`, `moonshotai/`, `google/`), for example `meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP4`
(key `TOGETHER_API_KEY`). Two OpenAI-compatible gateways take a routing prefix instead:
`or/<vendor>/<model>` goes directly to OpenRouter (key `OPENROUTER_API_KEY`; the `or/` is stripped before
the request), and `openrouter/<vendor>/<model>` goes through a LiteLLM proxy (key `LITELLM_API_KEY`; the
proxy URL is set in `bench.py`). The committed Llama risk arm was run as
`openrouter/meta-llama/llama-4-maverick` through that proxy; without access to it, use
`or/meta-llama/llama-4-maverick`, which reaches the same model on OpenRouter directly. See `.env.example`
for every key name.
</details>

Belief elicitation asks three separate questions per event, each in a fresh context:

```bash
python run_beliefs.py --model gpt-5.6-sol                 # -> responses/responses_gpt-5.6-sol.json
SPORTD_BENCH=women python run_beliefs.py --model gpt-5.6-sol
```

Figures and analysis:

```bash
python analysis/make_paper_figs.py        # headline, risk, rank-curve, progression figures
python analysis/recompute_tables.py       # the headline / per-tier table numbers
SPORTD_BENCH=men   python analysis/beliefxt_fig.py emit xt_grid.npy /tmp/belxt_men.json     # xT robustness of the belief findings (Appendix C)
SPORTD_BENCH=women python analysis/beliefxt_fig.py emit xt_grid.npy /tmp/belxt_women.json
python analysis/beliefxt_fig.py plot /tmp/belxt_men.json /tmp/belxt_women.json
SPORTD_BENCH=women python analysis/robust_check.py   # value-model noise perturbation (Appendix D); SPORTD_BENCH=men for the men's set
```

The belief-decomposition and risk-percentile scripts in `eval/analysis/` read the per-action master tables in [`data/processed/`](data/processed) (`actions.csv`, `actions_men.csv`, `actions_women.csv`), which are committed. The risk-percentile and progression figures additionally need the broadcast media tree (`SPORTD_MEDIA`) and are skipped without it.

To *run and score* the benchmark you need nothing but the Hugging Face download and `eval/run_hf.py` (Section 2 above) — the prepped clips, frames, maps, and answer keys all ship there. The raw broadcast tree (`SPORTD_MEDIA`, laid out `<GAME>/<tier>/[clip|image]/<stem>.{mp4,png}`) is only for the advanced `bench.py` reproduction and for rebuilding the dataset; it is *not* the flat-by-uid HF layout.

### 3. Rebuild the value model and the benchmark

Every pipeline script resolves its paths from the repo, so they run from any directory. `SDB_BENCH` selects the benchmark (`men`, the default, or `women`); `valuation/bench_config.py` holds both configurations.

```bash
scripts/build_bench.sh                         # men: train -> score -> curate -> verify -> manifest
SDB_BENCH=women scripts/build_bench.sh         # the women's benchmark, same stages
SDB_BENCH=women scripts/build_bench.sh curate  # re-curate from the committed caches

# or stage by stage
python valuation/train_stack.py               # VAEP + xG + pass + turnover stack -> stack.pkl
python valuation/driver.py                    # score all 64 games, resumable -> caches/ + all_events/
python valuation/cull.py                      # regret tiers + variance gate -> culled/
python valuation/annotate_filter.py           # mechanism filter -> annotation/
python valuation/rerender_annotation_maps.py  # lettered player maps + per-decision tables
python valuation/verify.py                    # verification battery
python valuation/make_manifest.py             # freeze: sha256 of every stimulus, stack hash, thresholds
cd eval && python emit_answer_key.py          # ground_truth.csv + options.csv from the caches
```

|  | men (default) | women (`SDB_BENCH=women`) |
|---|---|---|
| train | Euro 2020 + 2024, 102 games | Women's Euro 2022 + 2025, 61 games |
| evaluate | FIFA World Cup 2022, 64 games | FIFA Women's World Cup 2023, 64 games |
| stack | `stack.pkl` | `women_stack.pkl` |
| caches | `caches/` | `women_caches/` |
| package | `stimuli/` (tracked) | `women_stimuli/` (ships on Hugging Face) |

Both train on the continental tournament and evaluate on the World Cup, so every scored decision is out of sample, and the two never share a competition id.

`driver.py` re-scores any game whose cache was produced by a different stack, so retraining never leaves stale caches behind. `cull.py` records the tercile edges it used in `<culled>/tercile_edges.json` and fails if any selected image is missing. `verify.py` checks orientation drift, left/right symmetry, turnover ordering and the turnover-value table from the caches alone, and adds xG and pass calibration on the held-out tournament when `STATSBOMB_DATA` is set. Every cache records the hash of the stack that produced it, and downstream scripts refuse stale caches.

On a Slurm cluster, `scripts/build_bench.slurm <stage>` runs one stage on a compute node (`SDB_WORK_ROOT` keeps the ~3 GB of rendered intermediates off a small home quota).

### 4. Walk through the value stack

[`notebooks/World_Cup_Final_VAEP.ipynb`](notebooks/World_Cup_Final_VAEP.ipynb) trains the stack inline and values every attacking decision of the 2022 final, Argentina 3–3 France, held out of training.

```bash
cd notebooks && jupyter lab World_Cup_Final_VAEP.ipynb
```

## Dataset

[`addisonwu05/sportsd`](https://huggingface.co/datasets/addisonwu05/sportsd) on the Hugging Face Hub (CC BY 4.0):

```
answer_key/     men_ground_truth.csv, men_options.csv, women_ground_truth.csv, women_options.csv
data/           <split>/<uid>/anon_map.png, clip.mp4, frames/*.jpg
responses/      <split>/responses_<model>.json   per-action probability / value / expected-value probes
manifest.csv    uid -> split, map path, clip path, frame count
```

`uid` is `<GAME>__<stem>`, for example `ARG_CRO_GAME__024m35_Argentina_Fernandez`, and keys every file.

## Citation

```bibtex
@article{cekinmez2026sportd,
  title   = {SportD: How do VLMs physically strategize?},
  author  = {Cekinmez, Jasin and Wu, Addison J. and Xia, Haotian and Shim, Kyumin Andrew and
             Putty, Anay and Xiao, Jinglin and Liu, Zhuohan and Liu, Leo and Shen, Weining},
  journal = {arXiv preprint arXiv:2607.14616},
  year    = {2026}
}
```

Event and 360 data are from [StatsBomb open data](https://github.com/statsbomb/open-data); action values follow [VAEP](https://github.com/ML-KULeuven/socceraction) (Decroos et al., 2019).

## License

Code is released under the [MIT License](LICENSE). The dataset on the Hugging Face Hub is CC BY 4.0; the underlying event data derives from [StatsBomb open data](https://github.com/statsbomb/open-data) and is used under its terms with attribution.
