"""Run and score the SportsD benchmark from a Hugging Face download --- self-contained.

No Google-Drive media, no repo pipeline, no vendor zoo. It needs only:
  * a SportsD HF download (manifest.csv + data/ + answer_key/), loaded by hf_loader.py
  * an OpenAI-compatible vision endpoint (OpenAI, OpenRouter, vLLM, ...) and an API key

For each event it sends exactly what the paper's map protocol sends (bench.py --prompt map,
neutral deliberation): the run-up frames, the HUD-masked decision freeze-frame, the anonymised
action map, and the byte-identical MAP_PROMPT text. It parses the ``ANSWER:`` line and scores
against the released key. Every answer is scoreable (regret / skill), so partial runs report.
The one difference from the committed runs is transport: this runner sends still frames to
every model over an OpenAI-compatible endpoint, whereas the committed Gemini runs sent the clip
as native video through Google's SDK.

Examples
--------
    hf download addisonwu05/sportsd --repo-type dataset --local-dir ./sportsd

    # OpenAI
    OPENAI_API_KEY=sk-... python eval/run_hf.py --hf ./sportsd --model gpt-4o --limit 20

    # OpenRouter (or any OpenAI-compatible base URL)
    OPENROUTER_API_KEY=sk-or-... python eval/run_hf.py --hf ./sportsd \
        --model qwen/qwen3-vl-8b-instruct \
        --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY

Results land in ``<out>/<model>/<split>_<config-hash>/events/<event-hash>.json`` and a printed accuracy / skill summary.
"""
from __future__ import annotations

import argparse
import base64
import json
import hashlib
import tempfile
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from hf_loader import load_hf_events, HFEvent
from bench import load_dotenv, MAP_PROMPT, CLIP_FRAMES, NEUTRAL_DELIB

ANSWER_RE = re.compile(r"ANSWER:\s*\**\s*([A-Za-z]+)\s*\**\s*$", re.MULTILINE)

def parse_answer(text: str) -> str | None:
    m = ANSWER_RE.findall(text or "")
    if not m:
        return None
    a = m[-1].strip().upper()
    return a if a == "SHOOT" or (len(a) == 1 and a.isalpha()) else None


def data_uri(p: Path) -> str:
    mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"


def images_for(e: HFEvent) -> list[Path]:
    """Run-up frames, then the decision freeze-frame, then the map: bench.py's order."""
    if e.decision is None:
        sys.exit(f"{e.uid}: this download has no decision.png. Re-download the dataset at the "
                 "revision pinned in the README; the paper prompt needs the decision frame.")
    return [*e.frames, e.decision, e.anon_map]


def build_prompt(e: HFEvent, interval: float) -> str:
    """The paper's map prompt, byte-identical to bench.py (--prompt map --risk-bias neutral)."""
    legal = {a for a in e.options if a != "SHOOT"}
    attack = ("They are attacking LEFT to RIGHT (the arrow on the map points the way)."
              if e.attack_dir == "left_to_right" else
              "They are attacking RIGHT to LEFT (the arrow on the map points the way).")
    return MAP_PROMPT.format(
        clip_desc=CLIP_FRAMES.format(n=len(e.frames), interval=interval),
        teammates=", ".join(sorted(legal)), attack=attack, deliberation=NEUTRAL_DELIB)


def ask(client, model: str, e: HFEvent, interval: float, tries: int = 5) -> str | None:
    imgs = [{"type": "image_url", "image_url": {"url": data_uri(p)}} for p in images_for(e)]
    content = imgs + [{"type": "text", "text": build_prompt(e, interval)}]
    for attempt in range(tries):
        try:
            r = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": content}])
            return r.choices[0].message.content or ""
        except Exception as exc:                      # noqa: BLE001
            if attempt == tries - 1:
                print(f"  ! {e.uid}: {type(exc).__name__}: {str(exc)[:100]}", file=sys.stderr)
                return None
            time.sleep(min(2 ** attempt, 20))


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path: Path, record) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                     encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default=os.environ.get("SPORTD_HF"),
                    help="path to the SportsD HF download (dir with manifest.csv)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (default: OpenAI)")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--split", choices=["men", "women", "all"], default="men")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N events (0 = all)")
    ap.add_argument("--interval", type=float, default=0.55, help="run-up frame interval in seconds, as stated in the prompt (the release's frames are 0.55 s apart)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="hf_results")
    ap.add_argument("--dry-run", action="store_true", help="validate inputs without API calls or a key")
    args = ap.parse_args()
    if args.limit < 0 or args.workers < 1 or args.interval <= 0:
        ap.error("limit must be nonnegative; workers and interval must be positive")

    events = load_hf_events(args.hf, split=None if args.split == "all" else args.split)
    if args.limit:
        events = events[:args.limit]
    for e in events:
        images_for(e)          # fail loudly before any request if the decision frame is absent
    if args.dry_run:
        print(f"Validated {len(events)} selected events (frames + decision frame + map); "
              "no API calls made.")
        return

    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("pip install openai")
    key = os.environ.get(args.api_key_env)
    if not key:
        sys.exit(f"set {args.api_key_env} in the environment")
    client = OpenAI(api_key=key, base_url=args.base_url, timeout=180.0, max_retries=0)

    slug = re.sub(r"[^A-Za-z0-9._-]", "_", args.model)
    config = {"model": args.model, "base_url": str(client.base_url),
              "split": args.split, "interval": args.interval,
              "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "loader": hashlib.sha256(Path(__file__).with_name("hf_loader.py").read_bytes()).hexdigest()}
    run_dir = Path(args.out) / slug / f"{args.split}_{fingerprint(config)[:16]}"
    outdir = run_dir / "events"
    outdir.mkdir(parents=True, exist_ok=True)
    atomic_json(run_dir / "run.json", config)
    print(f"{len(events)} events -> {args.model}  (workers={args.workers})", flush=True)
    # Hash every selected input before any request. Changes invalidate cached responses.
    event_hashes = {(e.split, e.uid): fingerprint({
        "options": e.options, "prompt": build_prompt(e, args.interval),
        "annotations": [e.astar, e.human, e.stratum],
        "images": [hashlib.sha256(p.read_bytes()).hexdigest() for p in images_for(e)]
    }) for e in events}

    def run_one(e: HFEvent) -> dict:
        cached = outdir / f"{fingerprint([e.split, e.uid])}.json"
        if cached.exists():
            try:
                rec = json.loads(cached.read_text())
                if (isinstance(rec, dict) and not rec.get("errored", True)
                        and rec.get("input_hash") == event_hashes[e.split, e.uid]
                        and isinstance(rec.get("reply"), str)):
                    rec["answer"] = parse_answer(rec["reply"])
                    rec.update(e.score(rec["answer"]))
                    return rec
            except (ValueError, OSError):
                pass
        reply = ask(client, args.model, e, args.interval)
        answer = parse_answer(reply) if reply is not None else None
        sc = e.score(answer) if reply is not None else None
        rec = {"uid": e.uid, "split": e.split, "stratum": e.stratum,
               "answer": answer, "astar": e.astar, "human": e.human,
               "errored": reply is None, **(sc or {}), "reply": reply,
               "input_hash": event_hashes[e.split, e.uid], "prompt": build_prompt(e, args.interval),
               "options": e.options}
        atomic_json(cached, rec)
        return rec

    recs, done = [], 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, e): e for e in events}
        for f in as_completed(futs):
            recs.append(f.result()); done += 1
            if done % 25 == 0:
                print(f"  {done}/{len(events)}", flush=True)

    scored = [r for r in recs if not r["errored"] and "skill" in r]
    errored = sum(1 for r in recs if r["errored"])
    def mean(field):
        return round(sum(r[field] for r in scored) / len(scored), 4) if scored else None
    summary = {"model": args.model, "split": args.split, "n_selected": len(recs),
               "n_scored": len(scored), "n_errored": errored,
               "n_invalid": sum(not r["valid"] for r in scored),
               "accuracy": mean("correct"), "mean_skill": mean("skill"),
               "mean_regret": mean("regret")}
    atomic_json(run_dir / "summary.json", summary)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(f"  -> {run_dir}")
    if errored:
        sys.exit(1)



if __name__ == "__main__":
    main()
