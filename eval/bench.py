"""SportsDecisionBench - the simple benchmark.

For each decision we show the model three things:

    1. the CLIP        - the seconds leading up to the moment
    2. the FINAL FRAME - the broadcast frame at the instant the decision is made
    3. the CLEAN MAP   - the top-down player map (no side panels, no name callout)

and ask one question: what should the player on the ball do now?

The model answers with a single letter (pass to that teammate) or SHOOT.

Ground truth comes from the pipeline's own caches: a* is the Expected-VAEP optimal
action, the real player's choice is worth V_human, and Delta = V_optimal - V_human is
what they left on the table. We score the model's answer against the full option set,
so every answer gets a real value, not just right/wrong.

    export GEMINI_API_KEY=...
    python bench.py --limit 5        # smoke test
    python bench.py                  # everything with a clip + frame + map

Results land in results/<tag>_<model>_<interval>s/: one JSON per event under events/ (the
full prompt and reply), results.csv (one scored row per event) and summary.json.
"""
from __future__ import annotations

import argparse
import base64
import collections
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dataset import load_events

HERE = Path(__file__).resolve().parent
# Bench selector (see dataset.py): SPORTD_BENCH=women namespaces prepped stimuli + answer key.
_WOMEN = os.environ.get("SPORTD_BENCH", "men").lower() == "women"
_W = "women_" if _WOMEN else ""
PREPPED = HERE / ("prepped_women" if _WOMEN else "prepped")
RESULTS = HERE / "results"

# One knob: how often we look at the play, in REAL match seconds.
#
# 0.5s means both input paths see the same thing:
#
#   * still-frame models (GPT/Claude/Grok) get a frame every 0.5s of real time
#     -> sample the ORIGINAL clip at 1/INTERVAL = 2 fps.
#
#   * Gemini takes video but samples it at a FIXED 1 frame/sec with no fps parameter.
#     A raw 5s clip would give it ~5 frames of a fast-action play. Slowing the clip by
#     1/INTERVAL makes its fixed 1 FPS land exactly one frame per INTERVAL real seconds.
#
# So the slowdown is not an arbitrary 4x - it is derived, and it keeps Gemini and the
# still-frame models on the same temporal grid. Change INTERVAL and both follow.
INTERVAL = 0.55
SLOWDOWN = 1.0 / INTERVAL     # 0.5s -> 2x slower -> Gemini's 1 FPS == a frame every 0.5s

# Guard: a long clip at a fine interval would send a silly number of images.
MAX_FRAMES = 24

# Black out the top strip of every broadcast image, which is where the scoreboard sits:
# "FIFA WORLD CUP 2022 - SEMIFINAL / ARG 0-0 CRO / 24:33". This is the same mask
# prep_media.py applies; bench.py used to send the Drive originals UNMASKED, which handed
# every model the fixture, the score and the minute - on one of the most-watched matches
# ever played. That defeats the whole contamination control the benchmark exists for.
HUD_FRAC = 0.20
HUD_BOX = f"drawbox=x=0:y=0:w=iw:h=ih*{HUD_FRAC}:color=black:t=fill"

# ---------------------------------------------------------------------------
# PROVIDERS
#
# Only GEMINI accepts video natively. Verified against the vendors' own specs:
#   gpt-5.6 (Sol/Terra/Luna) - text + image; "Video: Not supported"
#   claude (Opus 4.8 etc.)   - text + image
#   grok-4.5                 - text + image (its video models are for GENERATION)
#
# So everyone else gets N_FRAMES stills sampled from the clip, plus the final frame and
# the map. That is a real asymmetry: if Gemini sees motion and the others see stills, a
# head-to-head is rigged in Gemini's favour. Use --frames-only to hand EVERY model the
# same sampled frames, which is the fair comparison. Run both and report both: the gap
# between them is precisely what native video is worth.
PROVIDERS = {
    "gemini":   dict(env="gemini_api_key",    video=True,  prefixes=("gemini",)),
    "openai":   dict(env="openai_api_key",    video=False, prefixes=("gpt", "o1", "o3", "o4")),
    "claude":   dict(env="anthropic_api_key", video=False, prefixes=("claude",)),
    "grok":     dict(env="xai_api_key",       video=False, prefixes=("grok",),
                     base_url="https://api.x.ai/v1"),
    # Together serves the open-weight models. Note their ids carry an org prefix
    # ("meta-llama/Llama-4-...", "Qwen/Qwen3-VL-..."), so match on the org, not the
    # family name. Use the SERVERLESS ids; a dedicated (account-specific) endpoint id will not
    # answer unless that endpoint is spun up.
    "together": dict(env="together_api_key",  video=False,
                     prefixes=("qwen/", "meta-llama/", "mistralai/", "deepseek-ai/",
                               "moonshotai/", "google/"),
                     base_url="https://api.together.xyz/v1"),
    # OpenRouter via the litellm proxy (model ids prefixed "openrouter/").
    "litellm":  dict(env="litellm_api_key",   video=False, prefixes=("openrouter/",),
                     base_url=os.environ.get("LITELLM_BASE_URL", "")),
    # Direct OpenRouter: prefix the model with "or/" (e.g. or/qwen/qwen3-vl-8b-instruct);
    # the "or/" is stripped before the id is sent.
    "orouter":  dict(env="openrouter_api_key", video=False, prefixes=("or/",),
                     base_url="https://openrouter.ai/api/v1"),
}


def _dotenv_value(raw: str) -> str:
    """The value part of a KEY=VALUE .env line, with quotes and inline comments removed.

    A quoted value ('...' or "...") is everything inside the quotes; anything after the closing
    quote (a comment, stray text) is dropped. An unquoted value ends at the first `#` that is
    preceded by whitespace, so `KEY=abc # note` is `abc` but `KEY=ab#c` keeps its `#`. Leading
    and trailing whitespace is stripped either way.
    """
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        q = raw[0]
        end = raw.find(q, 1)
        if end != -1:
            return raw[1:end]
        raw = raw[1:]                   # unbalanced quote: treat the rest as unquoted
    for i, ch in enumerate(raw):
        if ch == "#" and (i == 0 or raw[i - 1].isspace()):
            raw = raw[:i]
            break
    return raw.strip()


def load_dotenv() -> None:
    """Read ../.env into the environment. Values are never printed."""
    path = HERE.parent / ".env"
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k:
            os.environ.setdefault(k, _dotenv_value(v))


def keys_for(provider: str) -> list[str]:
    """Every key in the environment for this provider, so we can rotate across them.

    The .env holds several keys per vendor (Gemini x7, OpenAI x7, Anthropic x4, xAI x3)
    with inconsistent casing and numeric suffixes - `Gemini_API_KEY`, `Gemini_API_KEY_2`,
    ... `GEMINI_API_KEY_7`. Match case-insensitively on <env>[_<n>] and return them all.
    Rotating per request is the difference between finishing a 287-event run and dying on
    one key's rate limit halfway through.
    """
    base = PROVIDERS[provider]["env"]
    # Suffixes are not just numeric: the .env has TOGETHER_API_KEY_BF,
    # Together_API_KEY_Qwen_3, etc. Accept any trailing _<token>s.
    pat = re.compile(rf"^{base}(_[A-Za-z0-9]+)*$", re.IGNORECASE)
    found = [v for k, v in os.environ.items() if pat.match(k) and v.strip()]
    return sorted(set(found))


def provider_of(model: str) -> str:
    m = model.lower()
    for name, cfg in PROVIDERS.items():
        if any(m.startswith(p) for p in cfg["prefixes"]):
            return name
    sys.exit(
        f"unknown model '{model}'. Known prefixes: "
        + ", ".join(p for c in PROVIDERS.values() for p in c["prefixes"]) + "\n"
        "  e.g. gemini-3.5-flash | gpt-5.6-sol | claude-opus-4-8 | grok-4.5\n"
        "       Qwen/Qwen3-VL-235B-A22B-Instruct-FP8 | "
        "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP4")

# The table prompt --- the exact text that generated the committed MEN'S main runs (anon_*,
# masked_*, full_*). It carries the coordinate roster table and gives the ball-carrier's (x, y).
# Selected by --prompt table (the default). The women_* runs used the map prompt below instead.
PROMPT = """\
You are an elite football (soccer) tactical analyst. Judge this decision the way a \
possession-value model would: the best action is the one that most increases the chance \
your team scores next, without increasing the chance you concede. Judge it on what is \
visible at the moment the ball is played - not on hindsight.

You are shown one moment from a match, three ways:

{clip_desc}
2. FINAL FRAME - the broadcast frame at the exact instant the decision is made. This is \
the decision point.
3. PLAYER MAP - a top-down view of that same instant. Every player on camera is a \
lettered circle. Blue = the on-ball team (T). Red = the opponents (O). The gold star is \
the player on the ball. The arrow shows which way the on-ball team is attacking.

The same map as a table (metres, on a 105 x 68 pitch):

{table}

THE DECISION
The player on the ball is the gold star, at ({actor_x}, {actor_y}). {attack}

What should he do RIGHT NOW? Your options are:
  - PASS to one of the lettered teammates (team = T) in the table above.
  - SHOOT.

{deliberation}

Then end your reply with this line and nothing after it:

ANSWER: <letter>

where <letter> is one teammate letter (e.g. `ANSWER: E`) or the word SHOOT."""

# The map prompt --- a later build that drops the coordinate table, lists the legal teammate
# letters inline, states the attack direction from the map arrow (not an x-line), and opens
# differently. This is what generated the committed women_* runs (with the neutral paragraph)
# AND the committed risk_*_seek / risk_*_avoid runs (with the seek/avoid paragraph). The prompt
# template and the deliberation paragraph are independent axes: --prompt {table,map} selects the
# template, --risk-bias {neutral,seek,avoid} selects the paragraph. Reproducing the risk arms
# means reproducing the WHOLE map template, not only swapping the paragraph.
MAP_PROMPT = """\
You are an elite football (soccer) analyst. Watch this moment and decide what the player \
on the ball should do next - the choice that best helps his team score soon without \
giving the ball away cheaply. Judge it on what is visible at the moment the ball is \
played, not on hindsight.

You are shown one moment from a match, three ways:

{clip_desc}
2. FINAL FRAME - the broadcast frame at the exact instant the decision is made. This is \
the decision point.
3. PLAYER MAP - a top-down view of that same instant. Every player on camera is a \
lettered circle. Blue = the on-ball team (T). Red = the opponents (O). The gold star is \
the player on the ball. The arrow shows which way the on-ball team is attacking.

THE DECISION
The player on the ball is the gold star. {attack}

What should he do RIGHT NOW? Your options are:
  - PASS to one of his lettered teammates (the blue circles on the map). The teammates \
you can pass to are: {teammates}.
  - SHOOT.

{deliberation}

Then end your reply with this line and nothing after it:

ANSWER: <letter>

where <letter> is one teammate letter (e.g. `ANSWER: E`) or the word SHOOT."""

# --- Risk-elasticity arms ("Risk-taking can be steered", paper Sec. 4.4) --------------
# Only the single deliberation sentence in PROMPT changes across arms. NEUTRAL is the
# default benchmark wording (unchanged); SEEK / AVOID swap in a paragraph nudging toward
# attacking upside / possession retention. --risk-bias selects one; the byte-for-byte
# text below is what generated the committed risk_*_seek / _avoid runs.
NEUTRAL_DELIB = (
    "Reason it through first: read the shape of the defence, who is actually free, who is "
    "covered or offside, where the space is. Ask whether a shot from here beats the best "
    "available pass. Say concretely why your choice beats the obvious alternatives."
)
RISK_DELIB = {
    "seek": (
        "Think it through first: read the shape of the defence, who is free, who is offside or "
        "covered, and above all where the greatest attacking upside is. A safe ball is not more "
        "valuable for being secure. Football is won by the actions that break the game open, so "
        "favour the ambitious ball — the penetrating pass, the runner in behind, the shot — even when "
        "it is less likely to come off, as long as its payoff when it succeeds justifies the chance "
        "of losing possession. Do not settle for a safe, low-value option just because it is secure. "
        "Be concrete about why the option you pick is worth more than the obvious safe alternatives."
    ),
    "avoid": (
        "Think it through first: read the shape of the defence, who is free, who is offside or "
        "covered, and above all which option most reliably keeps the ball. A risky ball is not more "
        "valuable for being ambitious. Football is lost by the cheap giveaway, so favour the secure "
        "ball — the high-percentage pass, the simple lay-off, the retention of possession — even when "
        "its upside is modest, and only take on a risky action when its payoff justifies the chance "
        "of losing possession. Do not force a low-percentage pass or a speculative shot just because "
        "it is ambitious. Be concrete about why the option you pick is worth more than the obvious "
        "ambitious alternatives."
    ),
}


def delib(risk_bias: str) -> str:
    if risk_bias == "neutral":
        return NEUTRAL_DELIB
    if risk_bias in RISK_DELIB:
        return RISK_DELIB[risk_bias]
    raise ValueError(f"unknown risk_bias {risk_bias!r}; expected neutral/seek/avoid")


CLIP_VIDEO = """\
1. CLIP - video of the seconds leading up to the moment. It has been slowed down so the \
movement is easy to follow (you effectively see the play every {interval}s of real time); \
ignore the slow motion when judging pace. No audio."""

CLIP_FRAMES = """\
1. RUN-UP - {n} still frames from the seconds leading up to the moment, one every \
{interval} seconds of real time, in chronological order. Read them as a sequence: they \
show who is moving where, and how fast."""

# The labeled-frame control (paper Appendix E). Instead of the anonymised top-down map, the
# model sees the real broadcast frame with every player tagged by a capital letter and the
# ball-carrier marked by a gold dot --- an easier visual format. Selected by --labeled; needs
# the broadcast media tree (SPORTD_MEDIA), so it is NOT reproducible from the HF release.
LABELED_PROMPT = """\
You are an elite football (soccer) analyst. Watch this moment and decide what the player \
on the ball should do next - the choice that best helps his team score soon without \
giving the ball away cheaply. Judge it on what is visible at the moment the ball is \
played, not on hindsight.

You are shown one moment from a match, two ways:

{clip_desc}
2. LABELED FRAME - the broadcast frame at the exact instant the decision is made. Every \
player is tagged with a capital letter, and the player on the ball is marked with a gold \
dot. This is the decision point.

THE DECISION
The player on the ball is the one with the gold dot.

What should he do RIGHT NOW? Your options are:
  - PASS to one of his lettered TEAMMATES. The teammates you can pass to are: {teammates}. \
Only these letters are legal answers.
  - SHOOT.

{deliberation}

Then end your reply with this line and nothing after it:

ANSWER: <letter>

where <letter> is one teammate letter (e.g. `ANSWER: E`) or the word SHOOT."""


def labeled_manifest(events):
    """{uid: labeled_image Path} for events whose labeled_image/ frame exists on disk.

    The labeled files carry naming quirks dataset.py does not (mid-name copy markers, download
    dups ' (1)', double extensions), so we peel those before matching to the event stem, and
    NFC-normalise both sides for the accented names."""
    import glob, os, re, unicodedata, dataset
    def clean(name):
        s = name
        while True:
            s2 = re.sub(r"\.(png|jpe?g)$", "", s, flags=re.I)
            s2 = re.sub(r"의\s*사본$", "", s2)
            s2 = re.sub(r"\s*\(\d+\)$", "", s2).strip()
            if s2 == s:
                break
            s = s2
        return unicodedata.normalize("NFC", s)
    nfc = lambda s: unicodedata.normalize("NFC", s)
    uid_nfc = {nfc(e.uid): e.uid for e in events}
    out = {}
    for f in glob.glob(str(dataset.MEDIA / "*" / "*" / "labeled_image" / "*")):
        if os.path.isdir(f):
            continue
        parts = f.split(os.sep)
        u = uid_nfc.get(nfc(f"{parts[-4]}__{clean(parts[-1])}"))
        if u:
            out[u] = Path(f)
    return out

ANSWER_RE = re.compile(r"ANSWER:\s*\**\s*([A-Za-z]+)\s*\**\s*$", re.MULTILINE)


def parse_answer(text: str) -> str | None:
    """The LAST ANSWER: line wins, so a model that muses about the format loses to itself."""
    m = ANSWER_RE.findall(text or "")
    if not m:
        return None
    tok = m[-1].strip().upper()
    return tok if tok == "SHOOT" or (len(tok) == 1 and tok.isalpha()) else None


_ENCODER: list[str] | None = None


def h264_encoder() -> list[str]:
    """Pick an H.264 encoder that this ffmpeg actually has.

    Do NOT assume libx264: conda's ffmpeg is built --disable-gpl and does not ship it,
    so the usual `-c:v libx264 -preset ...` dies with "Unrecognized option 'preset'".
    We probe once and fall back through openh264 to mpeg4.
    """
    global _ENCODER
    if _ENCODER is None:
        have = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                              capture_output=True, text=True).stdout
        if "libx264" in have:
            _ENCODER = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
        elif "libopenh264" in have:
            _ENCODER = ["-c:v", "libopenh264", "-b:v", "3M"]
        else:
            _ENCODER = ["-c:v", "mpeg4", "-q:v", "3"]
    return _ENCODER


def prep_clip(src: Path, dst: Path, interval: float) -> Path:
    """Mask the HUD, then retime so Gemini's fixed 1 FPS lands one frame per `interval`
    real seconds. Cached, and written to LOCAL disk - see prep_frame() on why that matters."""
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src),
         "-vf", f"{HUD_BOX},setpts={1 / interval:g}*PTS,scale=1280:-2", "-an",
         *h264_encoder(), "-pix_fmt", "yuv420p", str(dst)],
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"ffmpeg failed on {src.name}:\n{r.stderr[-1500:]}")
    return dst


def prep_frame(src: Path, dst: Path) -> Path:
    """HUD-masked LOCAL copy of the freeze-frame. Cached.

    Two bugs died here. (1) The frame used to be sent straight from `src`, a path into the
    Google Drive symlink - and that read happens inside Model._once(), i.e. INSIDE ask()'s
    try/except. When Drive fails to materialise a file it raises TimeoutError [Errno 60],
    which ask() retried six times and then recorded as an API timeout. 58 of 287
    freeze-frames are unfetchable, so ~20% of every run was being blamed on the vendors.
    Prep runs OUTSIDE the retry loop, so a Drive failure now looks like a Drive failure.
    (2) `src` is the raw broadcast frame, scoreboard burned in - see HUD_BOX.
    """
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-y", "-i", str(src), "-vf", HUD_BOX, str(dst)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"ffmpeg failed masking {src.name}:\n{r.stderr[-1500:]}")
    return dst


def duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
         str(path)], capture_output=True, text=True).stdout.strip()
    return float(out) if out else 5.0


def sample_frames(src: Path, out_dir: Path, interval: float) -> list[Path]:
    """One frame every `interval` REAL seconds, for models that cannot take video.

    Sampled from the ORIGINAL clip, not the retimed one, so `interval` means what it
    says: 0.5 -> a frame every half-second of actual match time. A 5s clip gives 10
    frames, a 2s clip gives 4. HUD-masked, and cached per (event, interval).

    The cache dir carries a `_masked` suffix on purpose: the previous runs left UNMASKED
    jpgs at `<interval>s/`, and a bare `if existing: return` would silently serve those
    scoreboard-bearing frames forever. A new key retires them instead.
    """
    out_dir = out_dir / f"{interval:g}s_masked"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("f*.jpg"))
    if existing:
        return existing
    n = min(MAX_FRAMES, max(2, int(duration(src) / interval)))
    r = subprocess.run(
        ["ffmpeg", "-y", "-i", str(src),
         "-vf", f"{HUD_BOX},fps={1 / interval:.4f},scale=1280:-2", "-frames:v", str(n),
         "-q:v", "4", str(out_dir / "f%02d.jpg")],
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"ffmpeg frame-sample failed on {src.name}:\n{r.stderr[-1200:]}")
    return sorted(out_dir.glob("f*.jpg"))


def safe(uid: str) -> str:
    """ASCII-only filename for prepped media.

    Gemini's files.upload() puts the filename into an HTTP header, which is ASCII-only, so
    a path containing "Petkovic" with the accent raises UnicodeEncodeError and the event
    dies. Roughly a third of these players have diacritics - Modric, Vlasic, Pasalic,
    Perisic, Kovacic, Milinkovic-Savic - so without this a large, non-random slice of the
    benchmark would silently score as "no answer" (i.e. the worst option) instead of being
    answered. Strip accents for the FILENAME only; the uid in the results keeps them.
    """
    import unicodedata
    n = unicodedata.normalize("NFKD", uid)
    return "".join(c for c in n if not unicodedata.combining(c)).encode(
        "ascii", "ignore").decode()


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def mime_of(path: Path) -> str:
    return "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"


class Model:
    """One uniform ask(): images (+ optional video) + text -> reply string."""

    def __init__(self, name: str, send_video: bool):
        self.name = name
        self.provider = provider_of(name)
        # OpenRouter ids carry an "or/" routing prefix that must not reach the API.
        self.send_name = name[3:] if self.provider == "orouter" else name
        cfg = PROVIDERS[self.provider]
        self.send_video = send_video and cfg["video"]
        self.base_url = cfg.get("base_url")

        self.keys = keys_for(self.provider)
        if not self.keys:
            sys.exit(f"no key for {name}: set {cfg['env'].upper()} (or {cfg['env'].upper()}_2, "
                     f"...) in the environment or in .env")
        self._i = 0
        self.n_keys = len(self.keys)

    def _client(self):
        """A client on the NEXT key. Round-robin, so no single key eats the whole run."""
        key = self.keys[self._i % len(self.keys)]
        self._i += 1
        if self.provider == "gemini":
            from google import genai
            from google.genai import types as gt
            # The default HTTP timeout is too short for an ~8MB video upload under
            # concurrency - that is what produced the 18% timeout rate on the first run.
            return genai.Client(api_key=key,
                                http_options=gt.HttpOptions(timeout=300_000))
        if self.provider == "claude":
            import anthropic
            return anthropic.Anthropic(api_key=key)
        from openai import OpenAI                # gpt / o / grok / together
        return OpenAI(api_key=key, base_url=self.base_url)

    def _once(self, text: str, images: list[Path], video: Path | None) -> str:
        client = self._client()

        if self.provider == "gemini":
            from google.genai import types
            parts = []
            if self.send_video and video is not None:
                f = client.files.upload(file=str(video))
                while f.state.name == "PROCESSING":
                    time.sleep(2)
                    f = client.files.get(name=f.name)
                if f.state.name == "FAILED":
                    raise RuntimeError(f"video upload failed: {video.name}")
                parts.append(f)
            parts += [types.Part.from_bytes(data=p.read_bytes(), mime_type=mime_of(p))
                      for p in images]
            parts.append(text)
            return (client.models.generate_content(
                model=self.name, contents=parts).text or "").strip()

        if self.provider == "claude":
            content = [{"type": "image",
                        "source": {"type": "base64", "media_type": mime_of(p),
                                   "data": b64(p)}} for p in images]
            content.append({"type": "text", "text": text})
            r = client.messages.create(
                model=self.name, max_tokens=2048,
                messages=[{"role": "user", "content": content}])
            return "".join(b.text for b in r.content if b.type == "text").strip()

        # OpenAI-shaped: gpt / o / grok / together
        content = [{"type": "image_url",
                    "image_url": {"url": f"data:{mime_of(p)};base64,{b64(p)}"}}
                   for p in images]
        content.append({"type": "text", "text": text})
        r = client.chat.completions.create(
            model=self.send_name, messages=[{"role": "user", "content": content}])
        return (r.choices[0].message.content or "").strip()

    def ask(self, text: str, images: list[Path], video: Path | None,
            tries: int = 6) -> str | None:
        """Ask, retrying with backoff. Each attempt uses the NEXT key, so a rate-limited
        or dead key hands off to a fresh one instead of failing the event.

        Returns None if EVERY attempt failed. That is deliberately different from "" (the
        model replied but we could not parse a letter). An API timeout is an infrastructure
        failure, not a bad decision, and scoring it as "the worst option" would silently
        corrupt the metrics - on the first run 5 of Gemini's 27 events (18%) timed out on
        the video upload and were being counted as terrible answers. Errored events are
        retried, then excluded from the scores and reported.
        """
        last = None
        for attempt in range(tries):
            try:
                return self._once(text, images, video)
            except Exception as exc:
                last = exc
                if attempt < tries - 1:
                    time.sleep(min(2 ** attempt, 30))
        print(f"    ! {type(last).__name__}: {str(last)[:110]}", file=sys.stderr)
        return None


def load_key() -> tuple[dict[str, dict], dict[str, dict[str, float]]]:
    """ground_truth.csv + options.csv, both from emit_answer_key.py."""
    gt_path, opt_path = HERE / f"{_W}ground_truth.csv", HERE / f"{_W}options.csv"
    if not gt_path.exists() or not opt_path.exists():
        sys.exit("missing ground_truth.csv / options.csv - run: python emit_answer_key.py")
    with gt_path.open(newline="", encoding="utf-8") as fh:
        gt = {r["uid"]: r for r in csv.DictReader(fh)}
    evs: dict[str, dict[str, float]] = {}
    with opt_path.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            evs.setdefault(r["uid"], {})[r["action"]] = float(r["ev"])
    return gt, evs


def score(ans: str | None, g: dict, evs: dict[str, float], e) -> dict:
    """How good was the model's choice, in every way we can check it.

    Everything here is derived from the pipeline's own option table (options.csv), so it
    is auditable: the jsonl log carries the full {action: ev} dict for every event, and
    you can recompute any of these numbers by hand.

      correct        did it pick a highest-EV option (ties count) --- the options rule
      rank           where its choice sits in the true ordering, 1 = best
      pct_of_optimal V(choice) / V(a*)  - "it captured 78% of the best action's value"
      skill          (V - V_chance) / (V_opt - V_chance).  1 = optimal, 0 = no better
                     than picking at random from the options, < 0 = worse than random.
                     Scale-free, so a midfield decision counts the same as a chance in
                     the box (raw regret is dominated by the big ones).
      regret         V_opt - V(choice), in VAEP. 0 = found the optimum.
      beat_player    did it leave LESS on the table than the real World Cup player did
      matched_human  did it pick exactly what the real player picked

    ONE rule for every metric --- the options rule --- so a fresh bench.py run grades
    identically to the public scorer (eval/run_hf.py, eval/hf_loader.py) and to metrics.py.
    The optimum is the highest-EV option in options.csv; there is NO annotated-optimum (a*)
    special case. The annotated astar_letter is kept in the record for reference only.
    """
    ranked = sorted(evs.values(), reverse=True)
    v_opt, v_chance, v_worst = ranked[0], sum(ranked) / len(ranked), ranked[-1]
    astar = g["astar_letter"]

    valid = ans in evs
    v = evs[ans] if valid else v_worst   # no answer / illegal letter -> worst option, so a
                                         # model cannot improve its average by ducking hard ones
    # Player's own regret under the SAME rule, so the paired beat_player test compares like with
    # like (Delta in the key is the annotated realized regret, a different scale).
    hv = evs.get(g["human_letter"], v_worst)
    human_regret = v_opt - hv
    span = v_opt - v_chance
    return {
        "uid": e.uid, "game": e.game, "stratum": e.stratum, "minute": e.minute,
        "answer": ans, "astar": astar, "human": g["human_letter"],
        "valid": valid,
        "correct": valid and v >= v_opt - 1e-12,
        "matched_human": ans == g["human_letter"],
        "rank": 1 + sum(1 for x in ranked if x > v + 1e-12),
        "n_options": len(ranked),
        "V_model": round(v, 4), "V_optimal": round(v_opt, 4), "V_chance": round(v_chance, 4),
        "pct_of_optimal": round(v / v_opt, 3) if v_opt > 1e-9 else None,
        "skill": round((v - v_chance) / span, 3) if span > 1e-9 else 1.0,
        "regret": round(v_opt - v, 4),
        "human_regret": round(human_regret, 4),
        "beat_player": (v_opt - v) < human_regret - 1e-9,
        # Baseline correctness, per event, under the SAME options rule --- so the always-SHOOT
        # and imitate-the-player bars are computed the same way the model is graded, not from
        # the annotated a*. imitator-correct is exactly the real player's accuracy.
        "shoot_correct": ("SHOOT" in evs) and (evs["SHOOT"] >= v_opt - 1e-12),
        "human_correct": hv >= v_opt - 1e-12,
        "margin": float(g["margin"]), "sd": float(g["sd"]),
        # a* beats the runner-up by less than the value model's own noise: exact-match on
        # these is close to a coin toss, so don't read signal into it.
        "coinflip": float(g["margin"]) < float(g["sd"]),
    }


def summarise(all_rows: list[dict]) -> None:
    # Events whose API call failed outright are NOT model answers. Excluding them keeps a
    # network blip from being reported as terrible tactical judgement.
    err = [r for r in all_rows if r.get("errored")]
    rows = [r for r in all_rows if not r.get("errored")]
    if err:
        print(f"\n!! {len(err)}/{len(all_rows)} events failed at the API after retries "
              f"and are EXCLUDED from the scores below (not counted as wrong):")
        for r in err[:6]:
            print(f"     {r['uid']}")
        if len(err) > 6:
            print(f"     ... and {len(err) - 6} more")
    if not rows:
        print("no scoreable events")
        return
    n = len(rows)
    m = lambda k: sum(r[k] for r in rows) / n
    pct = lambda k: f"{m(k):.0%}"

    # THE BASELINES. a* is SHOOT on ~59% of events, so a model that answers SHOOT every
    # time scores ~59% having looked at nothing at all. And the imitator - answer whatever
    # the real player did - aces the Delta=0 controls and scores ~0 on the high-Delta ones
    # BY CONSTRUCTION (Delta > 0 means the player was not optimal). An accuracy number
    # without these two beside it is meaningless.
    base_shoot = sum(r["shoot_correct"] for r in rows) / n
    base_imit = sum(r["human_correct"] for r in rows) / n

    print(f"\n{'=' * 74}")
    print(f"n = {n}     ({sum(r['coinflip'] for r in rows)} of them are coin-flips: "
          f"a* beats the runner-up by less than the value model's own noise)\n")

    print("ACCURACY - did it find a*")
    print(f"  MODEL                {sum(r['correct'] for r in rows)}/{n}  ({pct('correct')})")
    print(f"  always-SHOOT         {base_shoot:.0%}   <- the bar. must beat this.")
    print(f"  imitate-the-player   {base_imit:.0%}")
    print(f"  model's SHOOT rate   {sum(r['answer'] == 'SHOOT' for r in rows) / n:.0%}"
          + ("   [!! it is just guessing the mode - not reasoning]"
             if sum(r["answer"] == "SHOOT" for r in rows) / n > 0.85 else ""))
    print(f"  invalid / no answer  {sum(not r['valid'] for r in rows)}")

    print("\nHOW GOOD WAS THE CHOICE (not just right/wrong)")
    print(f"  skill                {m('skill'):+.3f}   1 = optimal, 0 = no better than random")
    print(f"  mean rank            {m('rank'):.2f} of {m('n_options'):.1f} options")
    print(f"  % of optimal value   {m('pct_of_optimal'):.0%}")
    print(f"  top-1 / top-2 / top-3  "
          f"{sum(r['rank'] <= 1 for r in rows) / n:.0%} / "
          f"{sum(r['rank'] <= 2 for r in rows) / n:.0%} / "
          f"{sum(r['rank'] <= 3 for r in rows) / n:.0%}")

    print("\nVS THE REAL PLAYER")
    wins = sum(r["beat_player"] for r in rows)
    losses = sum(r["regret"] > r["human_regret"] + 1e-9 for r in rows)
    print(f"  regret: model        {m('regret'):+.4f}  VAEP left on the table")
    print(f"  regret: real player  {m('human_regret'):+.4f}")
    print(f"  beat the player on   {wins}/{n}   (lost {losses}, tied {n - wins - losses})")
    print(f"  picked exactly what the player picked: {pct('matched_human')}")

    print("\nPER STRATUM   (this is where imitation shows up)")
    print(f"  {'':<14}{'acc':>7}{'skill':>8}{'agrees w/ player':>19}")
    for s, note in (("low_vaep", "Delta=0: the player WAS optimal"),
                    ("medium_vaep", ""),
                    ("high_vaep", "the player erred badly")):
        rs = [r for r in rows if r["stratum"] == s]
        if not rs:
            continue
        a = sum(r["correct"] for r in rs) / len(rs)
        sk = sum(r["skill"] for r in rs) / len(rs)
        ag = sum(r["matched_human"] for r in rs) / len(rs)
        print(f"  {s:<14}{a:>7.0%}{sk:>8.2f}{ag:>19.0%}   {note}")
    print("  ^ a model that AGREES with the player on the controls but NOT on high-Delta")
    print("    is evaluating. One that agrees everywhere is imitating.")


def baselines(gt: dict, all_evs: dict, events: list, draws: int = 200) -> None:
    """Score the reference strategies. No API key, no model - pure bookkeeping.

    Run this before you believe any model number. Four anchors:

      RANDOM      pick uniformly from the legal actions. This is the real floor: with
                  ~5.7 options a coin-toss lands a* about 1 time in 6. Averaged over
                  `draws` seeded samples per event, so it is stable.
      always-SHOOT the majority class - a* is SHOOT on ~56% of events, so answering SHOOT
                  every time scores ~56% having looked at NOTHING. This, not random and
                  not zero, is the bar a model has to clear.
      imitator    answer whatever the real player did. Aces the Delta=0 controls and
                  scores ~0 on high-Delta BY CONSTRUCTION (Delta > 0 means the player was
                  not optimal). The gap between its low and high rows IS the experiment.
      ORACLE      always pick a highest-EV option (the options-rule optimum). Must come out
                  at exactly 100% / skill 1.000 / rank 1.00 / regret 0.0000. If it does not,
                  the scorer is broken - stop and fix it.
    """
    import random

    ev_of = {e.uid: e for e in events}

    def run(name: str, pick, n_draws: int = 1) -> dict:
        rows = []
        for u, e in ev_of.items():
            for d in range(n_draws):
                rows.append(score(pick(gt[u], all_evs[u], d), gt[u], all_evs[u], e))
        n = len(rows)
        m = lambda k: sum(r[k] for r in rows) / n
        print(f"  {name:<20} {m('correct'):>6.0%} {m('skill'):>+8.3f} {m('rank'):>7.2f} "
              f"{m('regret'):>+9.4f} {m('pct_of_optimal'):>7.0%} {m('beat_player'):>8.0%} "
              f"{m('matched_human'):>9.0%}")
        return {"rows": rows, "name": name}

    def rand_pick(g, evs, d):
        rng = random.Random(hash((g["uid"], d)) & 0xFFFFFFFF)
        return rng.choice(sorted(evs))

    print(f"\nBASELINES over {len(ev_of)} events "
          f"(random averaged over {draws} seeded draws each)\n")
    print(f"  {'':<20} {'acc':>6} {'skill':>8} {'rank':>7} {'regret':>9} "
          f"{'%opt':>7} {'beat pl':>8} {'=player':>9}")
    print("  " + "-" * 72)
    run("RANDOM", rand_pick, draws)
    run("always SHOOT", lambda g, e, d: "SHOOT")
    run("imitate the player", lambda g, e, d: g["human_letter"])
    run("no answer", lambda g, e, d: None)
    # The oracle picks a highest-EV option (the options-rule optimum), NOT the annotated a* ---
    # under the options rule those differ on some events, and the oracle must be the thing the
    # scorer calls optimal, or the sanity check below would fire on a correct scorer.
    oracle = run("ORACLE (max-EV)", lambda g, evs, d: max(evs, key=evs.get))

    ok = all(r["correct"] and r["regret"] == 0 and r["rank"] == 1
             for r in oracle["rows"])
    print(f"\n  oracle exactly perfect on every event: {ok}"
          + ("" if ok else "   <-- SCORER IS BROKEN"))

    # The imitation signal, per stratum.
    print(f"\n  imitator, per stratum   (this is the whole experiment)")
    imit = [score(gt[u]["human_letter"], gt[u], all_evs[u], e) for u, e in ev_of.items()]
    for s in ("low_vaep", "medium_vaep", "high_vaep"):
        rs = [r for r in imit if r["stratum"] == s]
        if rs:
            a = sum(r["correct"] for r in rs)
            print(f"    {s:<13} {a:>3}/{len(rs):<4} ({a / len(rs):>4.0%})")
    print("    ^ a model that matches this shape is imitating, not evaluating.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gemini-3.5-flash")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--game", default="")
    ap.add_argument("--tag", default="bench")
    ap.add_argument("--prompt", choices=["table", "map"], default="map",
                    help="prompt template. 'map' (default) is what every committed run uses: "
                         "no coordinate table, the legal teammate letters inline, attack "
                         "direction read off the map arrow. 'table' is the original men's "
                         "variant (a coordinate roster table and the ball-carrier's (x, y)), "
                         "kept as an option but no longer used by any committed run. "
                         "Independent of --risk-bias.")
    ap.add_argument("--labeled", action="store_true",
                    help="labeled-frame control (paper Appendix E): replace the anonymised map "
                         "with the real broadcast frame, every player tagged by a letter and the "
                         "ball-carrier dotted. Committed as labeled_<model>_0.55s. Needs the "
                         "broadcast media tree (SPORTD_MEDIA); NOT reproducible from the HF release.")
    ap.add_argument("--risk-bias", choices=["neutral", "seek", "avoid"], default="neutral",
                    help="swap the single deliberation sentence to steer toward attacking "
                         "upside (seek) or possession retention (avoid); reproduces the "
                         "risk-steering result. Output lands in a _seek / _avoid dir. The "
                         "committed risk arms used --prompt map --risk-bias seek/avoid.")
    ap.add_argument("--interval", type=float, default=INTERVAL,
                    help="seconds of REAL match time between frames (default 0.5). Drives "
                         "both paths: still-frame models get a frame every INTERVAL "
                         "seconds, and the clip is slowed by 1/INTERVAL so Gemini's fixed "
                         "1 FPS sampling lands on the same grid.")
    ap.add_argument("--frames-only", action="store_true",
                    help="give EVERY model the same sampled frames, never the video. Only "
                         "Gemini takes video natively, so a default multi-model run is NOT "
                         "like-for-like. Use this for a fair head-to-head; the gap between "
                         "the two runs is what native video is actually worth.")
    ap.add_argument("--workers", type=int, default=8,
                    help="events in flight at once. You have multiple API keys per vendor "
                         "and requests round-robin across them, so this is what they are "
                         "for. Serial was ~3h for Grok; 8 workers is ~20min.")
    ap.add_argument("--baselines", action="store_true",
                    help="score the reference strategies (random / always-SHOOT / imitator "
                         "/ oracle) and exit. No API key needed.")
    args = ap.parse_args()

    load_dotenv()
    gt, all_evs = load_key()
    # Only events that have a clip, a final frame, AND an answer key.
    events = [e for e in load_events(args.game or None) if e.uid in gt]
    if args.limit:
        events = events[: args.limit]
    if not events:
        sys.exit("no events with clip + frame + answer key")

    labeled_map = labeled_manifest(events) if args.labeled else {}
    if args.labeled:
        events = [e for e in events if e.uid in labeled_map]
        if not events:
            sys.exit("--labeled: no answer-keyed events have a labeled_image (set SPORTD_MEDIA)")
        print(f"--labeled: {len(events)} answer-keyed events have a labeled_image\n")

    if args.baselines:
        baselines(gt, all_evs, events)
        return

    # Drop events whose media Google Drive will not hand over.
    #
    # `annotation_videos` is a symlink into Google Drive FileStream, which is a VIRTUAL
    # filesystem: a file can list with a real size in `ls` and still have no bytes on disk.
    # Reading one Drive cannot fetch raises TimeoutError [Errno 60] after ~0.5s. 58 of the
    # 287 freeze-frames are in that state. We probe them here, ONCE, up front - rather than
    # discovering it inside ffmpeg (which would sys.exit the whole run) or, as before,
    # inside ask()'s retry loop (which logged it as a vendor API timeout and blamed the
    # model). A blocked event is a data problem; it should never look like a bad answer.
    def readable(p) -> bool:
        try:
            with open(p, "rb") as fh:
                fh.read(1)
            return True
        except OSError:
            return False

    _probe = ((lambda e: readable(e.clip) and readable(labeled_map[e.uid])) if args.labeled
              else (lambda e: readable(e.frame) and readable(e.clip)))
    with ThreadPoolExecutor(max_workers=16) as probe_pool:
        okmask = list(probe_pool.map(_probe, events))
    blocked = [e for e, ok in zip(events, okmask) if not ok]
    events = [e for e, ok in zip(events, okmask) if ok]
    if blocked:
        games = collections.Counter(e.game for e in blocked)
        print(f"!! {len(blocked)} events SKIPPED - Google Drive will not serve their media "
              f"(not a model failure):")
        print(f"     by game: {dict(games.most_common())}")
        print(f"     fix: Drive app -> right-click the folder -> 'Available offline', "
              f"then re-run to backfill.\n")
    if not events:
        sys.exit("no events with readable media")

    model = Model(args.model, send_video=not args.frames_only)
    how = (f"video (slowed {1 / args.interval:g}x -> a frame every {args.interval:g}s)"
           if model.send_video
           else f"frames every {args.interval:g}s")
    how += (" + labeled frame" if args.labeled else " + final frame + map")
    print(f"{len(events)} events   {args.model}  [{model.provider}, "
          f"{model.n_keys} key{'s' if model.n_keys > 1 else ''}]   inputs: {how}\n")
    # ONE STABLE FOLDER per (tag, model, interval, mode) - deliberately NOT timestamped.
    #
    # A timestamped folder means every re-run starts from zero and re-pays for events it
    # already answered, and a killed run orphans its work in a dead directory. With a
    # stable name, a re-run RESUMES: any event whose events/<uid>.json already exists is
    # loaded from disk instead of being sent to the API again. Deleting the folder is how
    # you force a clean re-run.
    stamp = time.strftime("%Y%m%d-%H%M%S")
    slug = args.model.replace("/", "_")
    outdir = RESULTS / (f"{args.tag}_{slug}_{args.interval:g}s"
                        f"{'_framesonly' if args.frames_only else ''}"
                        f"{'' if args.risk_bias == 'neutral' else '_' + args.risk_bias}")
    (outdir / "events").mkdir(parents=True, exist_ok=True)

    # The output dir name carries tag, model, interval, frames-only and risk-bias, but NOT the
    # prompt template (--prompt) or the labeled-frame flag (--labeled). So a re-run that changes
    # only the prompt would land in the same dir; guard against silently reusing a cached answer
    # that was produced under a DIFFERENT prompt by checking the stored prompt's fingerprint.
    def _prompt_mode(p: str) -> str:
        # Mutually exclusive, order matters: the labeled prompt also contains "you can pass to
        # are:" (so map's inline-letters marker is NOT enough on its own), and the table prompt
        # also contains the PLAYER MAP section (so it must be caught by its table marker first).
        if "LABELED FRAME" in p:      return "labeled"   # labeled-frame control (App. E)
        if "105 x 68 pitch" in p:     return "table"     # coordinate roster table
        if "PLAYER MAP" in p:         return "map"       # anon map, letters inline
        return "?"

    def prompt_ok(rec) -> bool:
        p = rec.get("prompt", "")
        want = "labeled" if args.labeled else args.prompt   # "labeled" | "table" | "map"
        # Both the template and the deliberation arm (seek/avoid/neutral) must match, or the
        # cached answer was produced under a different prompt and must not be reused.
        return _prompt_mode(p) == want and (delib(args.risk_bias) in p)

    def cached(e):
        """A finished, non-errored answer for this event, if we already paid for one --- and
        only if it was produced under the SAME prompt/config as this run."""
        p = outdir / "events" / f"{safe(e.uid)}.json"
        if not p.exists():
            return None
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        if rec.get("errored") or rec.get("model") != args.model:
            return None          # retry API failures; never reuse another model's answer
        if not prompt_ok(rec):
            return None          # answer was produced under a different prompt/config -> re-run
        return rec

    done_already = {e.uid for e in events if cached(e)}
    todo = [e for e in events if e.uid not in done_already]
    if done_already:
        print(f"resuming: {len(done_already)} already answered, {len(todo)} to go")
    print(f"-> {outdir.relative_to(HERE)}\n")

    def one(e):
        """Prepare inputs, ask the model, score. Pure - safe to run in a thread pool."""
        g = gt[e.uid]
        evs = all_evs[e.uid]
        # Only offer letters that actually have a value. The upstream map letters every
        # teammate, but the option set drops the goalkeeper and anyone within 2m of the
        # ball - so ~1% of letters are unscoreable. Offering them would let the model be
        # marked "invalid" for a choice we showed it.
        legal = {a for a in evs if a != "SHOOT"}

        # The ANONYMISED map, never the upstream player_map.png.
        #
        # The upstream map is an ANNOTATOR stimulus and its title reads
        # "Enzo Fernandez (Argentina) 24:35" - player name, country, match minute. Feeding
        # that to a VLM hands it the fixture and the moment, which is far more than the
        # broadcast scoreboard we already mask out of the video (anonymize_maps.py says so
        # in its own docstring). Name + minute is exactly what a model needs to RECALL what
        # the player actually did, which makes memorisation and imitation indistinguishable
        # - and imitation is the thing this benchmark exists to measure.
        #
        # Same geometry, same blue/red palette, same letters, same star; no identifying text.
        if args.labeled:
            # Appendix E: the real broadcast frame with lettered player tags and the ball-carrier
            # dotted, in place of the anonymised map. No anon map, no masked freeze-frame.
            frame = clean_map = labeled_map[e.uid]          # for the on-disk record
        else:
            clean_map = PREPPED / f"{e.uid}_anon_map.png"
            if not clean_map.exists():
                sys.exit(f"{e.uid}: missing anonymised map - run: python anonymize_maps.py")
            # The HUD-masked LOCAL freeze-frame. NEVER e.frame: that is a path into the Google
            # Drive symlink AND it has the scoreboard burned in. See prep_frame().
            frame = prep_frame(e.frame, PREPPED / f"{safe(e.uid)}_masked.png")
        if model.send_video:
            video = prep_clip(e.clip, PREPPED / f"{safe(e.uid)}_{args.interval:g}s_masked.mp4",
                              args.interval)
            frames = []
        else:
            video = None
            frames = sample_frames(e.clip, PREPPED / "frames" / safe(e.uid), args.interval)

        clip_desc = (CLIP_VIDEO.format(interval=args.interval) if model.send_video
                     else CLIP_FRAMES.format(n=len(frames), interval=args.interval))
        # Template (--prompt) and deliberation (--risk-bias) are independent axes. The men's main
        # runs used table+neutral; the women's runs used map+neutral; the risk arms used map+seek /
        # map+avoid. --labeled swaps in the labeled-frame template (Appendix E). Each committed run
        # is reproduced by the right flags.
        if args.labeled:
            text = LABELED_PROMPT.format(clip_desc=clip_desc,
                                         teammates=", ".join(sorted(legal)),
                                         deliberation=delib(args.risk_bias))
            images = [*frames, frame]               # run-up, then the labeled frame
        elif args.prompt == "table":
            # Coordinate table + (x, y); attack given as an x-line.
            attack = ("They attack LEFT to RIGHT: the goal they shoot at is x = 105."
                      if g["attack_dir"] == "left_to_right" else
                      "They attack RIGHT to LEFT: the goal they shoot at is x = 0.")
            text = PROMPT.format(
                clip_desc=clip_desc, table=e.roster_text(legal),
                actor_x=g["actor_x"], actor_y=g["actor_y"], attack=attack,
                deliberation=delib(args.risk_bias))
            images = [*frames, frame, clean_map]    # run-up, decision point, then the map
        else:
            # No table, teammate letters inline, attack given from the map arrow.
            attack = ("They are attacking LEFT to RIGHT (the arrow on the map points the way)."
                      if g["attack_dir"] == "left_to_right" else
                      "They are attacking RIGHT to LEFT (the arrow on the map points the way).")
            text = MAP_PROMPT.format(
                clip_desc=clip_desc, teammates=", ".join(sorted(legal)), attack=attack,
                deliberation=delib(args.risk_bias))
            images = [*frames, frame, clean_map]    # run-up, decision point, then the map
        reply = model.ask(text, images, video)
        errored = reply is None                    # API failure, NOT a bad answer
        row = score(parse_answer(reply or ""), g, evs, e)
        row["errored"] = errored

        # One JSON per event, written as it lands: the full record, so a crashed run still
        # leaves everything it managed to do, and any number can be recomputed by hand.
        rec = {**row,
               "model": args.model, "interval": args.interval,
               "inputs": {"video": str(video) if video else None,
                          "frames": [str(p) for p in frames],
                          "final_frame": str(frame), "player_map": str(clean_map)},
               "options": evs, "prompt": text, "reply": reply}
        (outdir / "events" / f"{safe(e.uid)}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return row, rec

    log = []
    t0 = time.time()
    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            # pool.map keeps input order in the output while running args.workers at once.
            for i, (row, rec) in enumerate(pool.map(one, todo), 1):
                log.append(rec)
                mark = "!!" if row.get("errored") else ("OK" if row["correct"] else "  ")
                eta = (time.time() - t0) / i * (len(todo) - i)
                print(f"[{i:>3}/{len(todo)}] {mark} {row['uid']:<46} "
                      f"model={str(row['answer']):<6} a*={row['astar']:<6} "
                      f"human={row['human']:<6} rank={row['rank']}/{row['n_options']}  "
                      f"regret={row['regret']}  (player {row['human_regret']:+.4f})"
                      f"   eta {eta / 60:.0f}m")

    # Rebuild the full set from disk, so a resumed run reports on ALL events - the ones we
    # just answered and the ones a previous run already paid for.
    log = []
    for e in events:
        p = outdir / "events" / f"{safe(e.uid)}.json"
        if not p.exists():
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        # RE-SCORE the stored answer under the current scorer and released key (no API call).
        # A cached event's JSON carries whatever scores were written when it ran, possibly under
        # an older scoring rule; without this, a resumed run would rebuild the summary from those
        # stale scores and silently revert the corrected numbers. The reply/prompt/inputs are the
        # only things we cannot recompute, so those are kept as-is.
        if not rec.get("errored") and e.uid in all_evs:
            rec.update(score(rec.get("answer"), gt[e.uid], all_evs[e.uid], e))
        log.append(rec)
    drop = {"model", "interval", "inputs", "options", "prompt", "reply"}
    rows = [{k: v for k, v in r.items() if k not in drop} for r in log]
    if not rows:
        sys.exit("nothing answered")

    summarise(rows)
    errored = [r for r in rows if r.get("errored")]
    rows_ok = [r for r in rows if not r.get("errored")]

    # results.csv  - one row per event, the numbers
    with (outdir / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # results.jsonl - same, plus the option table, the prompt and the model's reasoning
    (outdir / "results.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in log), encoding="utf-8")

    # summary.json - the aggregate, machine-readable, with the baselines beside it so the
    # headline number can never be read without its bar.
    n = len(rows_ok)
    m = lambda k: sum(r[k] for r in rows_ok) / n
    summary = {
        "model": args.model, "provider": model.provider,
        "interval_s": args.interval, "frames_only": args.frames_only,
        "n_events": n, "n_errored": len(errored),
        "n_games": len({r["game"] for r in rows_ok}),
        "run": stamp, "minutes": round((time.time() - t0) / 60, 1),
        "model_scores": {
            "accuracy": round(m("correct"), 4),
            "skill": round(m("skill"), 4),
            "mean_rank": round(m("rank"), 3),
            "pct_of_optimal": round(m("pct_of_optimal"), 4),
            "mean_regret": round(m("regret"), 5),
            "top1": round(sum(r["rank"] <= 1 for r in rows_ok) / n, 4),
            "top2": round(sum(r["rank"] <= 2 for r in rows_ok) / n, 4),
            "top3": round(sum(r["rank"] <= 3 for r in rows_ok) / n, 4),
            "shoot_rate": round(sum(r["answer"] == "SHOOT" for r in rows_ok) / n, 4),
            "invalid": sum(not r["valid"] for r in rows_ok),
            "beat_player": round(m("beat_player"), 4),
            "matched_human": round(m("matched_human"), 4),
        },
        "baselines": {
            "always_shoot_accuracy": round(
                sum(r["shoot_correct"] for r in rows_ok) / n, 4),
            "imitator_accuracy": round(
                sum(r["human_correct"] for r in rows_ok) / n, 4),
            "player_mean_regret": round(m("human_regret"), 5),
        },
        "per_stratum": {
            s: {"n": len(rs),
                "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
                "skill": round(sum(r["skill"] for r in rs) / len(rs), 4),
                "agrees_with_player": round(
                    sum(r["matched_human"] for r in rs) / len(rs), 4)}
            for s in ("low_vaep", "medium_vaep", "high_vaep")
            if (rs := [r for r in rows_ok if r["stratum"] == s])
        },
        "coinflips": sum(r["coinflip"] for r in rows_ok),
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n  {outdir.relative_to(HERE)}/")
    print(f"    summary.json     the aggregate + baselines")
    print(f"    results.csv      one row per event")
    print(f"    results.jsonl    + option table, prompt, full reasoning")
    print(f"    events/*.json    {len(rows)} per-event records")


if __name__ == "__main__":
    main()
