"""Prepare clips + freeze-frames for the model.

Two transformations, both of which matter for eval validity:

1. Retime. Gemini samples video at a fixed 1 FPS, so a 5s clip would be seen
   as ~5 frames of a fast-action play. Slowing the clip by SLOWDOWN makes 1 FPS
   sampling land ~SLOWDOWN x more frames on the same action.

2. Mask the broadcast HUD. The frames carry "FIFA WORLD CUP 2022 - SEMIFINAL /
   ARG 0-0 CRO / 24:33" burned in. This is one of the most-watched matches ever
   played, so a model that recognises the fixture can recall what happened next
   instead of reasoning about it. We black out the top strip, which holds the
   scoreboard and competition logo and sits above the grass in every clip.

Run with --preview first and LOOK at the output: confirm the mask covers the
scoreboard and does not eat any pitch.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from dataset import load_events

OUT = Path(__file__).resolve().parent / "prepped"
SLOWDOWN = 4.0   # 5s clip -> 20s -> ~20 frames at Gemini's 1 FPS
HUD_FRAC = 0.20  # black out the top 20% of the frame


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"ffmpeg failed:\n{' '.join(cmd)}\n{proc.stderr[-2000:]}")


def prep_clip(src: Path, dst: Path, slowdown: float, hud: float) -> None:
    vf = f"drawbox=x=0:y=0:w=iw:h=ih*{hud}:color=black:t=fill,setpts={slowdown}*PTS"
    _run([
        "ffmpeg", "-y", "-i", str(src),
        "-vf", vf, "-an",
        "-c:v", "libx264", "-preset", "veery" if False else "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        str(dst),
    ])


def prep_frame(src: Path, dst: Path, hud: float) -> None:
    _run([
        "ffmpeg", "-y", "-i", str(src),
        "-vf", f"drawbox=x=0:y=0:w=iw:h=ih*{hud}:color=black:t=fill",
        str(dst),
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slowdown", type=float, default=SLOWDOWN)
    ap.add_argument("--hud", type=float, default=HUD_FRAC,
                    help="fraction of frame height to black out (0 = no mask)")
    ap.add_argument("--preview", action="store_true",
                    help="only render one masked freeze-frame per bucket, for eyeballing")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    events = load_events()

    if args.preview:
        seen = set()
        for e in events:
            if e.stratum in seen:
                continue
            seen.add(e.stratum)
            dst = OUT / f"PREVIEW_{e.stratum}_{e.uid}.png"
            prep_frame(e.frame, dst, args.hud)
            print(f"preview -> {dst}")
        return

    for i, e in enumerate(events, 1):
        clip_out = OUT / f"{e.uid}.mp4"
        frame_out = OUT / f"{e.uid}.png"
        prep_clip(e.clip, clip_out, args.slowdown, args.hud)
        prep_frame(e.frame, frame_out, args.hud)
        mb = clip_out.stat().st_size / 1e6
        print(f"[{i:>3}/{len(events)}] {e.uid:<52} {mb:>5.1f} MB")

    print(f"\nwrote {2 * len(events)} files to {OUT}")


if __name__ == "__main__":
    main()
