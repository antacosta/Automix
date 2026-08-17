#!/usr/bin/env python3
"""Render a bar range with a click on every beat: accent on downbeats,
quieter on the rest of the beats.

    python click.py <path> --start-bar 32 --bars 8

This is the acceptance test for the beat grid: if the click sits beside the
kick rather than on it, every timing decision downstream inherits that
error, and it is far easier to hear here than in a finished mix.

allin1 ships its own sonification (metronome overlaid on the source, plus
segment-boundary risers), reachable as `allin1.analyze(..., sonify=True)`.
It was not reused here: its accent/beat distinction is coded by frequency
rather than loudness, it always adds boundary risers unrelated to a grid
check, and pulling it in would make this quick check depend on allin1's
Demucs/torch pipeline instead of just the sidecar. If that tradeoff is
wrong, this note is the place to revisit it.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import audio_io
import config

ACCENT_FREQ = 1800.0
BEAT_FREQ = 3000.0
ACCENT_GAIN = 0.9
BEAT_GAIN = 0.5
CLICK_DURATION = 0.08
DOWNBEAT_TOLERANCE_SEC = 0.03


def synth_click(freq, gain, duration=CLICK_DURATION, sr=audio_io.SAMPLE_RATE):
    n = int(sr * duration)
    t = np.arange(n) / sr
    envelope = np.exp(-t / (duration / 6))
    return (gain * envelope * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def load_sidecar_for(path):
    samples, pcm_sha256 = audio_io.decode(path)
    sidecar_path = Path(config.CACHE_DIR) / f"{pcm_sha256}.json"
    if not sidecar_path.exists():
        print(
            f"no sidecar for {path} (looked for {sidecar_path}); run analyze.py first",
            file=sys.stderr,
        )
        sys.exit(1)
    return samples, json.loads(sidecar_path.read_text())


def render_click(samples, sidecar, start_bar, num_bars):
    bars = sidecar["bars"]
    if start_bar < 0 or start_bar >= len(bars):
        raise ValueError(f"start-bar {start_bar} out of range (track has {len(bars)} bars)")
    end_bar = start_bar + num_bars
    if end_bar > len(bars):
        raise ValueError(f"bars {start_bar}-{end_bar} exceeds track length ({len(bars)} bars)")

    start_sample = bars[start_bar]["start_sample"]
    end_sample = bars[end_bar]["start_sample"] if end_bar < len(bars) else len(samples)
    clip = samples[start_sample:end_sample].copy()

    downbeats = np.asarray(sidecar["downbeats"], dtype=float)
    click_track = np.zeros(len(clip), dtype=np.float32)
    for beat_sec in sidecar["beats"]:
        beat_sample = audio_io.sec_to_sample(beat_sec)
        if not (start_sample <= beat_sample < end_sample):
            continue
        is_downbeat = bool(np.any(np.abs(downbeats - beat_sec) <= DOWNBEAT_TOLERANCE_SEC))
        click = synth_click(
            ACCENT_FREQ if is_downbeat else BEAT_FREQ,
            ACCENT_GAIN if is_downbeat else BEAT_GAIN,
        )
        local = beat_sample - start_sample
        stop = min(local + len(click), len(click_track))
        click_track[local:stop] += click[: stop - local]

    mixed = clip
    mixed[:, 0] += click_track
    mixed[:, 1] += click_track
    peak = float(np.abs(mixed).max())
    if peak > 1.0:
        mixed /= peak
    return mixed


def trim(samples, sidecar, start_bar, num_bars):
    """The bar range with no click, for comparing against render_click's
    output side by side."""
    bars = sidecar["bars"]
    if start_bar < 0 or start_bar >= len(bars):
        raise ValueError(f"start-bar {start_bar} out of range (track has {len(bars)} bars)")
    end_bar = start_bar + num_bars
    if end_bar > len(bars):
        raise ValueError(f"bars {start_bar}-{end_bar} exceeds track length ({len(bars)} bars)")
    start_sample = bars[start_bar]["start_sample"]
    end_sample = bars[end_bar]["start_sample"] if end_bar < len(bars) else len(samples)
    return samples[start_sample:end_sample]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path")
    parser.add_argument("--start-bar", type=int, required=True)
    parser.add_argument("--bars", type=int, required=True)
    parser.add_argument("--plain", action="store_true", help="trim the bar range with no click, for comparison")
    args = parser.parse_args()

    samples, sidecar = load_sidecar_for(args.path)
    try:
        if args.plain:
            audio = trim(samples, sidecar, args.start_bar, args.bars)
            prefix = "plain"
        else:
            audio = render_click(samples, sidecar, args.start_bar, args.bars)
            prefix = "click"
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(config.OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{prefix}-{sidecar['pcm_sha256'][:12]}-b{args.start_bar}-{args.bars}.wav"
    audio_io.write_wav(out_path, audio)
    print(out_path)


if __name__ == "__main__":
    main()
