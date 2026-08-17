#!/usr/bin/env python3
"""Analyze audio into a reusable JSON sidecar.

    python analyze.py <path>            # a file or a directory
    python analyze.py <path> --force    # re-analyze even if cached

Writes cache/<pcm_sha256>.json. When the sidecar already exists and --force
is absent, returns immediately without decoding.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

import audio_io
import config

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".aiff", ".aif"}

# Camelot wheel: pitch class -> code, one table per mode.
_PITCH_CLASS = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}
_MAJOR_CAMELOT = ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"]
_MINOR_CAMELOT = ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"]


def camelot_from_key(tonic, scale):
    pc = _PITCH_CLASS.get(tonic)
    if pc is None:
        return None
    table = _MAJOR_CAMELOT if scale == "major" else _MINOR_CAMELOT
    return table[pc]


def validate(bpm, beats, downbeats, beats_per_bar=4):
    """Sanity-check a beat grid before it's trusted downstream. Returns a
    list of problem descriptions; empty means the grid passed."""
    problems = []
    beats = np.asarray(beats, dtype=float)
    downbeats = np.asarray(downbeats, dtype=float)

    if len(beats) < 2:
        problems.append("fewer than 2 beats detected")
        return problems

    intervals = np.diff(beats)
    expected = 60.0 / bpm
    median_interval = float(np.median(intervals))
    if abs(median_interval - expected) > 0.01 * expected:
        problems.append(
            f"median beat interval {median_interval:.4f}s is more than 1% off "
            f"60/bpm ({expected:.4f}s)"
        )

    mean_interval = float(np.mean(intervals))
    cv = float(np.std(intervals) / mean_interval) if mean_interval else float("inf")
    if cv >= 0.05:
        problems.append(f"beat interval coefficient of variation {cv:.3f} is >= 0.05")

    if abs(len(beats) - len(downbeats) * beats_per_bar) > 4:
        problems.append(
            f"{len(beats)} beats is not within 4 of {len(downbeats)} downbeats * "
            f"{beats_per_bar} beats/bar ({len(downbeats) * beats_per_bar})"
        )

    for db in downbeats:
        if not np.any(np.abs(beats - db) <= 0.010):
            problems.append(f"downbeat at {db:.3f}s has no matching beat within 10ms")
            break

    if len(downbeats) < 8:
        problems.append(f"only {len(downbeats)} bars detected, need at least 8")

    return problems


def assign_segments(downbeats, segments):
    """Map allin1's second-based segments onto bar indices, contiguous and
    inclusive: {"start_bar": 0, "end_bar": 15, "label": "intro"}."""
    downbeats_arr = np.asarray(downbeats, dtype=float)
    total_bars = len(downbeats)
    starts = [int(np.argmin(np.abs(downbeats_arr - seg.start))) for seg in segments]

    out = []
    for i, seg in enumerate(segments):
        start_bar = starts[i]
        end_bar = starts[i + 1] - 1 if i + 1 < len(segments) else total_bars - 1
        if end_bar < start_bar:
            end_bar = start_bar
        out.append({"start_bar": start_bar, "end_bar": end_bar, "label": seg.label})
    return out


def _segment_label_for_bar(segments, bar_index):
    for seg in segments:
        if seg["start_bar"] <= bar_index <= seg["end_bar"]:
            return seg["label"]
    return None


def _bar_lufs(mono_bar_samples, meter):
    if len(mono_bar_samples) < meter.block_size * meter.rate:
        return None
    try:
        loudness = meter.integrated_loudness(mono_bar_samples)
    except Exception:
        return None
    if loudness == float("-inf") or np.isnan(loudness):
        return None
    return round(float(loudness), 2)


def build_bars(downbeats, segments, samples, vocal_samples, meter):
    n = len(samples)
    bars = []
    for i, start_sec in enumerate(downbeats):
        start_sample = min(audio_io.sec_to_sample(start_sec), n)
        if i + 1 < len(downbeats):
            end_sample = min(audio_io.sec_to_sample(downbeats[i + 1]), n)
        else:
            end_sample = n

        bar_audio = samples[start_sample:end_sample]
        mono = bar_audio.mean(axis=1) if len(bar_audio) else bar_audio
        lufs = _bar_lufs(mono, meter)

        vocal_rms = None
        if vocal_samples is not None:
            v_end = min(end_sample, len(vocal_samples))
            v_start = min(start_sample, v_end)
            vocal_slice = vocal_samples[v_start:v_end]
            if len(vocal_slice):
                vocal_rms = round(float(np.sqrt(np.mean(vocal_slice.astype(np.float64) ** 2))), 6)
            else:
                vocal_rms = 0.0

        bars.append({
            "index": i,
            "start_sec": round(float(start_sec), 6),
            "start_sample": start_sample,
            "segment": _segment_label_for_bar(segments, i),
            "features": {"lufs": lufs, "vocal_rms": vocal_rms},
        })
    return bars


def _read_tags(path):
    proc = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    title, artist = None, None
    if proc.returncode == 0:
        try:
            data = json.loads(proc.stdout)
            tags = {k.lower(): v for k, v in data.get("format", {}).get("tags", {}).items()}
            title = tags.get("title")
            artist = tags.get("artist")
        except json.JSONDecodeError:
            pass
    return title or Path(path).stem, artist or ""


def _pkg_version(name):
    try:
        import importlib.metadata
        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def find_existing_sidecar(source_path):
    """Scan cached sidecars for one whose source_path matches, so a cache
    hit can be reported without decoding audio."""
    cache_dir = Path(config.CACHE_DIR)
    if not cache_dir.exists():
        return None
    source_path = str(Path(source_path).resolve())
    for sidecar_path in cache_dir.glob("*.json"):
        try:
            data = json.loads(sidecar_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("source_path") == source_path:
            return sidecar_path
    return None


def analyze_one(path, force=False):
    """Run the full pipeline for one file. Returns (status, name, detail)
    where status is "ok", "cached", or "failed"."""
    path = Path(path).resolve()
    name = path.name

    if not force:
        existing = find_existing_sidecar(path)
        if existing is not None:
            return ("cached", name, None)

    try:
        samples, pcm_sha256 = audio_io.decode(path)
    except RuntimeError as e:
        return ("failed", name, str(e))

    sidecar_path = Path(config.CACHE_DIR) / f"{pcm_sha256}.json"
    if sidecar_path.exists() and not force:
        return ("cached", name, None)

    staging_dir = Path(config.CACHE_DIR) / ".staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    wav_path = staging_dir / f"{pcm_sha256}.wav"
    demix_dir = Path(config.CACHE_DIR) / ".demix"
    demix_track_dir = demix_dir / "htdemucs" / wav_path.stem

    try:
        audio_io.write_wav(wav_path, samples)

        import allin1
        import essentia
        import essentia.standard as es

        result = allin1.analyze(wav_path, demix_dir=demix_dir, keep_byproducts=True)

        bpm = float(result.bpm)
        beats = list(result.beats)
        downbeats = list(result.downbeats)

        problems = validate(bpm, beats, downbeats)
        if problems:
            return ("failed", name, "; ".join(problems))

        segments = assign_segments(downbeats, result.segments)

        mono = samples.mean(axis=1).astype(np.float32)
        tonic, scale, strength = es.KeyExtractor()(mono)
        camelot = camelot_from_key(tonic, scale)

        vocals_path = demix_track_dir / "vocals.wav"
        vocal_samples = None
        if vocals_path.exists():
            vocal_samples, _ = sf.read(str(vocals_path), dtype="float32", always_2d=True)

        meter = pyln.Meter(audio_io.SAMPLE_RATE)
        bars = build_bars(downbeats, segments, samples, vocal_samples, meter)

        title, artist = _read_tags(path)

        sidecar = {
            "schema_version": 1,
            "extractors": {
                "structure": f"allin1-{_pkg_version('allin1')}",
                "key": f"essentia-{getattr(essentia, '__version__', _pkg_version('essentia-tensorflow'))}",
                "stems": "htdemucs",
            },
            "source_path": str(path),
            "pcm_sha256": pcm_sha256,
            "title": title,
            "artist": artist,
            "duration_sec": round(len(samples) / audio_io.SAMPLE_RATE, 3),
            "sample_rate": audio_io.SAMPLE_RATE,
            "bpm": bpm,
            "beats_per_bar": 4,
            "beats": [round(b, 6) for b in beats],
            "downbeats": [round(b, 6) for b in downbeats],
            "segments": segments,
            "key": {
                "tonic": tonic,
                "scale": scale,
                "camelot": camelot,
                "strength": round(float(strength), 4),
            },
            "bars": bars,
        }

        Path(config.CACHE_DIR).mkdir(parents=True, exist_ok=True)
        sidecar_path.write_text(json.dumps(sidecar, indent=2))
        return ("ok", name, None)
    except Exception as e:
        return ("failed", name, str(e))
    finally:
        wav_path.unlink(missing_ok=True)
        shutil.rmtree(demix_track_dir, ignore_errors=True)


def _iter_audio_files(path):
    path = Path(path)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix.lower() in AUDIO_EXTENSIONS)
    raise FileNotFoundError(path)


def main():
    parser = argparse.ArgumentParser(description="Analyze audio into a reusable JSON sidecar.")
    parser.add_argument("path", help="an audio file or a directory of audio files")
    parser.add_argument("--force", action="store_true", help="re-analyze even if cached")
    args = parser.parse_args()

    try:
        files = _iter_audio_files(args.path)
    except FileNotFoundError:
        print(f"error: {args.path} does not exist", file=sys.stderr)
        sys.exit(1)

    if not files:
        print(f"no audio files found under {args.path}", file=sys.stderr)
        sys.exit(1)

    if len(files) == 1:
        status, name, detail = analyze_one(files[0], force=args.force)
        print(f"{status}: {name}")
        if detail:
            print(f"  {detail}")
        sys.exit(1 if status == "failed" else 0)

    results = []
    max_workers = min(4, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(analyze_one, f, args.force): f for f in files}
        done = 0
        for future in as_completed(futures):
            status, name, detail = future.result()
            done += 1
            print(f"[{done}/{len(files)}] {status}: {name}")
            if detail:
                print(f"    {detail}")
            results.append((status, name, detail))

    ok = [r for r in results if r[0] == "ok"]
    cached = [r for r in results if r[0] == "cached"]
    failed = [r for r in results if r[0] == "failed"]
    print()
    print(f"summary: {len(ok)} analyzed, {len(cached)} already cached, {len(failed)} need a look")
    for status, name, detail in failed:
        print(f"  FAILED {name}: {detail}")


if __name__ == "__main__":
    main()
