#!/usr/bin/env python3
"""Render a transition between two tracks.

    # picks bars and technique from the sidecars
    python transition.py --a trackA.mp3 --b trackB.mp3

    # renders every real technique for the pair
    python transition.py --a trackA.mp3 --b trackB.mp3 --preview

    # explicit
    python transition.py \
      --a trackA.mp3 --a-exit-bar 96 \
      --b trackB.mp3 --b-entry-bar 16 \
      --technique bass_swap --bars 32

Renders 8 bars of A, the transition, then 8 bars of B, to
out/<render_id>.wav alongside out/<render_id>.json recording the parameters
that produced it. Identical parameters produce an identical render_id.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import lfilter, lfilter_zi

import audio_io
import config

CONTEXT_BARS = 8
SR = audio_io.SAMPLE_RATE

# ---------------------------------------------------------------------------
# Shared components: filter automation, delay throw, gain staging.
# ---------------------------------------------------------------------------


def _clamp_hz(hz):
    return min(max(hz, 20.0), SR * 0.45)


def _hpf_coeffs(f0, q):
    f0 = _clamp_hz(f0)
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    cosw0 = np.cos(w0)
    b = np.array([(1 + cosw0) / 2, -(1 + cosw0), (1 + cosw0) / 2])
    a = np.array([1 + alpha, -2 * cosw0, 1 - alpha])
    return b / a[0], a / a[0]


def _lpf_coeffs(f0, q):
    f0 = _clamp_hz(f0)
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    cosw0 = np.cos(w0)
    b = np.array([(1 - cosw0) / 2, 1 - cosw0, (1 - cosw0) / 2])
    a = np.array([1 + alpha, -2 * cosw0, 1 - alpha])
    return b / a[0], a / a[0]


def _peaking_coeffs(f0, q, gain_db):
    f0 = _clamp_hz(f0)
    amp = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / SR
    alpha = np.sin(w0) / (2 * q)
    cosw0 = np.cos(w0)
    b = np.array([1 + alpha * amp, -2 * cosw0, 1 - alpha * amp])
    a = np.array([1 + alpha / amp, -2 * cosw0, 1 - alpha / amp])
    return b / a[0], a / a[0]


def filter_sweep(x, kind, start_hz, end_hz, q=0.707, block_size=64):
    """Biquad HPF/LPF with cutoff swept in log-frequency space. Coefficients
    are recomputed every `block_size` samples (fine enough to sound
    continuous, coarse enough to stay numerically stable) with filter state
    carried across blocks."""
    n = len(x)
    if n == 0:
        return x.copy()
    channels = x.shape[1]
    cutoffs = np.geomspace(max(start_hz, 1.0), max(end_hz, 1.0), n)
    design = _hpf_coeffs if kind == "hpf" else _lpf_coeffs

    out = np.empty_like(x)
    zi_state = [None] * channels
    pos = 0
    while pos < n:
        stop = min(pos + block_size, n)
        b, a = design(float(cutoffs[pos]), q)
        for c in range(channels):
            if zi_state[c] is None:
                zi_state[c] = lfilter_zi(b, a) * x[pos, c]
            out[pos:stop, c], zi_state[c] = lfilter(b, a, x[pos:stop, c], zi=zi_state[c])
        pos = stop
    return out


def peaking_filter(x, freq_hz, q, gain_db):
    if len(x) == 0:
        return x.copy()
    b, a = _peaking_coeffs(freq_hz, q, gain_db)
    out = np.empty_like(x)
    for c in range(x.shape[1]):
        out[:, c] = lfilter(b, a, x[:, c])
    return out


def db_ramp_gain(start_db, end_db, n):
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    return (10 ** (np.linspace(start_db, end_db, n) / 20)).astype(np.float32)


def delay_send(x, delay_samples, feedback=0.45, tail_extra_sec=2.0, threshold=1e-3):
    """The wet signal of a feedback delay applied to `x`, extended with a
    tail so the echoes can ring past the end of `x`. Not mixed with dry —
    callers add it into a canvas so the dry path can be cut independently.
    A feedback delay's output is exactly the sum of exponentially decaying
    delayed copies of the input, so it's built directly as that sum rather
    than run sample-by-sample."""
    n = len(x)
    if n == 0 or delay_samples <= 0:
        return np.zeros((0, x.shape[1]), dtype=np.float32)
    channels = x.shape[1]
    tail_samples = int(tail_extra_sec * SR)
    total = n + tail_samples
    out = np.zeros((total, channels), dtype=np.float32)
    k = 1
    while True:
        gain = feedback ** k
        if gain < threshold:
            break
        offset = k * delay_samples
        if offset >= total:
            break
        length = min(n, total - offset)
        out[offset:offset + length] += (gain * x[:length]).astype(np.float32)
        k += 1
    return out


def _add_at(canvas, signal, start):
    """Additively place `signal` into `canvas` at sample offset `start`,
    clipped to the canvas bounds."""
    if start < 0:
        signal = signal[-start:]
        start = 0
    end = min(start + len(signal), len(canvas))
    length = end - start
    if length > 0:
        canvas[start:end] += signal[:length]


def normalize_to_reference(canvas, samples_a, sidecar_a, a_exit_bar):
    """Match the render's integrated loudness to A's 8 bars of context
    before the transition, so the mix doesn't swell relative to what a
    listener was already hearing."""
    ref_start, ref_end = bar_sample_range(sidecar_a, a_exit_bar - CONTEXT_BARS, CONTEXT_BARS)
    reference = samples_a[ref_start:ref_end]
    meter = pyln.Meter(SR)
    try:
        target = meter.integrated_loudness(reference)
    except Exception:
        return canvas
    if target == float("-inf"):
        return canvas
    try:
        current = meter.integrated_loudness(canvas)
    except Exception:
        return canvas
    if current == float("-inf"):
        return canvas
    gain = 10 ** ((target - current) / 20)
    canvas = canvas * gain
    peak = float(np.abs(canvas).max())
    if peak > 1.0:
        canvas = canvas / peak
    return canvas.astype(np.float32)


def timestretch(samples, tempo_ratio):
    """Timestretch `samples` so its tempo changes by `tempo_ratio` (>1
    speeds up / shortens, <1 slows down / lengthens). rubberband R3 engine,
    formant preservation on, per spec."""
    if abs(tempo_ratio - 1.0) < 1e-6:
        return samples.copy()
    with tempfile.TemporaryDirectory() as td:
        in_path = Path(td) / "in.wav"
        out_path = Path(td) / "out.wav"
        audio_io.write_wav(in_path, samples)
        cmd = ["rubberband", "-q", "-3", "-F", "-T", f"{tempo_ratio}", str(in_path), str(out_path)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(f"rubberband failed:\n{proc.stderr.decode(errors='replace')}")
        stretched, _ = sf.read(str(out_path), dtype="float32", always_2d=True)
    return stretched


# ---------------------------------------------------------------------------
# Bar/context helpers
# ---------------------------------------------------------------------------


def bar_duration_sec(sidecar):
    return 60.0 / sidecar["bpm"] * sidecar["beats_per_bar"]


def bar_sample_range(sidecar, start_bar, num_bars):
    """Sample range [start, end) covering `num_bars` bars starting at
    `start_bar`. Extrapolates past the end of the analyzed grid using the
    track's average bar length if needed."""
    bars = sidecar["bars"]
    bar_len = audio_io.sec_to_sample(bar_duration_sec(sidecar))
    end_bar = start_bar + num_bars

    if 0 <= start_bar < len(bars):
        start_sample = bars[start_bar]["start_sample"]
    else:
        start_sample = bars[-1]["start_sample"] + bar_len * (start_bar - (len(bars) - 1))

    if 0 <= end_bar < len(bars):
        end_sample = bars[end_bar]["start_sample"]
    elif end_bar == len(bars):
        end_sample = bars[-1]["start_sample"] + bar_len
    else:
        end_sample = bars[-1]["start_sample"] + bar_len * (end_bar - (len(bars) - 1))

    return start_sample, end_sample


def slice_bars(samples, sidecar, start_bar, num_bars):
    start, end = bar_sample_range(sidecar, start_bar, num_bars)
    end = min(end, len(samples))
    start = min(start, end)
    return samples[start:end]


def find_segment(sidecar, labels):
    """First segment whose label matches (case-insensitively) one of
    `labels`."""
    labels = {l.lower() for l in labels}
    for seg in sidecar["segments"]:
        if seg["label"].lower() in labels:
            return seg
    return None


def vocal_energy(sidecar, start_bar, num_bars, threshold=0.02):
    """True if any bar in [start_bar, start_bar+num_bars) has vocal energy
    above `threshold`."""
    bars = sidecar["bars"]
    for i in range(start_bar, start_bar + num_bars):
        if 0 <= i < len(bars):
            rms = bars[i]["features"].get("vocal_rms")
            if rms is not None and rms > threshold:
                return True
    return False


# ---------------------------------------------------------------------------
# Default bar selection
# ---------------------------------------------------------------------------


def _last_multiple_of_8(lo, hi):
    """Largest multiple of 8 in [lo, hi], or None."""
    candidate = (hi // 8) * 8
    return candidate if candidate >= lo else None


def _first_multiple_of_8(lo, hi):
    """Smallest multiple of 8 in [lo, hi], or None."""
    candidate = -(-lo // 8) * 8  # ceil division
    return candidate if candidate <= hi else None


def default_a_exit_bar(sidecar):
    seg = find_segment(sidecar, ["outro"]) or sidecar["segments"][-1]
    bar = _last_multiple_of_8(seg["start_bar"], seg["end_bar"])
    if bar is None:
        bar = (seg["end_bar"] // 8) * 8
    return max(bar, 0)


def default_b_entry_bar(sidecar):
    seg = find_segment(sidecar, ["intro"]) or sidecar["segments"][0]
    bar = _first_multiple_of_8(seg["start_bar"], seg["end_bar"])
    if bar is None:
        bar = -(-seg["start_bar"] // 8) * 8
    return bar


def choose_default_bars(sidecar_a, sidecar_b, overlap_bars=32):
    """A's exit is the last 8-bar boundary in its outro (or final segment);
    B's entry is the first 8-bar boundary in its intro (or first segment).
    Shifted by whole segments if the initial pick collides on vocals in
    both tracks across the overlap window."""
    a_exit = default_a_exit_bar(sidecar_a)
    b_entry = default_b_entry_bar(sidecar_b)

    if vocal_energy(sidecar_a, a_exit, overlap_bars) and vocal_energy(sidecar_b, b_entry, overlap_bars):
        for seg in reversed(sidecar_a["segments"]):
            candidate = _last_multiple_of_8(seg["start_bar"], seg["end_bar"])
            if candidate is not None and not vocal_energy(sidecar_a, candidate, overlap_bars):
                a_exit = candidate
                break

    return a_exit, b_entry


# ---------------------------------------------------------------------------
# Technique selection
# ---------------------------------------------------------------------------


def select_technique(sidecar_a, sidecar_b, a_exit_bar, b_entry_bar):
    bpm_a, bpm_b = sidecar_a["bpm"], sidecar_b["bpm"]
    tempo_ok = abs(bpm_a / bpm_b - 1.0) <= 0.08
    a_bars_left = len(sidecar_a["bars"]) - a_exit_bar
    b_bars_left = len(sidecar_b["bars"]) - b_entry_bar
    enough_overlap = a_bars_left >= 32 and b_bars_left >= 32
    swap_point = b_entry_bar + 16
    collides = vocal_energy(sidecar_a, a_exit_bar + 14, 4) and vocal_energy(sidecar_b, swap_point - 2, 4)

    if enough_overlap and tempo_ok and not collides:
        return "bass_swap", (
            f"32 bars of overlap available, tempi within 8% "
            f"({bpm_a:.1f} vs {bpm_b:.1f} bpm), no vocal collision at the swap point"
        )

    drop = find_segment(sidecar_b, ["drop"])
    if drop is not None and 0 <= drop["start_bar"] - b_entry_bar <= 16:
        return "filter_drop", f"B has a drop at bar {drop['start_bar']}, within reach of entry bar {b_entry_bar}"

    reasons = []
    if not enough_overlap:
        reasons.append("fewer than 32 bars of overlap")
    if not tempo_ok:
        reasons.append(f"tempi {bpm_a:.1f}/{bpm_b:.1f} bpm differ by more than 8%")
    if collides:
        reasons.append("vocals collide at the swap point")
    if drop is None:
        reasons.append("no labeled drop in B")
    return "echo_cut", "; ".join(reasons) or "no better technique fit"


# ---------------------------------------------------------------------------
# Techniques: (audio_a, audio_b, sidecar_a, sidecar_b, params) -> audio
# ---------------------------------------------------------------------------


def crossfade(audio_a, audio_b, sidecar_a, sidecar_b, params):
    a_exit_bar = params["a_exit_bar"]
    b_entry_bar = params["b_entry_bar"]
    bars = params.get("bars", 8)

    a_context = slice_bars(audio_a, sidecar_a, a_exit_bar - CONTEXT_BARS, CONTEXT_BARS)
    a_region = slice_bars(audio_a, sidecar_a, a_exit_bar, bars)
    b_region = slice_bars(audio_b, sidecar_b, b_entry_bar, bars)
    b_context = slice_bars(audio_b, sidecar_b, b_entry_bar + bars, CONTEXT_BARS)

    region_len = max(len(a_region), len(b_region))
    fraction = np.linspace(0.0, 1.0, region_len, dtype=np.float32)
    gain_out = np.cos(fraction * np.pi / 2)
    gain_in = np.sin(fraction * np.pi / 2)

    region = np.zeros((region_len, 2), dtype=np.float32)
    region[:len(a_region)] += a_region * gain_out[:len(a_region), None]
    region[:len(b_region)] += b_region * gain_in[:len(b_region), None]

    canvas = np.concatenate([a_context, region, b_context], axis=0)
    return normalize_to_reference(canvas, audio_a, sidecar_a, a_exit_bar)


def echo_cut(audio_a, audio_b, sidecar_a, sidecar_b, params):
    a_exit_bar = params["a_exit_bar"]
    b_entry_bar = params["b_entry_bar"]
    bars = params.get("bars", 4)
    beat_dur = bar_duration_sec(sidecar_a) / sidecar_a["beats_per_bar"]

    a_context = slice_bars(audio_a, sidecar_a, a_exit_bar - CONTEXT_BARS, CONTEXT_BARS)
    a_region = slice_bars(audio_a, sidecar_a, a_exit_bar, bars)
    a_region = filter_sweep(a_region, "hpf", 20, 700)

    last_bar_samples = audio_io.sec_to_sample(bar_duration_sec(sidecar_a))
    send_start = max(0, len(a_region) - last_bar_samples)
    send_len = len(a_region) - send_start
    wet_ramp = np.linspace(0.0, 0.7, send_len, dtype=np.float32) if send_len > 0 else np.zeros(0, dtype=np.float32)
    send_input = a_region[send_start:] * wet_ramp[:, None]
    delay_samples = max(1, audio_io.sec_to_sample(beat_dur * 3 / 4))
    tail = delay_send(send_input, delay_samples, feedback=0.45, tail_extra_sec=bar_duration_sec(sidecar_a))

    b_bars = bars + CONTEXT_BARS
    b_full = slice_bars(audio_b, sidecar_b, b_entry_bar, b_bars)

    canvas = np.concatenate([
        a_context,
        a_region,
        b_full,
        np.zeros((max(0, len(tail) - len(b_full)), 2), dtype=np.float32),
    ], axis=0)
    _add_at(canvas, tail, len(a_context) + send_start)

    return normalize_to_reference(canvas, audio_a, sidecar_a, a_exit_bar)


def filter_drop(audio_a, audio_b, sidecar_a, sidecar_b, params):
    a_exit_bar = params["a_exit_bar"]
    b_entry_bar = params["b_entry_bar"]
    bars = params.get("bars", 4)
    beat_dur = bar_duration_sec(sidecar_a) / sidecar_a["beats_per_bar"]

    a_context = slice_bars(audio_a, sidecar_a, a_exit_bar - CONTEXT_BARS, CONTEXT_BARS)
    a_region = slice_bars(audio_a, sidecar_a, a_exit_bar, bars)
    a_region = filter_sweep(a_region, "lpf", 20000, 200)

    silence_samples = min(len(a_region), audio_io.sec_to_sample(beat_dur))
    if silence_samples > 0:
        a_region = a_region.copy()
        a_region[-silence_samples:] = 0.0

    b_full = slice_bars(audio_b, sidecar_b, b_entry_bar, bars + CONTEXT_BARS)

    canvas = np.concatenate([a_context, a_region, b_full], axis=0)
    return normalize_to_reference(canvas, audio_a, sidecar_a, a_exit_bar)


def bass_swap(audio_a, audio_b, sidecar_a, sidecar_b, params):
    a_exit_bar = params["a_exit_bar"]
    b_entry_bar = params["b_entry_bar"]
    bars = params.get("bars", 32)
    if bars != 32:
        raise ValueError("bass_swap is defined for 32 bars")

    bpm_a, bpm_b = sidecar_a["bpm"], sidecar_b["bpm"]
    if abs(bpm_a / bpm_b - 1.0) > 0.08:
        raise ValueError(f"tempi {bpm_a:.1f}/{bpm_b:.1f} bpm are more than 8% apart for bass_swap")

    bar_len = audio_io.sec_to_sample(bar_duration_sec(sidecar_a))
    beat_len = bar_len // sidecar_a["beats_per_bar"]

    target_len = 32 * bar_len

    def pin_to_grid(audio):
        if len(audio) < target_len:
            return np.concatenate([audio, np.zeros((target_len - len(audio), 2), dtype=np.float32)])
        return audio[:target_len]

    a_context = slice_bars(audio_a, sidecar_a, a_exit_bar - CONTEXT_BARS, CONTEXT_BARS)
    # A's own bar boundaries can drift a few samples from a perfectly even
    # grid; the per-bar processing below indexes on a fixed bar_len, so pin
    # this to the grid the same way B is pinned after timestretching.
    a_region = pin_to_grid(slice_bars(audio_a, sidecar_a, a_exit_bar, 32))

    b_region_native = slice_bars(audio_b, sidecar_b, b_entry_bar, 32)
    tempo_ratio = bpm_a / bpm_b
    # Rubberband's output length can be a handful of samples off the ideal;
    # pin it to the bar grid so B's downbeats land exactly where expected.
    b_region = pin_to_grid(timestretch(b_region_native, tempo_ratio))

    b_context_native = slice_bars(audio_b, sidecar_b, b_entry_bar + 32, CONTEXT_BARS)
    b_context = timestretch(b_context_native, tempo_ratio) if b_context_native.size else b_context_native

    def bar_range(lo, hi):
        return lo * bar_len, hi * bar_len

    a_out = np.zeros_like(a_region)
    b_out = np.zeros_like(b_region)

    # --- A ---
    s, e = bar_range(0, 12)
    a_out[s:e] = a_region[s:e]

    s, e = bar_range(12, 16)
    seg = filter_sweep(a_region[s:e], "hpf", 20, 120)
    seg = peaking_filter(seg, 1200, 0.7, -3.0)
    a_out[s:e] = seg

    beat_s = 16 * bar_len
    beat_e = beat_s + beat_len
    a_out[beat_s:beat_e] = filter_sweep(a_region[beat_s:beat_e], "hpf", 120, 300)
    s, e = beat_e, 17 * bar_len
    a_out[s:e] = filter_sweep(a_region[s:e], "hpf", 300, 300)

    s, e = bar_range(17, 28)
    seg = filter_sweep(a_region[s:e], "hpf", 300, 900)
    seg = seg * db_ramp_gain(0.0, -6.0, e - s)[:, None]
    a_out[s:e] = seg

    s, e = bar_range(28, 29)
    a_out[s:e] = filter_sweep(a_region[s:e], "hpf", 900, 900) * db_ramp_gain(-6.0, -6.0, e - s)[:, None]

    # bar 29-31: dry A is cut; only the delay tail (added below) remains.

    # --- B ---
    s, e = bar_range(0, 2)
    seg = filter_sweep(b_region[s:e], "hpf", 600, 600)
    seg = seg * db_ramp_gain(-3.0, 0.0, e - s)[:, None]
    b_out[s:e] = seg

    s, e = bar_range(2, 12)
    b_out[s:e] = filter_sweep(b_region[s:e], "hpf", 600, 300)

    s, e = bar_range(12, 16)
    b_out[s:e] = filter_sweep(b_region[s:e], "hpf", 300, 300)

    b_out[beat_s:beat_e] = filter_sweep(b_region[beat_s:beat_e], "hpf", 300, 20)
    s, e = beat_e, 17 * bar_len
    b_out[s:e] = b_region[s:e]

    s, e = bar_range(17, 32)
    b_out[s:e] = b_region[s:e]

    # --- delay throw over bar 28, tail through the dry cut ---
    s28, e28 = bar_range(28, 29)
    wet_ramp = np.linspace(0.0, 0.6, e28 - s28, dtype=np.float32)
    send_input = a_out[s28:e28] * wet_ramp[:, None]
    delay_samples = max(1, int(bar_duration_sec(sidecar_a) * 3 / 16 * SR))
    tail = delay_send(send_input, delay_samples, feedback=0.45, tail_extra_sec=bar_duration_sec(sidecar_a) * 4)

    transition = a_out + b_out
    _add_at(transition, tail, s28)

    canvas = np.concatenate([a_context, transition, b_context], axis=0)

    # Sanity check: B's first post-swap downbeat should sit an exact
    # multiple of A's bar length from A's grid origin.
    swap_sample = len(a_context) + 17 * bar_len
    drift = swap_sample % bar_len
    if drift not in (0, bar_len):
        print(f"warning: bass_swap alignment drift of {drift} samples at the handoff", file=sys.stderr)

    return normalize_to_reference(canvas, audio_a, sidecar_a, a_exit_bar)


TECHNIQUES = {
    "bass_swap": bass_swap,
    "echo_cut": echo_cut,
    "filter_drop": filter_drop,
    "crossfade": crossfade,
}

DEFAULT_BARS = {"bass_swap": 32, "echo_cut": 4, "filter_drop": 4, "crossfade": 8}


# ---------------------------------------------------------------------------
# Checks, render id, CLI
# ---------------------------------------------------------------------------


def run_checks(sidecar_a, sidecar_b, a_exit_bar, b_entry_bar, technique):
    problems = []
    if sidecar_a.get("schema_version") != 1:
        problems.append("sidecar A is not schema_version 1")
    if sidecar_b.get("schema_version") != 1:
        problems.append("sidecar B is not schema_version 1")
    if a_exit_bar % 8 != 0:
        problems.append(f"a-exit-bar {a_exit_bar} is not a multiple of 8")
    if b_entry_bar % 8 != 0:
        problems.append(f"b-entry-bar {b_entry_bar} is not a multiple of 8")
    if a_exit_bar - CONTEXT_BARS < 0:
        problems.append(f"fewer than {CONTEXT_BARS} bars of context before a-exit-bar {a_exit_bar} in A")
    if technique == "bass_swap":
        bpm_a, bpm_b = sidecar_a["bpm"], sidecar_b["bpm"]
        if abs(bpm_a / bpm_b - 1.0) > 0.08:
            problems.append(f"tempi {bpm_a:.1f}/{bpm_b:.1f} bpm differ by more than 8% for bass_swap")
    return problems


def compute_render_id(sidecar_a, sidecar_b, a_exit_bar, b_entry_bar, technique, bars):
    tup = [sidecar_a["pcm_sha256"], a_exit_bar, sidecar_b["pcm_sha256"], b_entry_bar, technique, bars]
    return hashlib.sha256(json.dumps(tup).encode()).hexdigest()[:12]


def load_sidecar(path):
    samples, pcm_sha256 = audio_io.decode(path)
    sidecar_path = Path(config.CACHE_DIR) / f"{pcm_sha256}.json"
    if not sidecar_path.exists():
        print(f"no sidecar for {path} (looked for {sidecar_path}); run analyze.py first", file=sys.stderr)
        sys.exit(1)
    return samples, json.loads(sidecar_path.read_text())


def find_sidecar_by_path(path):
    """Look up a cached sidecar by source_path, without decoding audio."""
    cache_dir = Path(config.CACHE_DIR)
    if not cache_dir.exists():
        return None
    resolved = str(Path(path).resolve())
    for sidecar_path in cache_dir.glob("*.json"):
        try:
            data = json.loads(sidecar_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if data.get("source_path") == resolved:
            return data
    return None


def load_sidecar_only(path):
    """Sidecar lookup for callers that don't need the decoded audio, such
    as --suggest, so they don't pay for a full ffmpeg decode."""
    data = find_sidecar_by_path(path)
    if data is not None:
        return data
    _, sidecar = load_sidecar(path)
    return sidecar


def resolve_params(sidecar_a, sidecar_b, a_exit_bar_arg, b_entry_bar_arg, technique_arg, bars_arg):
    if a_exit_bar_arg is None or b_entry_bar_arg is None:
        default_a, default_b = choose_default_bars(sidecar_a, sidecar_b)
        a_exit_bar = a_exit_bar_arg if a_exit_bar_arg is not None else default_a
        b_entry_bar = b_entry_bar_arg if b_entry_bar_arg is not None else default_b
    else:
        a_exit_bar, b_entry_bar = a_exit_bar_arg, b_entry_bar_arg

    if technique_arg is not None:
        technique, reason = technique_arg, "requested explicitly"
    else:
        technique, reason = select_technique(sidecar_a, sidecar_b, a_exit_bar, b_entry_bar)

    bars = bars_arg if bars_arg is not None else DEFAULT_BARS[technique]
    return a_exit_bar, b_entry_bar, technique, reason, bars


def render(a_path, b_path, samples_a, samples_b, sidecar_a, sidecar_b, a_exit_bar, b_entry_bar, technique, bars):
    problems = run_checks(sidecar_a, sidecar_b, a_exit_bar, b_entry_bar, technique)
    if problems:
        raise ValueError("; ".join(problems))

    params = {"a_exit_bar": a_exit_bar, "b_entry_bar": b_entry_bar, "bars": bars}
    audio = TECHNIQUES[technique](samples_a, samples_b, sidecar_a, sidecar_b, params)

    render_id = compute_render_id(sidecar_a, sidecar_b, a_exit_bar, b_entry_bar, technique, bars)
    out_dir = Path(config.OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / f"{render_id}.wav"
    json_path = out_dir / f"{render_id}.json"

    audio_io.write_wav(wav_path, audio)
    json_path.write_text(json.dumps({
        "render_id": render_id,
        "a_path": str(a_path),
        "b_path": str(b_path),
        "a_pcm_sha256": sidecar_a["pcm_sha256"],
        "b_pcm_sha256": sidecar_b["pcm_sha256"],
        "a_exit_bar": a_exit_bar,
        "b_entry_bar": b_entry_bar,
        "technique": technique,
        "bars": bars,
        "sample_rate": SR,
    }, indent=2))

    return render_id, wav_path


def main():
    parser = argparse.ArgumentParser(description="Render a transition between two tracks.")
    parser.add_argument("--a", required=True, dest="a_path")
    parser.add_argument("--b", required=True, dest="b_path")
    parser.add_argument("--a-exit-bar", type=int, default=None)
    parser.add_argument("--b-entry-bar", type=int, default=None)
    parser.add_argument("--technique", choices=sorted(TECHNIQUES), default=None)
    parser.add_argument("--bars", type=int, default=None)
    parser.add_argument("--preview", action="store_true", help="render every real technique for comparison")
    parser.add_argument(
        "--suggest", action="store_true",
        help="print the chosen bars/technique as JSON without decoding audio or rendering",
    )
    args = parser.parse_args()

    if args.suggest:
        sidecar_a = load_sidecar_only(args.a_path)
        sidecar_b = load_sidecar_only(args.b_path)
        a_exit_bar, b_entry_bar, technique, reason, bars = resolve_params(
            sidecar_a, sidecar_b, args.a_exit_bar, args.b_entry_bar, args.technique, args.bars,
        )
        print(json.dumps({
            "a_exit_bar": a_exit_bar,
            "b_entry_bar": b_entry_bar,
            "technique": technique,
            "reason": reason,
            "bars": bars,
        }))
        return

    samples_a, sidecar_a = load_sidecar(args.a_path)
    samples_b, sidecar_b = load_sidecar(args.b_path)

    a_exit_bar, b_entry_bar, technique, reason, bars = resolve_params(
        sidecar_a, sidecar_b, args.a_exit_bar, args.b_entry_bar, args.technique, args.bars,
    )

    if args.preview:
        for name in ["bass_swap", "filter_drop", "echo_cut"]:
            bars = DEFAULT_BARS[name]
            problems = run_checks(sidecar_a, sidecar_b, a_exit_bar, b_entry_bar, name)
            if name == "bass_swap":
                bpm_a, bpm_b = sidecar_a["bpm"], sidecar_b["bpm"]
                if len(sidecar_a["bars"]) - a_exit_bar < 32 or len(sidecar_b["bars"]) - b_entry_bar < 32:
                    problems.append("fewer than 32 bars of overlap available")
            if problems:
                print(f"{name}: skipped ({'; '.join(problems)})")
                continue
            try:
                render_id, wav_path = render(
                    args.a_path, args.b_path, samples_a, samples_b, sidecar_a, sidecar_b,
                    a_exit_bar, b_entry_bar, name, bars,
                )
                print(f"{name}: {wav_path}")
            except Exception as e:
                print(f"{name}: failed ({e})")
        return

    print(f"technique: {technique} ({reason})")

    try:
        render_id, wav_path = render(
            args.a_path, args.b_path, samples_a, samples_b, sidecar_a, sidecar_b,
            a_exit_bar, b_entry_bar, technique, bars,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)

    print(wav_path)


if __name__ == "__main__":
    main()
