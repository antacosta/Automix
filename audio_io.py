"""The one decode path.

analyze.py, click.py, and transition.py all decode through `decode()` here
and nowhere else. Routing every input format through a single ffmpeg
invocation is what keeps `pcm_sha256` and bar sample offsets identical
regardless of which script touches a file, or how many times.
"""

import hashlib
import subprocess

import numpy as np
import soundfile as sf

SAMPLE_RATE = 44100
CHANNELS = 2


def decode(path):
    """Decode `path` to 44.1kHz stereo float32 PCM via ffmpeg.

    Returns (samples, pcm_sha256): samples is a (n_frames, 2) float32 array,
    pcm_sha256 is the SHA-256 of the raw decoded bytes and is the track's
    cache key.
    """
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE),
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed to decode {path}:\n{proc.stderr.decode(errors='replace')}"
        )
    raw = proc.stdout
    pcm_sha256 = hashlib.sha256(raw).hexdigest()
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, CHANNELS).copy()
    return samples, pcm_sha256


def write_wav(path, samples, sample_rate=SAMPLE_RATE):
    sf.write(str(path), samples, sample_rate, subtype="FLOAT")


def sec_to_sample(sec, sample_rate=SAMPLE_RATE):
    return round(sec * sample_rate)
