# AUTOMIX

A local system that analyzes a music library and assembles DJ-style
transitions between tracks. Everything runs offline on the machine.

This document describes Stage 0, which is the foundation: analyzing tracks
into a reusable cache, rendering single transitions, listening to them, and
recording preferences. Later stages build on top of these formats without
changing them. A sketch of those stages is at the end so the interfaces
built now stay useful.

---

## Mental model

Three layers, kept separate:

**Analysis** is slow, runs once per track, and produces a JSON sidecar.
**Planning** reads only sidecars, never audio, so it runs in milliseconds and
can be iterated on freely. **Rendering** reads sidecars plus audio and produces
a clip. Stage 0 builds Analysis and Rendering; Planning arrives in Stage 2.

Two conventions carry through the whole system:

**The bar is the unit of address.** Cut points, lengths, and offsets are
expressed as bar indices, not seconds. Seconds and samples appear only inside
the renderer. DJ technique is defined in bars and phrases, so anything
expressed in seconds has to be converted back before it can be reasoned about.

**Tracks are identified by decoded audio, not by filename.** The cache key is
a SHA-256 of the decoded PCM. Renaming, retagging, or re-encoding a file to a
different container keeps the same key, so analysis is never repeated and old
preference data stays valid across library reorganization.

---

## Setup

macOS, Apple Silicon, Python 3.11.

```bash
brew install ffmpeg rubberband
pip install torch torchaudio
pip install ninja
pip install git+https://github.com/CPJKU/madmom
pip install allin1
pip install essentia-tensorflow pyloudnorm demucs soundfile numpy
```

`allin1` provides tempo, beats, downbeats, and functional segment labels from
a single pass. `rubberband` handles timestretch. Everything else is local
signal processing.

### Configuration

No API keys are required for anything in Stage 0. Configuration lives in one
place so that adding one later is a single edit.

`config.py` reads `.env` if present and falls back to defaults:

```python
CACHE_DIR   = "cache"       # analysis sidecars
OUT_DIR     = "out"         # rendered clips
LIBRARY_DIR = "~/Music"     # where to look for audio
PORT        = 8420
ACOUSTID_KEY = None         # optional, for metadata lookup
```

Ship a `.env.example` listing every key with a comment on what it enables and
what happens when it is absent. Code reads values through `config.py` only, so
there is one file to look at when something needs configuring.

---

## `analyze.py`

```bash
python analyze.py <path>            # a file or a directory
python analyze.py <path> --force    # re-analyze even if cached
```

Writes `cache/<pcm_sha256>.json`. When the sidecar already exists and `--force`
is absent, it returns immediately without decoding.

Steps:

1. Decode to 44.1kHz stereo float WAV via `ffmpeg`, including for WAV input.
   MP3 decoders disagree on start offset by a few milliseconds, so routing
   every format through one decode path keeps cache keys and beat grids stable.
2. Compute `pcm_sha256` over the decoded PCM bytes.
3. Run `allin1.analyze()` for bpm, beats, downbeats, and segments.
4. Run Essentia `KeyExtractor`; map the result to Camelot notation.
5. Run Demucs `htdemucs` and keep the vocal stem. Vocal presence per bar is
   what determines whether two tracks can overlap, so it is worth the compute.
6. Build the per-bar table, which is the main output.

Before writing, `analyze.py` checks its own result and reports rather than
writing a sidecar that later stages would silently trust:

- median beat interval within 1% of `60 / bpm`
- beat interval coefficient of variation under 0.05
- `len(beats)` within 4 of `len(downbeats) * 4`
- every downbeat present in `beats` within 10ms
- at least 8 bars detected

When run on a directory, it processes files in parallel, prints a running
count, and finishes with a summary of which tracks passed and which need a
look. A track that fails is skipped, not fatal.

### Sidecar format

```json
{
  "schema_version": 1,
  "extractors": {"structure": "allin1-1.1", "key": "essentia-2.1", "stems": "htdemucs"},
  "source_path": "/abs/path/track.mp3",
  "pcm_sha256": "…",
  "title": "…",
  "artist": "…",
  "duration_sec": 214.37,
  "sample_rate": 44100,
  "bpm": 124.0,
  "beats_per_bar": 4,
  "beats": [0.482, 0.966, 1.451],
  "downbeats": [0.482, 2.418, 4.354],
  "segments": [{"start_bar": 0, "end_bar": 15, "label": "intro"}],
  "key": {"tonic": "F", "scale": "minor", "camelot": "4A", "strength": 0.78},
  "bars": [
    {
      "index": 0,
      "start_sec": 0.482,
      "start_sample": 21256,
      "segment": "intro",
      "features": {"lufs": -18.2, "vocal_rms": 0.0011}
    }
  ]
}
```

`bars[].features` is an open dictionary. New per-bar measurements go in here
without a schema version bump, and `extractors` records which tool produced
what so a single feature can be recomputed later without a full re-analysis.

---

## `click.py`

```bash
python click.py <path> --start-bar 32 --bars 8
```

Renders a bar range of the original with an accent click on each downbeat and
a quieter click on the other beats. This is the acceptance test for the beat
grid: if the click sits beside the kick rather than on it, every timing
decision downstream inherits that error, and it is far easier to hear here
than in a finished mix.

`allin1` includes sonification. If its output is usable, wrap it and add the
bar-range trim rather than writing a click generator.

---

## `transition.py`

```bash
# picks bars and technique from the sidecars
python transition.py --a trackA.mp3 --b trackB.mp3

# renders every real technique for the pair
python transition.py --a trackA.mp3 --b trackB.mp3 --preview

# explicit
python transition.py \
  --a trackA.mp3 --a-exit-bar 96 \
  --b trackB.mp3 --b-entry-bar 16 \
  --technique bass_swap --bars 32
```

With bars omitted, A's exit is the last 8-bar boundary in its outro or final
segment and B's entry is the first inside its intro, adjusted so the overlap
window avoids bars where both tracks have vocal energy.

Renders 8 bars of A, the transition, then 8 bars of B. Output goes to
`out/<render_id>.wav`, where `render_id` is the first 12 characters of a hash
of the full parameter tuple, alongside `out/<render_id>.json` recording those
parameters. Identical parameters produce an identical filename, so renders are
reproducible and can be referenced by id from anywhere.

Techniques live in a dictionary keyed by name, each entry a function with the
signature `(audio_a, audio_b, sidecar_a, sidecar_b, params) -> audio`. Adding
a technique is one entry.

### What separates a mix from a crossfade

A gain crossfade is not what a DJ does, and it is audibly not what a DJ does.
The characteristic sound comes from three things happening instead:

**Spectrum moves, not volume.** The incoming track arrives at close to full
gain but high-passed, so only its top end is present. What changes across the
transition is which track occupies which frequency range.

**The low end swaps on a single downbeat.** One track owns the bass at any
moment, and the handoff is an event, not a fade. This is the moment a listener
hears as "the mix." It also avoids two basslines phase-cancelling, which is
both the muddiest and the most grid-error-sensitive thing that can happen.

**The outgoing track is retired deliberately.** It gets filtered upward, thinned
out, and thrown into a delay, so its last moment is a tail rather than a
disappearance.

### Shared components

Three helpers used by the techniques below:

- **Delay throw.** Dotted-eighth delay, time = `bar_duration * 3/16`, feedback
  0.45, wet mix ramped in. Applied to a send, so the dry signal can be cut
  while the tail continues.
- **Filter automation.** Biquad HPF/LPF with cutoff on a per-sample envelope,
  interpolated in log-frequency space so sweeps sound linear.
- **Gain staging.** Two tracks summed run about 3dB hot, and the resulting
  swell is a common tell. Measure integrated LUFS of A over the 8 bars before
  the transition, and normalize the rendered region to that value.

### `bass_swap` — default, 32 bars

Bar numbers below are relative to B's entry downbeat. Requires 32 bars of
usable overlap and tempi within 8%; B is timestretched to A's tempo with
`rubberband` (R3 engine, formant preservation on).

| Bars | A | B |
|---|---|---|
| 0–1 | full range | HPF 600Hz, gain −3dB → 0dB |
| 2–11 | full range | HPF 600Hz → 300Hz |
| 12–15 | HPF 20Hz → 120Hz, mid dip −3dB at 1.2kHz (Q 0.7) | HPF 300Hz |
| 16 (1 beat) | HPF 120Hz → 300Hz | HPF 300Hz → 20Hz |
| 17–27 | HPF 300Hz → 900Hz, gain 0dB → −6dB | full range |
| 28 | delay throw, wet 0 → 0.6 | full range |
| 29 | dry signal cut | full range |
| 29–31 | delay tail decays | full range |

Bar 16 is the swap and should land on a structural boundary in B where
possible — the start of a chorus or drop section from the segment map. When
B's nearest boundary is within 8 bars of the midpoint, shift the whole
transition to align to it rather than splitting the difference.

### `echo_cut` — 4 bars

For pairs with no usable overlap: tempi far apart, no intro or outro, or vocals
that collide throughout. Fast and decisive rather than a compromise blend.

Over A's final 4 bars, HPF climbs 20Hz → 700Hz at steady gain. Through the last
bar, delay throw with wet 0 → 0.7. On the downbeat A's dry signal cuts to
silence and B enters full range, unfiltered. The tail rings about one bar over
B's opening.

### `filter_drop` — 4 bars

For when B has a strong drop worth landing on. A is low-passed 20kHz → 200Hz
over 4 bars at steady gain, producing the familiar underwater build. On the
final beat everything cuts to silence for one beat, then B enters at its drop
bar at full range.

### `crossfade`

A plain equal-power gain crossfade, available by name for comparison. It is
not selected automatically.

### Selection

With no `--technique`, choose from the sidecars: `bass_swap` when 32 bars of
overlap exist, tempi are within 8%, and vocals do not collide across the swap
window; `filter_drop` when B has a labeled drop within reach of the entry
point; otherwise `echo_cut`. Print which was chosen and why.

`--preview` renders all three real techniques for the same pair and writes them
side by side, which is usually faster than reasoning about which one fits.

Checks before rendering, reported clearly enough to act on:

- both sidecars exist at `schema_version` 1
- both cut points fall on multiples of 8 bars
- 8 bars of context available on each side
- for `blend`, tempi within 8%

Alignment is computed in samples from `start_sample` rather than by converting
seconds at render time. After the buffer is built, B's first downbeat is
checked to sit at an exact multiple of A's bar length from A's grid origin.
A few samples of drift here is the kind of error that sounds vaguely wrong
without being locatable by ear.

---

## `shell.py`

```bash
python shell.py     # http://localhost:8420
```

A local page for listening. Python standard library only — `http.server`,
`json`, `subprocess` — with HTML and JS inline in the file. It shells out to
the other scripts rather than importing them, so they remain independently
runnable and a rendering bug has one place to live.

Plain and unstyled is fine. Immediately understandable is the requirement:
every control labeled in words, current state visible on the page, and errors
shown as the actual stderr text rather than a generic failure message.

### Library

Lists everything in the cache with title, artist, BPM, key, and bar count.
A field for a path plus an Analyze button runs `analyze.py` with live progress,
so the terminal is never required for normal use.

Each track expands to its segment map in bars, which is how exit and entry
points get chosen:

```
intro    bars 0–15
verse    bars 16–47
chorus   bars 48–79
outro    bars 80–95
```

Bar number inputs snap to multiples of 8 and show the containing segment as
they change. Segment boundaries are offered as one-click presets, since phrase
edges are where transitions usually belong.

### Grid check

Track, start bar, length, Render. Two `<audio controls>` side by side: the
click render and the same bars of the original. Confirming a grid takes about
ten seconds this way.

### Transition

Two tracks, two bar numbers, technique, length, Render, one player. Defaults
are prefilled from the segment map — A's last 8-bar boundary inside its outro,
B's first inside its intro — so a first render needs no numbers typed at all.

### A/B

Renders the same seam two ways and presents them for comparison, which is how
preferences get recorded well enough to fit a scoring function in Stage 3.

Both candidates are loudness-normalized to −16 LUFS before playback, because
otherwise the louder one wins regardless of merit. They are presented unlabeled
in randomized order, and the order is recorded. Controls are `1`, `2`, and
`space` to skip, so a session runs at a comfortable pace without reaching for
the mouse. The comparison being rated is a single seam with 8 bars of context
on each side, around 20 seconds, rather than a whole mix — short comparisons
produce far more usable judgments per hour.

Each verdict appends one line to `ratings.jsonl` in the repo root:

```json
{"ts": "2026-08-16T14:22:31Z", "render_a": "9f2c1e8a0b41", "render_b": "3d77ac0192ff", "presented_order": ["b", "a"], "choice": "a", "note": ""}
```

Append-only JSONL, readable and greppable, with the render manifests carrying
the full parameters. Because sidecars are content-addressed and immutable, any
feature invented later can be recomputed from a stored tuple — ratings
collected today stay valid against scoring functions that do not exist yet.
An optional free-text note field captures the occasional "bass swap landed
late," which is often more useful than the binary choice.

---

## Conventions

- Each script runs standalone from the command line; `shell.py` is a
  convenience over them, not a dependency of them.
- Analysis touches audio once. Anything downstream reads sidecars.
- Small duplications between scripts are preferable to a shared framework at
  this size.
- `schema_version` gates the sidecar shape; additive per-bar features go in
  `features` and leave it alone.
- Report and stop when something in this document turns out to be wrong,
  so it can be corrected here rather than worked around in code.

## Done when

A click track lands on the beat across three tracks of different genres,
`transition.py --a x --b y` with no other arguments produces a `bass_swap` that
sounds deliberate, and an A/B session writes lines to `ratings.jsonl`.

## Where this goes

Sketched so the formats above stay stable, not to be built yet:

**Stage 1 — Library view.** Filtering and sorting the cache by key, tempo, and
energy. Reads sidecars only.

**Stage 2 — Candidate search.** Enumerate possible transitions between two
tracks and score them on harmonic distance, phrase alignment, vocal collision,
tempo distance, energy trajectory, and structural role. Operates entirely on
sidecars, so it runs in milliseconds. Technique selection becomes a lookup on
the same features.

**Stage 3 — Weight fitting.** Fit the scoring weights to `ratings.jsonl` with
pairwise logistic regression. Roughly fifteen parameters against a few hundred
comparisons, which is the reason the A/B unit is a single transition.

**Stage 4 — Set building.** Beam search over the scored graph for a sequence
with a shape, then render the full mix.
