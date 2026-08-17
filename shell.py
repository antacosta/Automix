#!/usr/bin/env python3
"""A local page for listening.

    python shell.py     # http://localhost:8420

Shells out to analyze.py, click.py, and transition.py rather than importing
them, so those scripts stay independently runnable and a rendering bug has
one place to live. Python standard library only.
"""

import json
import random
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

import config

REPO_ROOT = Path(__file__).resolve().parent
RATINGS_PATH = REPO_ROOT / "ratings.jsonl"
PYTHON = sys.executable

ab_sessions = {}
ab_lock = threading.Lock()


def run_script(args, timeout=180):
    proc = subprocess.run(
        [PYTHON, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def last_line(text):
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def list_library():
    cache_dir = Path(config.CACHE_DIR)
    tracks = []
    if cache_dir.exists():
        for p in sorted(cache_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if data.get("schema_version") != 1:
                continue
            tracks.append({
                "pcm_sha256": data.get("pcm_sha256"),
                "source_path": data.get("source_path"),
                "title": data.get("title"),
                "artist": data.get("artist"),
                "bpm": data.get("bpm"),
                "camelot": (data.get("key") or {}).get("camelot"),
                "bar_count": len(data.get("bars", [])),
                "segments": data.get("segments", []),
            })
    tracks.sort(key=lambda t: ((t["artist"] or "").lower(), (t["title"] or "").lower()))
    return tracks


def normalized_copy(wav_path, render_id):
    ab_dir = Path(config.OUT_DIR) / "ab"
    ab_dir.mkdir(parents=True, exist_ok=True)
    out_path = ab_dir / f"{render_id}.wav"
    if out_path.exists():
        return out_path
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    meter = pyln.Meter(sr)
    try:
        loudness = meter.integrated_loudness(data)
    except Exception:
        loudness = float("-inf")
    if loudness != float("-inf") and not np.isnan(loudness):
        gain = 10 ** ((-16.0 - loudness) / 20)
        data = data * gain
        peak = float(np.abs(data).max())
        if peak > 1.0:
            data = data / peak
    sf.write(str(out_path), data.astype(np.float32), sr)
    return out_path


def render_transition(body):
    args = ["transition.py", "--a", body["a_path"], "--b", body["b_path"]]
    if body.get("a_exit_bar") is not None:
        args += ["--a-exit-bar", str(int(body["a_exit_bar"]))]
    if body.get("b_entry_bar") is not None:
        args += ["--b-entry-bar", str(int(body["b_entry_bar"]))]
    if body.get("technique"):
        args += ["--technique", body["technique"]]
    if body.get("bars") is not None:
        args += ["--bars", str(int(body["bars"]))]
    returncode, stdout, stderr = run_script(args)
    if returncode != 0:
        return None, stdout, stderr
    wav_path = Path(last_line(stdout))
    return wav_path, stdout, stderr


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args_):
        pass

    # -- helpers -----------------------------------------------------

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode())

    def _send_html(self, html):
        body = html.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, rel_path):
        out_dir = Path(config.OUT_DIR).resolve()
        target = (out_dir / rel_path).resolve()
        if out_dir not in target.parents and target != out_dir:
            self.send_error(403, "forbidden")
            return
        if not target.is_file():
            self.send_error(404, "not found")
            return
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    # -- routes --------------------------------------------------------

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html(INDEX_HTML)
        elif parsed.path == "/api/library":
            self._send_json(list_library())
        elif parsed.path.startswith("/out/"):
            self._serve_file(parsed.path[len("/out/"):])
        else:
            self.send_error(404, "not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            body = self._read_json()
        except (json.JSONDecodeError, ValueError):
            self._send_json({"error": "invalid JSON body"}, status=400)
            return

        if parsed.path == "/api/analyze":
            self._handle_analyze(body)
        elif parsed.path == "/api/click":
            self._handle_click(body)
        elif parsed.path == "/api/suggest":
            self._handle_suggest(body)
        elif parsed.path == "/api/transition":
            self._handle_transition(body)
        elif parsed.path == "/api/ab":
            self._handle_ab(body)
        elif parsed.path == "/api/rate":
            self._handle_rate(body)
        else:
            self.send_error(404, "not found")

    # -- handlers --------------------------------------------------------

    def _handle_analyze(self, body):
        path = body.get("path", "")
        if not path:
            self._send_json({"error": "path is required"}, status=400)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            proc = subprocess.Popen(
                [PYTHON, "analyze.py", path],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            for line in proc.stdout:
                try:
                    self.wfile.write(line.encode())
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    proc.terminate()
                    return
            proc.wait()
        except FileNotFoundError as e:
            self.wfile.write(f"error: {e}\n".encode())

    def _handle_click(self, body):
        path = body.get("path")
        start_bar = body.get("start_bar")
        bars = body.get("bars")
        if path is None or start_bar is None or bars is None:
            self._send_json({"error": "path, start_bar, and bars are required"}, status=400)
            return
        args = ["click.py", path, "--start-bar", str(int(start_bar)), "--bars", str(int(bars))]
        if body.get("plain"):
            args.append("--plain")
        try:
            returncode, stdout, stderr = run_script(args)
        except subprocess.TimeoutExpired:
            self._send_json({"error": "click.py timed out"}, status=504)
            return
        if returncode != 0:
            self._send_json({"error": stderr or stdout}, status=400)
            return
        wav_path = Path(last_line(stdout))
        self._send_json({"url": f"/out/{wav_path.name}"})

    def _handle_suggest(self, body):
        args = ["transition.py", "--a", body["a_path"], "--b", body["b_path"], "--suggest"]
        if body.get("a_exit_bar") is not None:
            args += ["--a-exit-bar", str(int(body["a_exit_bar"]))]
        if body.get("b_entry_bar") is not None:
            args += ["--b-entry-bar", str(int(body["b_entry_bar"]))]
        if body.get("technique"):
            args += ["--technique", body["technique"]]
        try:
            returncode, stdout, stderr = run_script(args)
        except subprocess.TimeoutExpired:
            self._send_json({"error": "transition.py --suggest timed out"}, status=504)
            return
        if returncode != 0:
            self._send_json({"error": stderr or stdout}, status=400)
            return
        self._send_json(json.loads(last_line(stdout)))

    def _handle_transition(self, body):
        try:
            wav_path, stdout, stderr = render_transition(body)
        except subprocess.TimeoutExpired:
            self._send_json({"error": "transition.py timed out"}, status=504)
            return
        if wav_path is None:
            self._send_json({"error": stderr or stdout}, status=400)
            return
        technique_line = stdout.strip().splitlines()[0] if stdout.strip() else ""
        self._send_json({"url": f"/out/{wav_path.name}", "message": technique_line})

    def _handle_ab(self, body):
        variant_a = dict(body)
        variant_a["technique"] = body.get("technique_a")
        variant_b = dict(body)
        variant_b["technique"] = body.get("technique_b")

        try:
            wav_a, _, stderr_a = render_transition(variant_a)
            wav_b, _, stderr_b = render_transition(variant_b)
        except subprocess.TimeoutExpired:
            self._send_json({"error": "transition.py timed out"}, status=504)
            return
        if wav_a is None:
            self._send_json({"error": stderr_a}, status=400)
            return
        if wav_b is None:
            self._send_json({"error": stderr_b}, status=400)
            return

        render_id_a, render_id_b = wav_a.stem, wav_b.stem
        norm_a = normalized_copy(wav_a, render_id_a)
        norm_b = normalized_copy(wav_b, render_id_b)

        pair = [("a", render_id_a, norm_a), ("b", render_id_b, norm_b)]
        random.shuffle(pair)
        comparison_id = uuid.uuid4().hex
        with ab_lock:
            ab_sessions[comparison_id] = {
                "render_a": render_id_a,
                "render_b": render_id_b,
                "presented_order": [pair[0][0], pair[1][0]],
            }
        self._send_json({
            "comparison_id": comparison_id,
            "position_1": f"/out/ab/{pair[0][2].name}",
            "position_2": f"/out/ab/{pair[1][2].name}",
        })

    def _handle_rate(self, body):
        comparison_id = body.get("comparison_id")
        choice = body.get("choice")
        with ab_lock:
            session = ab_sessions.pop(comparison_id, None)
        if session is None:
            self._send_json({"error": "unknown or expired comparison_id"}, status=400)
            return
        if choice == "skip":
            self._send_json({"ok": True, "recorded": False})
            return
        if choice not in ("1", "2"):
            self._send_json({"error": "choice must be '1', '2', or 'skip'"}, status=400)
            return
        position_identity = session["presented_order"][int(choice) - 1]
        entry = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "render_a": session["render_a"],
            "render_b": session["render_b"],
            "presented_order": session["presented_order"],
            "choice": position_identity,
            "note": body.get("note", ""),
        }
        with open(RATINGS_PATH, "a") as f:
            f.write(json.dumps(entry) + "\n")
        self._send_json({"ok": True, "recorded": True})


INDEX_HTML = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>automix</title>
</head>
<body>
<h1>automix</h1>
<nav>
  <button onclick="showPane('library')">Library</button>
  <button onclick="showPane('grid')">Grid check</button>
  <button onclick="showPane('transition')">Transition</button>
  <button onclick="showPane('ab')">A/B</button>
</nav>
<hr>

<section id="pane-library">
  <h2>Library</h2>
  <p>
    <label>Path: <input id="analyze-path" type="text" size="60" placeholder="/path/to/file/or/dir"></label>
    <button onclick="runAnalyze()">Analyze</button>
  </p>
  <pre id="analyze-log" style="background:#eee; padding:0.5em; max-height:200px; overflow:auto;"></pre>
  <table id="library-table" border="1" cellpadding="4">
    <thead><tr><th>Title</th><th>Artist</th><th>BPM</th><th>Key</th><th>Bars</th></tr></thead>
    <tbody></tbody>
  </table>
</section>

<section id="pane-grid" style="display:none">
  <h2>Grid check</h2>
  <p>
    <label>Track: <select id="grid-track"></select></label>
    <label>Start bar: <input id="grid-start-bar" type="number" step="8" value="0"></label>
    <label>Bars: <input id="grid-bars" type="number" value="8"></label>
    <button onclick="runGridCheck()">Render</button>
  </p>
  <p id="grid-segment"></p>
  <p id="grid-error" style="color:darkred; white-space:pre-wrap;"></p>
  <table><tr>
    <td>Click track<br><audio id="grid-click-audio" controls></audio></td>
    <td>Original<br><audio id="grid-plain-audio" controls></audio></td>
  </tr></table>
</section>

<section id="pane-transition" style="display:none">
  <h2>Transition</h2>
  <p>
    <label>A: <select id="trans-a" onchange="suggest()"></select></label>
    <label>A exit bar: <input id="trans-a-exit" type="number" step="8"></label>
  </p>
  <p>
    <label>B: <select id="trans-b" onchange="suggest()"></select></label>
    <label>B entry bar: <input id="trans-b-entry" type="number" step="8"></label>
  </p>
  <p>
    <label>Technique:
      <select id="trans-technique" onchange="suggest()">
        <option value="">auto</option>
        <option value="bass_swap">bass_swap</option>
        <option value="filter_drop">filter_drop</option>
        <option value="echo_cut">echo_cut</option>
        <option value="crossfade">crossfade</option>
      </select>
    </label>
    <label>Bars: <input id="trans-bars" type="number"></label>
    <button onclick="runTransition()">Render</button>
  </p>
  <p id="trans-message"></p>
  <p id="trans-error" style="color:darkred; white-space:pre-wrap;"></p>
  <audio id="trans-audio" controls></audio>
</section>

<section id="pane-ab" style="display:none">
  <h2>A/B</h2>
  <p>
    <label>A: <select id="ab-a"></select></label>
    <label>A exit bar: <input id="ab-a-exit" type="number" step="8"></label>
  </p>
  <p>
    <label>B: <select id="ab-b"></select></label>
    <label>B entry bar: <input id="ab-b-entry" type="number" step="8"></label>
  </p>
  <p>
    <label>Technique 1: <select id="ab-tech-1">
      <option value="bass_swap">bass_swap</option>
      <option value="filter_drop">filter_drop</option>
      <option value="echo_cut">echo_cut</option>
      <option value="crossfade">crossfade</option>
    </select></label>
    <label>Technique 2: <select id="ab-tech-2">
      <option value="bass_swap">bass_swap</option>
      <option value="filter_drop" selected>filter_drop</option>
      <option value="echo_cut">echo_cut</option>
      <option value="crossfade">crossfade</option>
    </select></label>
    <button onclick="startAB()">Start comparison</button>
  </p>
  <p>Controls: press <b>1</b> or <b>2</b> to choose, <b>space</b> to skip.</p>
  <p id="ab-error" style="color:darkred; white-space:pre-wrap;"></p>
  <table><tr>
    <td>Option 1<br><audio id="ab-audio-1" controls></audio></td>
    <td>Option 2<br><audio id="ab-audio-2" controls></audio></td>
  </tr></table>
  <p><label>Note: <input id="ab-note" type="text" size="40"></label></p>
  <p id="ab-status"></p>
</section>

<script>
let library = [];

function showPane(name) {
  for (const p of ['library', 'grid', 'transition', 'ab']) {
    document.getElementById('pane-' + p).style.display = (p === name) ? 'block' : 'none';
  }
}

function containingSegment(track, bar) {
  for (const seg of track.segments) {
    if (bar >= seg.start_bar && bar <= seg.end_bar) return seg.label;
  }
  return null;
}

function snapTo8(el) {
  el.value = Math.round((parseInt(el.value) || 0) / 8) * 8;
}

async function loadLibrary() {
  const res = await fetch('/api/library');
  library = await res.json();

  const tbody = document.querySelector('#library-table tbody');
  tbody.innerHTML = '';
  for (const t of library) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${t.title || ''}</td><td>${t.artist || ''}</td>` +
      `<td>${t.bpm != null ? t.bpm.toFixed(1) : ''}</td><td>${t.camelot || ''}</td><td>${t.bar_count}</td>`;
    const segTr = document.createElement('tr');
    const segTd = document.createElement('td');
    segTd.colSpan = 5;
    segTd.style.fontSize = '0.85em';
    segTd.textContent = t.segments.map(s => `${s.label} bars ${s.start_bar}-${s.end_bar}`).join('  |  ');
    segTr.appendChild(segTd);
    tbody.appendChild(tr);
    tbody.appendChild(segTr);
  }

  for (const selId of ['grid-track', 'trans-a', 'trans-b', 'ab-a', 'ab-b']) {
    const sel = document.getElementById(selId);
    const prev = sel.value;
    sel.innerHTML = '';
    for (const t of library) {
      const opt = document.createElement('option');
      opt.value = t.source_path;
      opt.textContent = `${t.title || t.source_path}${t.artist ? ' - ' + t.artist : ''}`;
      sel.appendChild(opt);
    }
    if (prev) sel.value = prev;
  }
}

async function runAnalyze() {
  const path = document.getElementById('analyze-path').value;
  const log = document.getElementById('analyze-log');
  log.textContent = '';
  const res = await fetch('/api/analyze', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({path}),
  });
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    log.textContent += decoder.decode(value, {stream: true});
    log.scrollTop = log.scrollHeight;
  }
  await loadLibrary();
}

function updateGridSegment() {
  const track = library.find(t => t.source_path === document.getElementById('grid-track').value);
  const bar = parseInt(document.getElementById('grid-start-bar').value) || 0;
  const seg = track ? containingSegment(track, bar) : null;
  document.getElementById('grid-segment').textContent = seg ? `segment: ${seg}` : '';
}

async function runGridCheck() {
  const path = document.getElementById('grid-track').value;
  const start_bar = parseInt(document.getElementById('grid-start-bar').value);
  const bars = parseInt(document.getElementById('grid-bars').value);
  document.getElementById('grid-error').textContent = '';
  for (const [plain, elId] of [[false, 'grid-click-audio'], [true, 'grid-plain-audio']]) {
    const res = await fetch('/api/click', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path, start_bar, bars, plain}),
    });
    const data = await res.json();
    if (!res.ok) {
      document.getElementById('grid-error').textContent = data.error;
      return;
    }
    document.getElementById(elId).src = data.url;
  }
}

async function suggest() {
  const a_path = document.getElementById('trans-a').value;
  const b_path = document.getElementById('trans-b').value;
  if (!a_path || !b_path) return;
  const technique = document.getElementById('trans-technique').value;
  const res = await fetch('/api/suggest', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({a_path, b_path, technique: technique || undefined}),
  });
  if (!res.ok) return;
  const data = await res.json();
  document.getElementById('trans-a-exit').value = data.a_exit_bar;
  document.getElementById('trans-b-entry').value = data.b_entry_bar;
  document.getElementById('trans-bars').value = data.bars;
  if (!technique) {
    document.getElementById('trans-message').textContent = `suggested: ${data.technique} (${data.reason})`;
  }
}

async function runTransition() {
  const body = {
    a_path: document.getElementById('trans-a').value,
    b_path: document.getElementById('trans-b').value,
    a_exit_bar: parseInt(document.getElementById('trans-a-exit').value) || undefined,
    b_entry_bar: parseInt(document.getElementById('trans-b-entry').value) || undefined,
    technique: document.getElementById('trans-technique').value || undefined,
    bars: parseInt(document.getElementById('trans-bars').value) || undefined,
  };
  document.getElementById('trans-error').textContent = '';
  document.getElementById('trans-message').textContent = 'rendering...';
  const res = await fetch('/api/transition', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    document.getElementById('trans-message').textContent = '';
    document.getElementById('trans-error').textContent = data.error;
    return;
  }
  document.getElementById('trans-message').textContent = data.message;
  document.getElementById('trans-audio').src = data.url;
}

let currentComparison = null;

async function startAB() {
  const body = {
    a_path: document.getElementById('ab-a').value,
    b_path: document.getElementById('ab-b').value,
    a_exit_bar: parseInt(document.getElementById('ab-a-exit').value) || undefined,
    b_entry_bar: parseInt(document.getElementById('ab-b-entry').value) || undefined,
    technique_a: document.getElementById('ab-tech-1').value,
    technique_b: document.getElementById('ab-tech-2').value,
  };
  document.getElementById('ab-error').textContent = '';
  document.getElementById('ab-status').textContent = 'rendering...';
  const res = await fetch('/api/ab', {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    document.getElementById('ab-status').textContent = '';
    document.getElementById('ab-error').textContent = data.error;
    return;
  }
  currentComparison = data.comparison_id;
  document.getElementById('ab-audio-1').src = data.position_1;
  document.getElementById('ab-audio-2').src = data.position_2;
  document.getElementById('ab-status').textContent = 'ready';
}

async function rate(choice) {
  if (!currentComparison) return;
  const note = document.getElementById('ab-note').value;
  const id = currentComparison;
  currentComparison = null;
  await fetch('/api/rate', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({comparison_id: id, choice, note}),
  });
  document.getElementById('ab-note').value = '';
  document.getElementById('ab-status').textContent = choice === 'skip' ? 'skipped' : `recorded: ${choice}`;
  await startAB();
}

document.addEventListener('keydown', (e) => {
  if (document.getElementById('pane-ab').style.display === 'none') return;
  if (document.activeElement && document.activeElement.tagName === 'INPUT') return;
  if (e.key === '1') rate('1');
  else if (e.key === '2') rate('2');
  else if (e.key === ' ') { e.preventDefault(); rate('skip'); }
});

document.getElementById('grid-track').addEventListener('change', updateGridSegment);
document.getElementById('grid-start-bar').addEventListener('input', () => { snapTo8(document.getElementById('grid-start-bar')); updateGridSegment(); });

loadLibrary();
</script>
</body>
</html>
"""


def main():
    server = ThreadingHTTPServer(("127.0.0.1", config.PORT), Handler)
    print(f"http://localhost:{config.PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
