# Melodist

**Open-source audio-to-musical-understanding engine — "Whisper for musical ideas."**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20|%203.12%20|%203.13-blue.svg)](pyproject.toml)
[![CPU-First ONNX](https://img.shields.io/badge/runtime-100%25%20local%20CPU%20ONNX-emerald.svg)](#architecture)

Melodist turns raw human musical recordings—a hummed melody, a whistled tune, or strummed guitar/piano chords—into **clean, structured, constructive musical understanding** that music apps and LLMs can immediately build on:

- **Layered Musical IR (JSON):** Key (plus Camelot wheel), tuning deviation (`¢`), tempo, time signature, beat grid, chord progression with **Roman numerals & harmonic functions** (`vi – IV – I – V`), repeating **progression loop detection**, **diatonic HMM chord suggestions** for monophonic hums, melodic profile, and **non-destructive dual-layer notes** (preserving both raw human timing/cents deviation and constructively quantized musical intent).
- **Standard MIDI (`.mid`):** Multi-track Type-1 MIDI with conductor tempo/key/chord markers, performance track, and beat-synchronized chord track.
- **LLM-Ready Lead Sheet & ABC Notation:** Compact, token-efficient musical summary + valid ABC notation (with key-signature & per-bar accidental tracking) designed to drop directly into an AI songwriting prompt or downstream arrangement engine.
- **100% Local & Fast on CPU:** Powered by lightweight ONNX models (**SwiftF0** + **Spotify Basic Pitch ONNX**, ~225 KB) and Chordino-inspired tuning/bass-chroma + Circle-of-Fifths HMM post-processing. Zero GPU, zero PyTorch/TensorFlow bloat, zero cloud API keys. Runs at **22x–40x real-time** on a laptop CPU.

---

## 30-Second Quickstart

### Install
```bash
# With uv (recommended)
uv pip install melodist

# Or with optional local HTTP API + web playground
uv pip install "melodist[server]"
```
*(Requires Python 3.11–3.13. Install `ffmpeg` if you want to decode `.mp3`, `.m4a`, `.webm`, or `.aac` files in addition to `.wav`/`.flac`/`.ogg`.)*

### CLI Usage
```bash
# Print an LLM-ready musical lead sheet to stdout
melodist analyze idea.wav

# Pipe structured Musical IR JSON directly into another tool
melodist analyze hum.m4a --source voice --cleanup balanced --format json

# Pipe audio via stdin (FFmpeg-style) into JSON
cat hum.wav | melodist analyze - --format json

# Export JSON + MIDI + ABC + Lead Sheet for one or many files (batch mode)
melodist analyze take1.mp3 take2.wav --format all --out-dir ./out

# Launch the local HTTP API & interactive browser playground (mic record + piano roll + synth playback)
melodist serve --open

# Check local dependencies & cached ONNX models
melodist doctor
```

### Python SDK
```python
import melodist

result = melodist.analyze(
    "idea.wav",           # Also accepts raw bytes or (numpy.ndarray, sample_rate)
    source="auto",        # "auto" | "voice" | "instrument"
    cleanup="balanced",   # "raw" | "balanced" | "strict"
    key=None,             # optional override, e.g. "Am" or "C:major"
    bpm=None,             # optional override, e.g. 120.0
)

print(result.musical_context.key.label)   # "C major"
print(result.musical_context.tempo_bpm)   # 118.0
print([c.symbol for c in result.chords])  # ["Am", "F", "C", "G"]

# Export to all formats
print(result.to_lead_sheet())
result.to_json("idea.json")
result.to_midi("idea.mid")
abc_text = result.to_abc()
```

### Local HTTP API (for JS / Swift / Go / Mobile Apps)
Start the server with `melodist serve` (or via Docker) and call it from any language:

```bash
# Analyze audio -> Musical IR JSON + ABC + Lead Sheet
curl -X POST http://127.0.0.1:8000/v1/analyze \
  -F "file=@idea.wav" \
  -F "source=auto" \
  -F "cleanup=balanced"

# Analyze audio -> Standard MIDI binary directly
curl -X POST http://127.0.0.1:8000/v1/analyze/midi \
  -F "file=@idea.wav" \
  -o idea.mid
```

Open `http://127.0.0.1:8000/` in your browser for the built-in **zero-build local playground**—record directly from your microphone or drop a file, inspect the detected piano roll and chords, play back the extracted synth to A/B against your recording, and copy/download the Lead Sheet, ABC, JSON, or MIDI.

---

## Architecture

```text
Audio File / Bytes / NumPy Array
   │
   ▼
1. Ingestion & Preprocessing   (soundfile + ffmpeg fallback -> mono 22050 Hz, normalize, trim)
   │
   ▼
2. Source Router               (HPSS harmonic chroma + polyphony/transient heuristics)
   ├── voice ──────► 3a. SwiftF0 ONNX (~180x RTF) + pYIN fallback + vibrato/octave/breath cleanup
   └── instrument ─► 3b. Spotify Basic Pitch ONNX (225 KB, CPU) + CQT fallback
   │
   ▼
4. Rhythm & Beat Grid          (note-reinforced onset envelope -> tempo, beats, downbeats, meter)
   │
   ▼
5. Key & Scale Estimator       (weighted pitch-class histogram + harmonic chroma -> Krumhansl/Temperley)
   │
   ▼
6. Chord Recognizer            (beat-sync chroma + note fusion -> non-chord-penalized templates + Viterbi HMM + polyphony gate)
   │
   ▼
7. Constructive Post-Processor (dual-layer raw + quantized notes, skyline melody/harmony tagging, phrasing)
   │
   ▼
8. Exporters                   (Musical IR JSON v1.0 | Standard MIDI .mid | ABC Notation | LLM Lead Sheet)
```

---

## Layered Musical IR (`schema_version: "1.0"`)

Every note preserves **both** the raw human performance and the constructively cleaned musical intent:

```json
{
  "schema_version": "1.0",
  "meta": {
    "source_detected": "voice",
    "is_polyphonic": false,
    "cleanup_preset": "balanced",
    "duration_sec": 4.0,
    "backends": { "pitch": "swift_f0", "rhythm": "librosa_beat_track", "key": "krumhansl_chroma", "chords": "none" }
  },
  "musical_context": {
    "key": { "root": "C", "mode": "major", "confidence": 0.93 },
    "tempo_bpm": 117.5,
    "time_signature": "4/4"
  },
  "notes": [
    {
      "id": 1,
      "role": "melody",
      "confidence": 0.94,
      "raw": { "start_sec": 0.02, "end_sec": 0.45, "midi_float": 60.14, "cents_offset": 14.0 },
      "quantized": { "start_beat": 0.0, "duration_beats": 1.0, "bar": 1, "beat": 1.0, "midi": 60, "note_name": "C4" }
    }
  ],
  "chords": [],
  "phrases": [{ "index": 1, "start_bar": 1, "end_bar": 2, "note_ids": [1, 2, 3, 4] }]
}
```

---

## Benchmarks (Apple Silicon M-Series CPU, 100% Local)

Measured via `PYTHONPATH=. python scripts/eval_real_audio.py`:

| Clip | Type | Duration | CPU Runtime | Speed | Key / Chords |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `trumpet` | Solo horn melody | 5.3 s | **0.13 s** | **40.5x RTF** | F minor, 14 notes, 0 hallucinated chords |
| `brahms` | String orchestra (G minor) | 45.8 s | **1.73 s** | **26.4x RTF** | G minor (`Gm – Cm – Gm – D – Gm`) |
| `pistachio` | Solo ragtime piano | 70.8 s | **2.76 s** | **25.6x RTF** | D minor / F major (`Bbmaj7 – C7 – F – Gm7 – C7`) |
| `fishin` | Acoustic folk guitar + vocal | 133.0 s | **5.93 s** | **22.4x RTF** | Bb major (`Bb – Eb – Bb – Cm7`) |
| Messy hum (synth) | ±30¢ detune + vibrato + noise | 5.5 s | **0.15 s** | **36x RTF** | 100% note recall, exact key, 0 chords |
| Pop & Jazz progressions | `C–G–Am–F`, `Dm7–G7–Cmaj7–Am7` | 8–10 s | **0.35 s** | **25x RTF** | 100% exact chord & root accuracy |

---

## Docker

```bash
docker build -t melodist .
docker run -p 8000:8000 melodist
```

---

## Development

```bash
git clone https://github.com/TSCODEWORK/melodist.git
cd melodist
uv venv --python 3.12
uv pip install -e ".[all]"

# Run tests & linter
.venv/bin/pytest -v
.venv/bin/ruff check src tests

# Run real-world + synthetic benchmark suite
PYTHONPATH=. .venv/bin/python scripts/eval_real_audio.py
```

---

## License & Attributions

Melodist is released under the [MIT License](LICENSE). Third-party open-source models and libraries (including Spotify's Apache-2.0 Basic Pitch ONNX weights and MIT-licensed SwiftF0) are credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
