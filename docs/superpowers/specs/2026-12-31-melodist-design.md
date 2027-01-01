# Melodist — Design Document

**Date:** 2026-12-31
**Package / CLI Name:** `melodist`
**License:** MIT *(agent call)*
**Status:** Approved — Proceeding to implementation & recursive evaluation loop

---

## 1. Intent & Why

App developers building AI music tools, songwriting assistants, or creative audio apps currently hit a wall at the very first step: turning a messy human musical idea—a hummed melody, a whistled tune, or a few strummed guitar chords recorded on a phone or laptop mic—into clean, structured musical data that downstream code or LLMs can actually build on.

Raw audio-to-MIDI trackers already exist, but they output noisy, off-grid note streams full of pitch drift, vibrato splits, overtone artifacts, and no harmonic or rhythmic context. **Melodist** fills the same role for music that **Whisper** fills for speech and **FFmpeg** fills for media: a 100% local, open-source, CPU-friendly developer engine that takes raw musical audio in and produces **constructive musical understanding** out—key, tempo, beat grid, cleaned melody notes, chord progressions, phrase structure, MIDI, and an LLM-ready lead sheet—while preserving the raw human performance underneath.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Constructive musical understanding:** Transform messy solo vocal (humming, whistling, singing) and solo instrument (acoustic/electric guitar, piano) recordings into structured, musically coherent representations.
- **Non-destructive dual-layer output:** Preserve *both* the raw human performance (exact timestamps, raw pitch/cents deviation, confidence scores) and the cleaned, quantized musical intent.
- **Developer-first ergonomics:** Usable in under 30 seconds as a Python library (`import melodist`), a CLI (`melodist analyze`), a local HTTP API (`melodist serve`), and a minimal local web playground for recording/testing.
- **100% local & CPU-friendly:** Fast, offline execution on standard laptop CPUs (Apple Silicon, x86_64) with zero cloud API keys required.
- **Modular & extensible:** Clean stage interfaces so contributors can swap in heavier GPU models (e.g., PyTorch F0, neural chord models, or source separation) as optional extras later without breaking the public API or output schema.

### Non-Goals (v1)
- **Song generation, arrangement, or audio synthesis:** Melodist is strictly an analysis and understanding engine; turning its output into a full song is left to the app developer.
- **Real-time low-latency streaming:** v1 is clip/file-based so the engine can inspect the full take to infer global key, tempo, and phrasing accurately.
- **Simultaneous voice + instrument separation:** Handling singing and guitar recorded together in one track is deferred to a future optional source-separation stage.
- **Full studio mix / multi-instrument transcription:** Not designed for drums, bass, vocals, and synths mixed together.
- **DAW plugins (VST/AU) or hosted cloud SaaS:** Strictly a local open-source developer tool.

### Anti-Goals
- **Heavy ML bloat in defaults:** Requiring multi-GB PyTorch or TensorFlow installs or a GPU just to run `melodist analyze` would defeat the lightweight Whisper/FFmpeg positioning.
- **Destructive quantization:** Silently snapping everything to a rigid grid and throwing away raw timing/pitch/confidence breaks apps that want expressive nuance or custom quantization.
- **Hallucinated chords on monophonic voice:** Presenting guessed chords as "detected" when the user only hummed a single melody line misleads downstream apps.
- **Opaque outputs:** Returning raw note dumps without confidence scores or metadata forces every developer to rebuild basic MIR heuristics.

---

## 3. Constraints & Target Environment

- **Runtime:** Python `3.11`–`3.12` (managed via `uv`; pinned away from Python 3.15 so prebuilt wheels for `onnxruntime`, `numpy`, `scipy`, and `librosa` install cleanly).
- **Audio decoding:** `soundfile` for uncompressed formats (`.wav`, `.flac`, `.ogg`) with automatic fallback to `ffmpeg` subprocess for `.mp3`, `.m4a`, `.webm`, `.aac`, etc.
- **Internal audio format:** Mono `float32` PCM resampled to `22050 Hz`.
- **Clip duration:** Optimized for 5–60 second musical ideas; supports clips from 1 second up to 5 minutes (HTTP API default cap: 25 MB / 5 minutes).
- **Model management:** Lightweight ONNX weights (Basic Pitch ONNX, ~17 MB) cached locally in `~/.cache/melodist` (configurable via `MELODIST_CACHE_DIR`), downloaded once on first instrument analysis with SHA-256 verification and clear progress output.

---

## 4. Approaches Considered

| Approach | Summary | Tradeoffs | Verdict |
| :--- | :--- | :--- | :--- |
| **A. Modular Hybrid Pipeline (DSP + Lightweight ONNX + Musical Post-Processing)** | `pYIN` + vocal cleanup for monophonic voice; Basic Pitch ONNX (~17 MB, CPU) + beat-aligned chroma HMM for solo instruments; deep constructive quantization, key/tempo/phrase engine, and multi-format exporters. | Small install footprint, 100% local & fast on CPU, strong on both humming and guitar/piano, clean plugin points for future GPU backends. Slightly lower ceiling on heavily distorted/dense mixes than giant GPU stacks. | **Selected** |
| **B. Pure Classical DSP (Zero ML)** | `numpy`/`scipy`/`librosa` only (pYIN + CQT spectral peak-picking + chroma HMM). | Zero model downloads, instant startup, deterministic. Polyphonic guitar/piano transcription suffers from harmonic overtone false positives. | Rejected |
| **C. PyTorch-First Heavy Neural Stack** | `torchaudio`, `torchcrepe`/RMVPE, neural beat/chord models, `Demucs`. | Higher accuracy ceiling on complex mixes, but multi-GB installs, slow CPU inference, and cross-platform friction hurt drop-in adoption. | Rejected for v1 (possible optional extra later) |

---

## 5. System Architecture & Pipeline

Melodist processes an audio clip through a deterministic, staged pipeline. Each stage consumes and enriches a typed context object and exposes a protocol/interface so backends can be swapped cleanly.

```
Audio File / Bytes
   │
   ▼
1. Ingestion & Preprocessing (decode -> mono 22050Hz -> normalize -> trim leading/trailing silence)
   │
   ▼
2. Source Router (auto-detect or user hint: "voice" | "instrument")
   ├── voice ──────► 3a. Monophonic Pitch & Note Extractor (pYIN + vibrato/octave/breath cleanup)
   └── instrument ─► 3b. Polyphonic Note Extractor (Basic Pitch ONNX)
   │
   ▼
4. Rhythm & Grid Estimator (tempo BPM, beat positions, downbeats, time signature)
   │
   ▼
5. Key & Scale Estimator (weighted pitch-class + chroma profile matching -> primary + top candidates)
   │
   ▼
6. Chord Recognizer (instrument path: beat-aligned CQT chroma + note pitch classes -> template + HMM Viterbi)
   │
   ▼
7. Constructive Post-Processor (dual-layer raw + quantized notes, scale/grid cleanup, phrase segmentation)
   │
   ▼
8. Exporters (Musical IR JSON | Standard MIDI .mid | LLM-Ready Lead Sheet & ABC Notation)
```

### Stage Details

1. **Ingestion & Preprocessing**
   - Decodes audio to mono `22050 Hz` `float32`.
   - Removes DC offset, applies peak normalization, and records leading/trailing silence trim offsets so timestamps remain accurate to the original file.
   - Computes basic signal quality metadata (duration, RMS level, clipping warning, SNR estimate).

2. **Source Router (`auto` | `voice` | `instrument`)**
   - When `source="auto"`, classifies whether the clip is primarily monophonic voice (hum/whistle/sing) or polyphonic instrument (guitar/piano) using lightweight spectral/harmonic features (e.g., harmonic-to-percussive energy ratio, active simultaneous pitch count from a fast chroma/peak check, spectral flux).
   - Returns `detected_source` (`"voice"` or `"instrument"`) and `source_confidence` in metadata. Users can always override with `source="voice"` or `source="instrument"`.

3. **Pitch & Note Extraction**
   - **Voice Backend (`pyin`, default for `voice`):**
     - Runs `librosa.pyin` across `C2–C7` (`65–2093 Hz`, covering low humming through high whistling).
     - Segments voiced frames into discrete note candidates using onset/pitch-jump detection and voicing probability.
     - Applies constructive vocal cleanup: median pitch smoothing to absorb vibrato without splitting notes, octave-jump error correction against local pitch context, and short breath/click filtering (`< 60 ms`).
   - **Instrument Backend (`basic_pitch_onnx`, default for `instrument`):**
     - Runs Spotify's Basic Pitch ONNX model via `onnxruntime` on CPU (no TensorFlow/PyTorch dependency).
     - Extracts polyphonic note events `(start_sec, end_sec, midi_pitch, velocity, confidence)` with onset/frame thresholds tuned for acoustic guitar and piano.
     - Also retains a clean melody-line extraction (top-voice / skyline heuristic) if needed alongside full polyphonic notes.

4. **Tempo, Beat Grid & Time Signature**
   - Uses onset strength envelope + `librosa.beat.beat_track` (with configurable `--bpm` hint and half/double-time clamping to `60–180 BPM` unless overridden).
   - Estimates beat positions (`beats[]`) and bar downbeats (`downbeats[]`). Defaults to `4/4` time signature unless strong `3/4` accent periodicity is detected (overridable via `--time-signature`).
   - If the clip is very short or rubato (low beat periodicity), sets low `tempo_confidence` and falls back to a sensible default tempo (`120 BPM`) while clearly flagging it in the IR.

5. **Key & Scale Estimation**
   - Combines duration- and confidence-weighted pitch-class histograms from extracted notes with CQT chroma energy.
   - Scores against Krumhansl-Schmuckler / Temperley major and minor key profiles.
   - Outputs primary key (`root`, `mode`, `confidence`) plus `candidates` (top 3 keys with scores) so downstream apps can handle relative major/minor ambiguity. Overridable via `--key`.

6. **Chord Recognition**
   - **Instrument clips:** Computes beat-synchronous CQT chroma combined with extracted polyphonic note pitch classes. Matches against chord templates (`maj`, `min`, `7`, `maj7`, `min7`, `sus2`, `sus4`, `dim`, `aug`, `N`) and decodes with a Viterbi HMM (self-transition bias favoring bar/beat-aligned chord changes). Outputs `ChordEvent`s with `symbol` (e.g., `"Am7"`, `"G"`), `root`, `quality`, timing in seconds and bar/beat, and `confidence`.
   - **Voice clips:** Leaves `chords` empty (`[]`) by default so monophonic humming never fabricates "detected" chords.

7. **Constructive Musical Post-Processor**
   - Controlled by `cleanup` preset:
     - `raw`: No pitch or timing snapping (quantized fields mirror raw values rounded to nearest MIDI/grid for schema consistency, with `quantized=False` flag).
     - `balanced` *(default)*: Quantizes note onsets/durations to a `1/16` beat grid, gently snaps off-pitch notes (within ±45 cents or low-confidence passing glitches) toward the detected key/scale, and merges micro-glides or accidental re-triggers.
     - `strict`: Snaps firmly to `1/8`–`1/16` grid and strictly constrains melody notes to the detected scale.
   - **Non-destructive dual layer:** Every `NoteEvent` retains both its `raw` performance data (`start_sec`, `end_sec`, `midi_float`, `cents_offset`) and its `quantized` musical intent (`start_beat`, `duration_beats`, `bar`, `beat`, `midi`, `note_name`).
   - **Phrase Segmentation:** Groups notes into musical phrases using silence gaps (≥ 1 beat), bar multiples (4/8 bars), and cadence rests, giving downstream apps natural musical chunks.

8. **Exporters**
   - **Musical IR (JSON):** Versioned Pydantic v2 schema (`schema_version: "1.0"`).
   - **Standard MIDI (`.mid`):** Built with `mido` (pure Python, zero heavy deps). Contains tempo/time-signature/key-signature meta events, a cleaned melody/note track, and (when present) a cleanly voiced chord track.
   - **LLM-Ready Lead Sheet & ABC Notation:**
     - `to_abc()`: Valid ABC notation string (`X:1`, `M:`, `L:`, `Q:`, `K:`, bar lines, chord annotations `"Am"`, note lengths) ready for ABC renderers or LLMs.
     - `to_lead_sheet()`: Compact, token-efficient plain-text/Markdown summary designed specifically to drop into an LLM prompt (metadata header, bar-by-bar chord progression, phrase-by-phrase melody notes & rhythm, performance notes/confidence warnings, and embedded ABC block).

---

## 6. Layered Musical IR Schema (Overview)

Top-level JSON structure returned by `melodist.analyze(...)`:

```json
{
  "schema_version": "1.0",
  "meta": {
    "source_requested": "auto",
    "source_detected": "voice",
    "source_confidence": 0.91,
    "cleanup_preset": "balanced",
    "duration_sec": 12.4,
    "sample_rate": 22050,
    "warnings": []
  },
  "musical_context": {
    "key": { "root": "A", "mode": "minor", "confidence": 0.84, "candidates": [] },
    "tempo_bpm": 108.0,
    "tempo_confidence": 0.79,
    "time_signature": "4/4",
    "beats_sec": [0.42, 0.97, 1.53],
    "downbeats_sec": [0.42, 2.64]
  },
  "notes": [
    {
      "id": 1,
      "role": "melody",
      "confidence": 0.88,
      "velocity": 84,
      "raw": { "start_sec": 0.44, "end_sec": 0.95, "midi_float": 69.18, "cents_offset": 18.0 },
      "quantized": { "start_beat": 0.0, "duration_beats": 1.0, "bar": 1, "beat": 1.0, "midi": 69, "note_name": "A4" }
    }
  ],
  "chords": [
    {
      "symbol": "Am",
      "root": "A",
      "quality": "minor",
      "start_sec": 0.42,
      "end_sec": 2.64,
      "bar": 1,
      "beat": 1.0,
      "duration_beats": 4.0,
      "confidence": 0.82
    }
  ],
  "phrases": [
    { "index": 1, "start_bar": 1, "end_bar": 4, "note_ids": [1, 2, 3], "chord_symbols": ["Am", "F", "C", "G"] }
  ]
}
```

---

## 7. Public Interfaces & Developer Experience

### Python SDK
```python
import melodist

result = melodist.analyze(
    "idea.wav",
    source="auto",        # "auto" | "voice" | "instrument"
    cleanup="balanced",   # "raw" | "balanced" | "strict"
    key=None,             # optional hint, e.g. "C:major"
    bpm=None,             # optional hint, e.g. 120.0
)

print(result.to_lead_sheet())
result.to_json("idea.json")
result.to_midi("idea.mid")
abc_str = result.to_abc()
```
Also accepts raw `bytes` or a `(numpy.ndarray, sample_rate)` tuple so developers can plug it directly into in-memory audio pipelines without temp files.

### CLI (`melodist`)
- `melodist analyze <audio_file> [--source auto|voice|instrument] [--cleanup raw|balanced|strict] [--key KEY] [--bpm BPM] [--time-signature 4/4] [--format json,midi,leadsheet,abc] [--out-dir DIR]`
  - Prints lead sheet or JSON to stdout when `--out-dir` is omitted (pipe-friendly, like FFmpeg/Whisper), or writes requested artifact files to `--out-dir`.
- `melodist serve [--host 127.0.0.1] [--port 8000] [--open]`
  - Starts the FastAPI server and serves the local web playground at `/`.
- `melodist doctor`
  - Verifies `ffmpeg`, `onnxruntime`, Python version, and cached model weights.

### Local HTTP API (FastAPI)
- `GET /health` — liveness + loaded backend/model info.
- `POST /v1/analyze` — `multipart/form-data` audio upload + options (`source`, `cleanup`, `key`, `bpm`, `time_signature`, `include_abc`, `include_lead_sheet`). Returns Musical IR JSON (with optional `abc` and `lead_sheet` fields).
- `POST /v1/analyze/midi` — same inputs, returns `audio/midi` binary directly.
- `GET /` — serves the bundled minimal web playground.

### Minimal Local Web Playground
- Bundled as static HTML/CSS/vanilla JS inside the Python package (zero Node.js build/runtime dependency for users).
- **Input:** Record directly from browser mic (`MediaRecorder`) or drag-and-drop any audio file.
- **Controls:** Source (`Auto` / `Voice` / `Instrument`), Cleanup (`Raw` / `Balanced` / `Strict`), optional Key & BPM overrides.
- **Output Inspector:**
  - Musical summary bar (Detected Source, Key, BPM, Time Signature, Confidence).
  - Visual piano roll + chord progression strip aligned to bars/beats.
  - Built-in Web Audio synth playback of the extracted notes/chords (plus toggle to A/B against the original recording).
  - Tabbed output panels for **LLM Lead Sheet**, **ABC Notation**, and **Musical IR JSON**, with one-click Copy and Download (`.mid`, `.json`).

---

## 8. Testing & Verification Strategy

- **Zero copyrighted audio in repo:** All automated tests use deterministic, programmatically synthesized audio fixtures (clean & detuned/vibrato vocal-like sine/formant melodies, off-beat melodies, and plucked/piano-like polyphonic chord progressions with known ground-truth notes, keys, BPMs, and chords).
- **Unit tests:** Every pipeline stage (ingestion, source routing, voice F0, instrument ONNX, tempo/beat tracking, key estimation, chord HMM, constructive quantizer, phrase segmentation, and JSON/MIDI/ABC/Lead-Sheet exporters).
- **Integration tests:** End-to-end CLI invocation, FastAPI endpoints (`/health`, `/v1/analyze`, `/v1/analyze/midi`), and MIDI round-trip validation.

---

## 9. Agent Calls & Decisions Left to the Builder

### Decisions Made by Agent (Confirm or Override)
- **License:** MIT (standard for Whisper/FFmpeg-style developer libraries).
- **Monophonic voice chords:** Left empty (`[]`) by default rather than fabricating chords that weren't played.
- **Web playground stack:** Bundled vanilla HTML/CSS/JS served by FastAPI so `pip install melodist && melodist serve` requires zero Node.js tooling.
- **MIDI library:** `mido` (pure Python, lightweight) over heavier alternatives.
- **Audio decode fallback:** `soundfile` primary + `ffmpeg` subprocess fallback for broad format support.

### Left to the Builder
- Exact internal package module hierarchy under `src/melodist/`.
- Exact DSP/heuristic tuning constants (silence thresholds, vibrato smoothing window, HMM transition probabilities, source classifier thresholds), tuned against synthetic and real test recordings.
- Exact visual layout and styling of the local web playground.
- `pyproject.toml`, `uv.lock`, and optional dependency extras (`[server]`, `[dev]`).
