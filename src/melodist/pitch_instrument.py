"""Polyphonic instrument note extraction via Spotify Basic Pitch ONNX (CPU-only)."""

from __future__ import annotations

import threading
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort

from melodist.models import get_basic_pitch_model_path
from melodist.pitch_voice import ExtractedNote

# Basic Pitch ICASSP 2022 constants
BP_SAMPLE_RATE = 22050
BP_FFT_HOP = 256
BP_WINDOW_SAMPLES = 43844  # 172 frames
BP_FRAMES_PER_WINDOW = 172
BP_OVERLAP_FRAMES = 30
BP_OVERLAP_SAMPLES = BP_OVERLAP_FRAMES * BP_FFT_HOP
BP_HOP_SAMPLES = BP_WINDOW_SAMPLES - BP_OVERLAP_SAMPLES
BP_MIDI_OFFSET = 21  # A0 = MIDI 21, 88 piano keys (21..108)
BP_FRAME_RATE = BP_SAMPLE_RATE / BP_FFT_HOP  # ~86.1328 Hz
BP_MAX_BATCH = 16

_BP_SESSION: ort.InferenceSession | None = None
_BP_SESSION_PATH: Path | None = None
_BP_LOCK = threading.Lock()


def _get_bp_session(model_path: Path) -> ort.InferenceSession:
    global _BP_SESSION, _BP_SESSION_PATH
    with _BP_LOCK:
        if _BP_SESSION is None or _BP_SESSION_PATH != model_path:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            _BP_SESSION = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _BP_SESSION_PATH = model_path
        return _BP_SESSION


def _run_basic_pitch_onnx(
    y: np.ndarray,
    sr: int,
    model_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run windowed Basic Pitch ONNX inference and stitch overlap-trimmed outputs.

    Returns (onsets [T, 88], frames [T, 88], contours [T, 264]).
    """
    if sr != BP_SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=BP_SAMPLE_RATE)
    y = np.asarray(y, dtype=np.float32)

    half_overlap_samples = BP_OVERLAP_SAMPLES // 2
    y_padded = np.concatenate([np.zeros(half_overlap_samples, dtype=np.float32), y])

    # Slice into overlapping windows of length BP_WINDOW_SAMPLES
    windows: list[np.ndarray] = []
    pos = 0
    while pos < len(y_padded):
        chunk = y_padded[pos : pos + BP_WINDOW_SAMPLES]
        if len(chunk) < BP_WINDOW_SAMPLES:
            chunk = np.pad(chunk, (0, BP_WINDOW_SAMPLES - len(chunk)))
        windows.append(chunk)
        if pos + BP_WINDOW_SAMPLES >= len(y_padded):
            break
        pos += BP_HOP_SAMPLES

    sess = _get_bp_session(model_path)
    inp_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]

    # Run in bounded mini-batches to keep CPU RAM low on long (e.g. 5-min) clips
    onset_chunks: list[np.ndarray] = []
    frame_chunks: list[np.ndarray] = []
    contour_chunks: list[np.ndarray] = []
    for i in range(0, len(windows), BP_MAX_BATCH):
        batch = np.stack(windows[i : i + BP_MAX_BATCH], axis=0)[..., np.newaxis]
        raw_outs = sess.run(None, {inp_name: batch})
        out_map = dict(zip(out_names, raw_outs, strict=False))
        onset_chunks.append(out_map["StatefulPartitionedCall:2"])
        frame_chunks.append(out_map["StatefulPartitionedCall:1"])
        contour_chunks.append(out_map["StatefulPartitionedCall:0"])

    onsets_w = np.concatenate(onset_chunks, axis=0)
    frames_w = np.concatenate(frame_chunks, axis=0)
    contours_w = np.concatenate(contour_chunks, axis=0)

    half_ov = BP_OVERLAP_FRAMES // 2
    trim_end = BP_FRAMES_PER_WINDOW - half_ov

    def _stitch(arr: np.ndarray) -> np.ndarray:
        # Discard half_ov frames from start and end of each window
        trimmed = arr[:, half_ov:trim_end, :]
        stitched = trimmed.reshape(-1, arr.shape[-1])
        expected_frames = int(np.ceil(len(y) * BP_FRAME_RATE / BP_SAMPLE_RATE)) + 1
        return stitched[:expected_frames]

    return _stitch(onsets_w), _stitch(frames_w), _stitch(contours_w)


def _decode_basic_pitch_notes(
    onsets: np.ndarray,
    frames: np.ndarray,
    contours: np.ndarray,
    *,
    trim_offset_sec: float = 0.0,
    onset_thresh: float = 0.45,
    frame_thresh: float = 0.30,
    min_note_frames: int = 5,
    energy_tol: int = 11,
) -> list[ExtractedNote]:
    """Decode Basic Pitch onset/frame/contour matrices into ExtractedNote events."""
    n_frames, n_pitches = frames.shape
    if n_frames == 0:
        return []

    remaining_energy = frames.copy()
    notes: list[ExtractedNote] = []

    # Find local maxima in onsets above onset_thresh
    # Compare each frame to its immediate temporal neighbors
    onset_peaks = np.zeros_like(onsets, dtype=bool)
    if n_frames >= 3:
        onset_peaks[1:-1] = (
            (onsets[1:-1] >= onset_thresh)
            & (onsets[1:-1] >= onsets[:-2])
            & (onsets[1:-1] >= onsets[2:])
        )
    onset_peaks[0] = onsets[0] >= onset_thresh

    peak_coords = np.argwhere(onset_peaks)
    # Process in reverse chronological order (matching Basic Pitch's greedy energy consumption)
    # or sorted by onset strength descending so strongest notes claim energy cleanly
    peak_coords = sorted(
        peak_coords,
        key=lambda rc: (-int(rc[0]), -float(onsets[rc[0], rc[1]])),
    )

    for start_f, pitch_idx in peak_coords:
        start_f = int(start_f)
        pitch_idx = int(pitch_idx)

        # Trace forward while frame activation remains above frame_thresh
        end_f = start_f + 1
        below_count = 0
        while end_f < n_frames:
            if remaining_energy[end_f, pitch_idx] >= frame_thresh:
                below_count = 0
            else:
                below_count += 1
                if below_count > energy_tol:
                    end_f -= below_count - 1
                    break
            end_f += 1

        # Trim trailing frames below threshold
        while end_f > start_f + 1 and remaining_energy[end_f - 1, pitch_idx] < frame_thresh:
            end_f -= 1

        if (end_f - start_f) < min_note_frames:
            continue

        # Compute amplitude/confidence from frame activations
        seg_probs = frames[start_f:end_f, pitch_idx]
        amp = float(np.mean(seg_probs))
        onset_prob = float(onsets[start_f, pitch_idx])
        conf = float(np.clip(0.55 * amp + 0.45 * onset_prob, 0.1, 0.99))

        # Estimate fine fractional MIDI pitch from 3-bin-per-semitone contour
        c_center = pitch_idx * 3 + 1
        c_lo = max(0, c_center - 1)
        c_hi = min(contours.shape[1], c_center + 2)
        contour_slice = contours[start_f:end_f, c_lo:c_hi]
        bins = np.arange(c_lo, c_hi, dtype=np.float64) - c_center
        weights = np.sum(contour_slice, axis=0)
        if float(np.sum(weights)) > 1e-6:
            offset_semitones = float(np.sum(bins * weights) / np.sum(weights)) / 3.0
        else:
            offset_semitones = 0.0

        midi_float = float(BP_MIDI_OFFSET + pitch_idx) + float(np.clip(offset_semitones, -0.45, 0.45))

        # Consume energy in this pitch and immediate neighbors to prevent double-triggers
        remaining_energy[start_f:end_f, pitch_idx] = 0.0
        if pitch_idx > 0:
            remaining_energy[start_f:end_f, pitch_idx - 1] *= 0.5
        if pitch_idx + 1 < n_pitches:
            remaining_energy[start_f:end_f, pitch_idx + 1] *= 0.5

        start_sec = float(start_f / BP_FRAME_RATE) + trim_offset_sec
        end_sec = float(end_f / BP_FRAME_RATE) + trim_offset_sec
        velocity = int(np.clip(round(35 + amp * 85), 25, 125))

        notes.append(
            ExtractedNote(
                start_sec=round(start_sec, 4),
                end_sec=round(end_sec, 4),
                midi_float=round(midi_float, 3),
                confidence=round(conf, 3),
                velocity=velocity,
            )
        )

    notes.sort(key=lambda n: (n.start_sec, n.midi_float))
    return notes


def _extract_dsp_fallback(
    y: np.ndarray,
    sr: int,
    *,
    trim_offset_sec: float = 0.0,
) -> list[ExtractedNote]:
    """Lightweight pure-DSP CQT peak-picking fallback when ONNX model is unavailable."""
    hop_length = 512
    cqt = np.abs(librosa.cqt(y=y, sr=sr, hop_length=hop_length, fmin=librosa.note_to_hz("C2"), n_bins=72))
    if cqt.size == 0 or float(np.max(cqt)) < 1e-6:
        return []
    cqt_norm = cqt / (float(np.max(cqt)) + 1e-8)
    times = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sr, hop_length=hop_length)
    dt = float(hop_length / sr)

    notes: list[ExtractedNote] = []
    midi_base = 36  # C2
    for b in range(cqt_norm.shape[0]):
        active = cqt_norm[b] >= 0.35
        i = 0
        while i < len(active):
            if active[i]:
                j = i
                while j < len(active) and active[j]:
                    j += 1
                if (j - i) * dt >= 0.08:
                    conf = float(np.clip(np.mean(cqt_norm[b, i:j]), 0.2, 0.9))
                    notes.append(
                        ExtractedNote(
                            start_sec=round(float(times[i]) + trim_offset_sec, 4),
                            end_sec=round(float(times[j - 1] + dt) + trim_offset_sec, 4),
                            midi_float=float(midi_base + b),
                            confidence=round(conf, 3),
                            velocity=int(np.clip(round(45 + conf * 70), 30, 120)),
                        )
                    )
                i = j
            else:
                i += 1

    notes.sort(key=lambda n: (n.start_sec, n.midi_float))
    return notes


def extract_instrument_notes(
    y: np.ndarray,
    sr: int,
    *,
    trim_offset_sec: float = 0.0,
    allow_download: bool = True,
) -> tuple[list[ExtractedNote], str, list[str]]:
    """Extract polyphonic instrument notes using Basic Pitch ONNX with DSP fallback."""
    if len(y) < sr // 6 or float(np.max(np.abs(y))) < 1e-5:
        return [], "none", []

    warnings: list[str] = []
    try:
        model_path = get_basic_pitch_model_path(download=allow_download)
        if model_path is not None and model_path.exists():
            onsets, frames, contours = _run_basic_pitch_onnx(y, sr, model_path)
            notes = _decode_basic_pitch_notes(
                onsets,
                frames,
                contours,
                trim_offset_sec=trim_offset_sec,
            )
            return notes, "basic_pitch_onnx", warnings
        warnings.append(
            "Basic Pitch ONNX model is not cached and download is disabled; using CQT DSP fallback."
        )
    except Exception as exc:
        warnings.append(f"Basic Pitch ONNX failed ({exc}); using CQT DSP fallback.")

    return _extract_dsp_fallback(y, sr, trim_offset_sec=trim_offset_sec), "cqt_dsp_fallback", warnings
