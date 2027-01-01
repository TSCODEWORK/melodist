"""Monophonic voice pitch & note extraction (SwiftF0 ONNX primary + pYIN fallback)."""

from __future__ import annotations

import threading
from dataclasses import dataclass

import librosa
import numpy as np
from scipy.ndimage import median_filter

_SWIFT_F0_INSTANCE = None
_SWIFT_F0_LOCK = threading.Lock()


@dataclass
class ExtractedNote:
    """Intermediate raw note produced by a pitch/note extraction backend."""

    start_sec: float
    end_sec: float
    midi_float: float
    confidence: float
    velocity: int = 80


def _get_swift_f0():
    global _SWIFT_F0_INSTANCE
    with _SWIFT_F0_LOCK:
        if _SWIFT_F0_INSTANCE is None:
            from swift_f0 import SwiftF0

            _SWIFT_F0_INSTANCE = SwiftF0()
        return _SWIFT_F0_INSTANCE


def _hz_to_midi_safe(hz: np.ndarray) -> np.ndarray:
    out = np.full_like(hz, np.nan, dtype=np.float64)
    valid = np.isfinite(hz) & (hz > 20.0)
    out[valid] = 69.0 + 12.0 * np.log2(hz[valid] / 440.0)
    return out


def _correct_octave_jumps(midi_track: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Correct isolated 1-octave tracking errors against local voiced pitch median."""
    corrected = midi_track.copy()
    idx = np.where(voiced & np.isfinite(corrected))[0]
    if len(idx) < 5:
        return corrected

    global_med = float(np.median(corrected[idx]))
    # Sliding local window of ~25 voiced frames
    for pos, frame_i in enumerate(idx):
        lo = max(0, pos - 12)
        hi = min(len(idx), pos + 13)
        local_med = float(np.median(corrected[idx[lo:hi]]))
        ref = 0.7 * local_med + 0.3 * global_med
        diff = corrected[frame_i] - ref
        if 10.5 <= diff <= 13.5:
            corrected[frame_i] -= 12.0
        elif -13.5 <= diff <= -10.5:
            corrected[frame_i] += 12.0
    return corrected


def _segment_pitch_track(
    times: np.ndarray,
    midi_track: np.ndarray,
    confidence: np.ndarray,
    voiced: np.ndarray,
    *,
    trim_offset_sec: float = 0.0,
    min_note_sec: float = 0.07,
    pitch_change_semitones: float = 0.75,
    max_gap_sec: float = 0.055,
) -> list[ExtractedNote]:
    """Segment a continuous monophonic pitch curve into discrete note events."""
    n = len(times)
    if n < 2:
        return []

    dt = float(np.median(np.diff(times)))
    if dt <= 0:
        dt = 0.016

    # Bridge tiny unvoiced dropouts (<= max_gap_sec) if surrounding pitch is stable
    max_gap_frames = max(1, int(round(max_gap_sec / dt)))
    voiced_clean = voiced.copy()
    midi_clean = midi_track.copy()
    i = 0
    while i < n:
        if not voiced_clean[i]:
            j = i
            while j < n and not voiced_clean[j]:
                j += 1
            gap_len = j - i
            if 0 < i and j < n and gap_len <= max_gap_frames:
                if abs(midi_clean[i - 1] - midi_clean[j]) <= 0.8:
                    voiced_clean[i:j] = True
                    midi_clean[i:j] = np.linspace(midi_clean[i - 1], midi_clean[j], gap_len)
            i = j
        else:
            i += 1

    # Median smooth voiced segments to absorb vibrato without blurring step changes
    midi_smooth = midi_clean.copy()
    k = 0
    while k < n:
        if voiced_clean[k]:
            end = k
            while end < n and voiced_clean[end]:
                end += 1
            seg_len = end - k
            if seg_len >= 5:
                win = min(7, seg_len if seg_len % 2 == 1 else seg_len - 1)
                if win >= 3:
                    midi_smooth[k:end] = median_filter(midi_clean[k:end], size=win)
            k = end
        else:
            k += 1

    midi_smooth = _correct_octave_jumps(midi_smooth, voiced_clean)

    # Walk voiced frames and split on unvoiced boundaries or pitch jumps
    raw_segments: list[tuple[int, int]] = []
    seg_start: int | None = None
    running_pitches: list[float] = []

    for idx in range(n):
        if voiced_clean[idx] and np.isfinite(midi_smooth[idx]):
            p = float(midi_smooth[idx])
            if seg_start is None:
                seg_start = idx
                running_pitches = [p]
            else:
                med_p = float(np.median(running_pitches[-12:]))
                if abs(p - med_p) >= pitch_change_semitones:
                    raw_segments.append((seg_start, idx))
                    seg_start = idx
                    running_pitches = [p]
                else:
                    running_pitches.append(p)
        else:
            if seg_start is not None:
                raw_segments.append((seg_start, idx))
                seg_start = None
                running_pitches = []

    if seg_start is not None:
        raw_segments.append((seg_start, n))

    # Convert segments to ExtractedNote, filtering micro-glitches
    notes: list[ExtractedNote] = []
    for s_idx, e_idx in raw_segments:
        start_t = float(times[s_idx]) + trim_offset_sec
        end_t = float(times[min(max(s_idx, e_idx - 1), n - 1)]) + dt + trim_offset_sec
        dur = end_t - start_t
        if dur < min_note_sec:
            continue

        seg_midi = midi_clean[s_idx:e_idx]
        seg_valid = seg_midi[np.isfinite(seg_midi)]
        if len(seg_valid) == 0:
            continue

        # Trim 15% edges when segment is long enough to avoid portamento glide skewing pitch
        if len(seg_valid) >= 6:
            trim = max(1, len(seg_valid) // 7)
            core = seg_valid[trim:-trim]
        else:
            core = seg_valid

        midi_med = float(np.median(core))
        if not (24.0 <= midi_med <= 115.0):
            continue

        seg_conf = confidence[s_idx:e_idx]
        finite_conf = seg_conf[np.isfinite(seg_conf)]
        conf_val = float(np.clip(np.mean(finite_conf), 0.1, 0.99)) if len(finite_conf) > 0 else 0.5

        notes.append(
            ExtractedNote(
                start_sec=round(start_t, 4),
                end_sec=round(end_t, 4),
                midi_float=round(midi_med, 3),
                confidence=round(conf_val, 3),
                velocity=int(np.clip(round(65 + conf_val * 40), 40, 115)),
            )
        )

    # Merge adjacent notes with identical rounded pitch separated by < 45ms
    merged: list[ExtractedNote] = []
    for note in notes:
        if (
            merged
            and abs(note.midi_float - merged[-1].midi_float) < 0.45
            and (note.start_sec - merged[-1].end_sec) <= 0.045
        ):
            prev = merged[-1]
            d1 = prev.end_sec - prev.start_sec
            d2 = note.end_sec - note.start_sec
            total = d1 + d2 + 1e-8
            merged[-1] = ExtractedNote(
                start_sec=prev.start_sec,
                end_sec=note.end_sec,
                midi_float=round((prev.midi_float * d1 + note.midi_float * d2) / total, 3),
                confidence=round((prev.confidence * d1 + note.confidence * d2) / total, 3),
                velocity=max(prev.velocity, note.velocity),
            )
        else:
            merged.append(note)

    return merged


def extract_voice_notes(
    y: np.ndarray,
    sr: int,
    *,
    trim_offset_sec: float = 0.0,
    prefer_swift_f0: bool = True,
) -> tuple[list[ExtractedNote], str]:
    """Extract monophonic vocal/humming/whistling notes.

    Uses SwiftF0 ONNX (~180x real-time on CPU) by default, with automatic fallback
    to librosa.pyin if SwiftF0 is unavailable or misses high-pitched whistling.
    """
    if len(y) < sr // 6 or float(np.max(np.abs(y))) < 1e-5:
        return [], "none"

    backend_used = "pyin"
    times: np.ndarray
    midi_track: np.ndarray
    conf: np.ndarray
    voiced: np.ndarray

    used_swift = False
    if prefer_swift_f0:
        try:
            detector = _get_swift_f0()
            res = detector.detect(y, sr, fmin=65.0, fmax=2093.0)
            times = np.asarray(res.timestamps, dtype=np.float64)
            pitch_hz = np.asarray(res.pitch_hz, dtype=np.float64)
            conf = np.asarray(res.confidence, dtype=np.float64)
            loudness = np.asarray(res.loudness_db, dtype=np.float64)

            # Adaptive loudness floor so quiet humming still registers while room noise is dropped
            loud_thresh = max(float(np.percentile(loudness, 85)) - 22.0, -55.0)
            voiced = (conf >= 0.45) & (loudness >= loud_thresh) & (pitch_hz >= 65.0) & (pitch_hz <= 2093.0)
            midi_track = _hz_to_midi_safe(pitch_hz)
            notes = _segment_pitch_track(
                times,
                midi_track,
                conf,
                voiced,
                trim_offset_sec=trim_offset_sec,
            )
            if len(notes) > 0:
                return notes, "swift_f0"
            used_swift = True
        except Exception:
            used_swift = False

    # Fallback: librosa.pyin (covers edge cases like very high pure-tone whistling)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sr,
        hop_length=256,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=256)
    midi_track = _hz_to_midi_safe(np.asarray(f0, dtype=np.float64))
    conf = np.nan_to_num(np.asarray(voiced_prob, dtype=np.float64), nan=0.0)
    voiced = np.asarray(voiced_flag, dtype=bool) & (conf >= 0.25) & np.isfinite(midi_track)
    notes = _segment_pitch_track(
        times,
        midi_track,
        conf,
        voiced,
        trim_offset_sec=trim_offset_sec,
    )
    backend_used = "pyin_fallback" if used_swift else "pyin"
    return notes, backend_used
