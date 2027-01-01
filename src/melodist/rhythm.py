"""Tempo, beat grid, downbeat, and time signature estimation."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np


@dataclass
class RhythmEstimate:
    """Estimated global rhythm grid for the clip."""

    tempo_bpm: float
    tempo_confidence: float
    time_signature: str
    beats_sec: list[float]
    downbeats_sec: list[float]
    warnings: list[str]


def parse_time_signature(ts: str) -> tuple[int, int]:
    """Validate and parse a time signature string like '4/4' or '3/4'."""
    parts = ts.strip().split("/")
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(f"Invalid time signature '{ts}': expected format like '4/4' or '3/4'.")
    num, den = int(parts[0]), int(parts[1])
    if not (1 <= num <= 16) or den not in (1, 2, 4, 8, 16):
        raise ValueError(
            f"Unsupported time signature '{ts}': numerator must be 1..16 and denominator in {{1,2,4,8,16}}."
        )
    return num, den


def validate_bpm_hint(bpm: float | None) -> float | None:
    """Validate optional BPM hint is finite and within [20, 300]."""
    if bpm is None:
        return None
    val = float(bpm)
    if not np.isfinite(val) or not (20.0 <= val <= 300.0):
        raise ValueError(f"Invalid BPM hint '{bpm}': must be a finite number between 20 and 300.")
    return val


def _clamp_bpm(bpm: float, low: float = 60.0, high: float = 180.0) -> float:
    """Fold half-time / double-time tempo estimates into a musical range."""
    if not np.isfinite(bpm) or bpm <= 0:
        return 120.0
    while bpm < low:
        bpm *= 2.0
    while bpm > high:
        bpm /= 2.0
    return bpm


def _estimate_time_signature(
    onset_env: np.ndarray,
    beat_frames: np.ndarray,
    hint: str | None = None,
) -> str:
    """Choose 4/4 (default) or 3/4 if strong triple-meter accent periodicity exists."""
    if hint:
        return hint
    if len(beat_frames) < 8:
        return "4/4"

    # Sample onset strength around each detected beat
    n = len(onset_env)
    beat_strengths = np.array(
        [
            float(np.max(onset_env[max(0, bf - 2) : min(n, bf + 3)]))
            for bf in beat_frames
        ],
        dtype=np.float32,
    )
    if float(np.std(beat_strengths)) < 1e-6:
        return "4/4"

    # Compare accent variance when grouping by 3 vs 4 beats
    def meter_score(period: int) -> float:
        groups = [beat_strengths[i::period] for i in range(period)]
        means = np.array([float(np.mean(g)) for g in groups if len(g) > 0])
        if len(means) < period:
            return 0.0
        return float((np.max(means) - np.mean(means)) / (np.std(beat_strengths) + 1e-6))

    score_3 = meter_score(3)
    score_4 = meter_score(4)
    # Require clear margin to prefer 3/4 over 4/4 default
    if score_3 > score_4 * 1.15 and score_3 > 0.25:
        return "3/4"
    return "4/4"


def estimate_rhythm(
    y: np.ndarray,
    sr: int,
    *,
    duration_sec: float,
    trim_offset_sec: float = 0.0,
    bpm_hint: float | None = None,
    time_signature_hint: str | None = None,
    note_onsets_sec: list[float] | None = None,
) -> RhythmEstimate:
    """Estimate tempo, beat grid, downbeats, and time signature."""
    warnings: list[str] = []
    hop_length = 512
    bpm_valid = validate_bpm_hint(bpm_hint)
    if time_signature_hint is not None:
        num, den = parse_time_signature(time_signature_hint)
        time_signature_hint = f"{num}/{den}"

    if len(y) < sr // 2 or float(np.max(np.abs(y))) < 1e-5:
        bpm = bpm_valid if bpm_valid is not None else 120.0
        ts = time_signature_hint or "4/4"
        beats = _synthesize_grid(bpm, duration_sec, start_sec=trim_offset_sec)
        bpb, _ = parse_time_signature(ts)
        return RhythmEstimate(
            tempo_bpm=round(bpm, 1),
            tempo_confidence=0.2,
            time_signature=ts,
            beats_sec=beats,
            downbeats_sec=beats[::bpb],
            warnings=["Audio too short or silent for beat tracking; using fallback grid."],
        )

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    # If we have note onsets (especially helpful for smooth humming where spectral flux is weak),
    # reinforce the onset envelope with clean impulses at note starts.
    if note_onsets_sec and len(note_onsets_sec) >= 3:
        note_impulses = np.zeros_like(onset_env)
        for t in note_onsets_sec:
            rel_t = max(0.0, t - trim_offset_sec)
            frame = int(round(rel_t * sr / hop_length))
            if 0 <= frame < len(note_impulses):
                note_impulses[frame] = 1.0
        # Smooth impulse slightly
        kernel = np.array([0.25, 0.75, 1.0, 0.75, 0.25], dtype=np.float32)
        note_impulses = np.convolve(note_impulses, kernel, mode="same")
        if np.max(onset_env) > 1e-6:
            onset_norm = onset_env / float(np.max(onset_env))
        else:
            onset_norm = onset_env
        combined_env = 0.55 * onset_norm + 0.45 * note_impulses
    else:
        combined_env = onset_env

    # Estimate tempo & beat frames
    start_bpm = bpm_valid if bpm_valid is not None else 115.0
    try:
        tempo_raw, beat_frames = librosa.beat.beat_track(
            onset_envelope=combined_env,
            sr=sr,
            hop_length=hop_length,
            start_bpm=start_bpm,
            trim=False,
        )
        tempo_val = float(np.atleast_1d(tempo_raw)[0])
    except Exception:
        tempo_val = start_bpm
        beat_frames = np.array([], dtype=int)

    if bpm_valid is not None:
        bpm = bpm_valid
        tempo_conf = 1.0
    else:
        # Also cross-check with median inter-onset interval for clean melodies
        bpm = _clamp_bpm(tempo_val, 60.0, 180.0)
        # Measure periodicity confidence via tempogram peak ratio
        try:
            tg = librosa.feature.tempogram(onset_envelope=combined_env, sr=sr, hop_length=hop_length)
            tg_mean = np.mean(tg, axis=1)
            if len(tg_mean) > 4 and float(np.mean(tg_mean[1:])) > 1e-6:
                peak_ratio = float(np.max(tg_mean[1:]) / (np.mean(tg_mean[1:]) + 1e-6))
                tempo_conf = float(np.clip((peak_ratio - 1.2) / 4.0, 0.2, 0.95))
            else:
                tempo_conf = 0.35
        except Exception:
            tempo_conf = 0.4

    # Refine beat grid: if beat_track returned too few beats or bpm_hint was supplied,
    # anchor a steady beat grid to the strongest initial beat/onset.
    beats_sec_raw = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length) + trim_offset_sec

    if bpm_hint is not None or len(beats_sec_raw) < 3:
        anchor = float(note_onsets_sec[0]) if note_onsets_sec else (
            float(beats_sec_raw[0]) if len(beats_sec_raw) > 0 else trim_offset_sec
        )
        beats_sec = _synthesize_grid(bpm, duration_sec, start_sec=anchor)
        if bpm_hint is None and len(beats_sec_raw) < 3:
            tempo_conf = min(tempo_conf, 0.35)
            warnings.append("Low rhythmic periodicity detected; using steady fallback beat grid.")
    else:
        beats_sec = [round(float(t), 4) for t in beats_sec_raw if 0.0 <= t <= duration_sec + 0.05]
        # Ensure we cover the full clip if beat_track stopped early
        beat_period = 60.0 / bpm
        while beats_sec and beats_sec[-1] + beat_period <= duration_sec:
            beats_sec.append(round(beats_sec[-1] + beat_period, 4))

    time_sig = _estimate_time_signature(combined_env, beat_frames, hint=time_signature_hint)
    bpb = int(time_sig.split("/")[0]) if "/" in time_sig else 4

    # Pick downbeat phase (0..bpb-1) with highest average onset strength
    downbeat_phase = 0
    if len(beat_frames) >= bpb:
        n = len(combined_env)
        b_str = [float(np.max(combined_env[max(0, bf - 2) : min(n, bf + 3)])) for bf in beat_frames]
        phase_means = [float(np.mean(b_str[p::bpb])) for p in range(bpb)]
        downbeat_phase = int(np.argmax(phase_means))

    downbeats_sec = beats_sec[downbeat_phase::bpb] if beats_sec else []

    return RhythmEstimate(
        tempo_bpm=round(bpm, 1),
        tempo_confidence=round(tempo_conf, 3),
        time_signature=time_sig,
        beats_sec=beats_sec,
        downbeats_sec=downbeats_sec,
        warnings=warnings,
    )


def _synthesize_grid(bpm: float, duration_sec: float, *, start_sec: float = 0.0) -> list[float]:
    """Generate a uniform beat grid covering [start_sec, duration_sec]."""
    period = 60.0 / max(bpm, 30.0)
    # Back-project to near 0 if start_sec is > 1 beat in
    t = start_sec
    while t - period >= 0.0:
        t -= period
    beats: list[float] = []
    while t <= duration_sec + 1e-4:
        if t >= 0.0:
            beats.append(round(float(t), 4))
        t += period
    return beats
