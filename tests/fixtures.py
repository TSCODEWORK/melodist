"""Deterministic synthetic audio fixtures for testing Melodist without copyrighted audio."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

SR = 22050


def midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def synth_melody(
    notes: list[tuple[float, float]],
    *,
    bpm: float = 120.0,
    sr: int = SR,
    vibrato_hz: float = 0.0,
    vibrato_cents: float = 0.0,
    detune_cents: list[float] | None = None,
    noise_level: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, int]:
    """Synthesize a monophonic hum/vocal-like melody from [(midi, beats), ...]."""
    rng = np.random.default_rng(seed)
    beat_sec = 60.0 / bpm
    segs: list[np.ndarray] = []

    for idx, (midi, beats) in enumerate(notes):
        total_sec = beats * beat_sec
        if midi <= 0:
            segs.append(np.zeros(int(round(total_sec * sr)), dtype=np.float32))
            continue

        note_sec = max(0.08, total_sec * 0.90)
        gap_sec = max(0.0, total_sec - note_sec)
        n_samples = int(round(note_sec * sr))
        t = np.arange(n_samples, dtype=np.float64) / sr

        cents_off = detune_cents[idx] if detune_cents and idx < len(detune_cents) else 0.0
        base_midi = midi + cents_off / 100.0
        if vibrato_hz > 0 and vibrato_cents > 0:
            inst_midi = base_midi + (vibrato_cents / 100.0) * np.sin(2.0 * np.pi * vibrato_hz * t)
        else:
            inst_midi = np.full_like(t, base_midi)

        freqs = 440.0 * (2.0 ** ((inst_midi - 69.0) / 12.0))
        phase = 2.0 * np.pi * np.cumsum(freqs) / sr

        # Warm vocal-like timbre (fundamental + gentle 2nd & 3rd harmonics)
        sig = 0.65 * np.sin(phase) + 0.20 * np.sin(2.0 * phase) + 0.07 * np.sin(3.0 * phase)
        attack = np.minimum(1.0, t / 0.025)
        release = np.minimum(1.0, (note_sec - t) / 0.035)
        env = np.clip(attack * release, 0.0, 1.0)
        segs.append((sig * env).astype(np.float32))
        if gap_sec > 0:
            segs.append(np.zeros(int(round(gap_sec * sr)), dtype=np.float32))

    y = np.concatenate(segs) if segs else np.zeros(sr, dtype=np.float32)
    if noise_level > 0:
        y = y + rng.normal(0.0, noise_level, size=len(y)).astype(np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = (y / peak * 0.85).astype(np.float32)
    return y, sr


def synth_chord_progression(
    chords: list[tuple[list[int], float]],
    *,
    bpm: float = 120.0,
    sr: int = SR,
    strum_delay_sec: float = 0.015,
    decay_rate: float = 1.1,
) -> tuple[np.ndarray, int]:
    """Synthesize a plucked acoustic guitar / piano-like chord progression."""
    beat_sec = 60.0 / bpm
    segs: list[np.ndarray] = []

    for chord_midis, beats in chords:
        dur_sec = beats * beat_sec
        n_samples = int(round(dur_sec * sr))
        sig = np.zeros(n_samples, dtype=np.float64)
        for s_idx, m in enumerate(chord_midis):
            offset = int(round(s_idx * strum_delay_sec * sr))
            if offset >= n_samples:
                continue
            rem = n_samples - offset
            t = np.arange(rem, dtype=np.float64) / sr
            f = midi_to_hz(m)
            # Rich plucked string harmonics with natural exponential decay
            tone = (
                0.45 * np.sin(2.0 * np.pi * f * t)
                + 0.22 * np.sin(4.0 * np.pi * f * t)
                + 0.10 * np.sin(6.0 * np.pi * f * t)
                + 0.05 * np.sin(8.0 * np.pi * f * t)
            )
            env = np.minimum(1.0, t / 0.008) * np.exp(-decay_rate * t)
            sig[offset:] += tone * env
        segs.append(sig.astype(np.float32))

    y = np.concatenate(segs) if segs else np.zeros(sr, dtype=np.float32)
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = (y / peak * 0.85).astype(np.float32)
    return y, sr


def array_to_wav_bytes(y: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
