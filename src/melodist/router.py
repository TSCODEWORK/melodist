"""Source routing (voice vs. instrument) and polyphony estimation."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from melodist.audio import safe_chroma_cqt
from melodist.schema import DetectedSource, SourceMode


@dataclass
class SourceRouteResult:
    """Result of automatic or user-hinted source routing, plus reusable harmonic features."""

    source_detected: DetectedSource
    is_polyphonic: bool
    confidence: float
    polyphony_score: float
    percussive_ratio: float
    chroma: np.ndarray | None = None


def estimate_polyphony_and_source(
    y: np.ndarray,
    sr: int,
    requested: SourceMode = "auto",
    *,
    tuning: float | None = None,
) -> SourceRouteResult:
    """Estimate whether audio is monophonic voice or (polyphonic) solo instrument.

    Uses lightweight CQT chroma spread, multi-peak harmonic density, and HPSS
    transient ratio so routing adds <30ms on CPU.
    """
    if len(y) < sr // 4 or float(np.max(np.abs(y))) < 1e-5:
        detected: DetectedSource = "instrument" if requested == "instrument" else "voice"
        return SourceRouteResult(
            source_detected=detected,
            is_polyphonic=False,
            confidence=0.5,
            polyphony_score=0.0,
            percussive_ratio=0.0,
        )

    hop_length = 512
    # 1. RMS energy mask for active frames
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]
    rms_thresh = max(float(np.percentile(rms, 90)) * 0.15, 1e-4)
    active = rms >= rms_thresh
    if not np.any(active):
        active = np.ones_like(rms, dtype=bool)

    # 2. HPSS separation: compute chroma on harmonic component so broadband noise/wind
    # doesn't masquerade as polyphonic chords.
    try:
        y_harm, y_perc = librosa.effects.hpss(y, margin=1.5)
        e_harm = float(np.sum(y_harm * y_harm)) + 1e-10
        e_perc = float(np.sum(y_perc * y_perc))
        percussive_ratio = float(np.clip(e_perc / (e_harm + e_perc), 0.0, 1.0))
    except Exception:
        y_harm = y
        percussive_ratio = 0.0

    # 3. CQT chroma active pitch-class count per frame on harmonic signal
    chroma = safe_chroma_cqt(y_harm, sr, hop_length=hop_length, tuning=tuning)
    flatness = librosa.feature.spectral_flatness(y=y, hop_length=hop_length)[0]
    min_len = min(chroma.shape[1], len(active), len(flatness))
    # Ignore frames dominated by broadband noise (high spectral flatness)
    tonal_active = active[:min_len] & (flatness[:min_len] < 0.25)
    if not np.any(tonal_active):
        tonal_active = active[:min_len]
    chroma_act = chroma[:, :min_len][:, tonal_active]

    if chroma_act.shape[1] == 0:
        polyphony_score = 0.0
    else:
        col_max = np.max(chroma_act, axis=0, keepdims=True) + 1e-8
        chroma_norm = chroma_act / col_max
        # Count pitch classes above 0.44 of frame max
        strong_pcs = np.sum(chroma_norm >= 0.44, axis=0)
        frac_triad = float(np.mean(strong_pcs >= 3))
        probs = chroma_norm / (np.sum(chroma_norm, axis=0, keepdims=True) + 1e-8)
        entropy = -np.sum(probs * np.log(probs + 1e-8), axis=0) / np.log(12.0)
        mean_entropy = float(np.mean(entropy))
        polyphony_score = float(
            np.clip(0.65 * frac_triad + 0.35 * max(0.0, (mean_entropy - 0.38) / 0.52), 0.0, 1.0)
        )

    # Combine polyphony and transient cues
    is_polyphonic = polyphony_score >= 0.36
    instrument_score = float(np.clip(0.75 * polyphony_score + 0.25 * min(1.0, percussive_ratio * 2.5), 0.0, 1.0))

    if requested == "voice":
        return SourceRouteResult(
            source_detected="voice",
            is_polyphonic=False,
            confidence=1.0,
            polyphony_score=round(polyphony_score, 3),
            percussive_ratio=round(percussive_ratio, 3),
            chroma=chroma,
        )
    if requested == "instrument":
        return SourceRouteResult(
            source_detected="instrument",
            is_polyphonic=is_polyphonic,
            confidence=1.0,
            polyphony_score=round(polyphony_score, 3),
            percussive_ratio=round(percussive_ratio, 3),
            chroma=chroma,
        )

    # Auto mode
    if is_polyphonic or instrument_score >= 0.42:
        detected = "instrument"
        conf = float(np.clip(0.55 + (instrument_score - 0.42) * 0.75, 0.55, 0.98))
    else:
        detected = "voice"
        conf = float(np.clip(0.55 + (0.42 - instrument_score) * 0.95, 0.55, 0.98))

    return SourceRouteResult(
        source_detected=detected,
        is_polyphonic=is_polyphonic,
        confidence=round(conf, 3),
        polyphony_score=round(polyphony_score, 3),
        percussive_ratio=round(percussive_ratio, 3),
        chroma=chroma,
    )
