"""Musical key and scale estimation (Krumhansl-Schmuckler / Temperley profiles)."""

from __future__ import annotations

import numpy as np

from melodist.audio import safe_chroma_cqt
from melodist.schema import KeyCandidate, KeyEstimate, KeyMode

PITCH_CLASS_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# Temperley (2007) / Krumhansl-Kessler blended pitch-class profiles (normalized)
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)

MAJOR_INTERVALS = {0, 2, 4, 5, 7, 9, 11}
MINOR_INTERVALS = {0, 2, 3, 5, 7, 8, 10}

_NOTE_TO_PC = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}


def parse_key_hint(key_str: str) -> tuple[str, KeyMode]:
    """Parse user key hint like 'C:major', 'Am', 'F# minor', 'Bb'."""
    s = key_str.strip()
    if ":" in s:
        root_part, mode_part = s.split(":", 1)
    elif " " in s:
        root_part, mode_part = s.split(" ", 1)
    elif s.endswith("m") and len(s) >= 2 and not s.endswith("dim"):
        root_part, mode_part = s[:-1], "minor"
    else:
        root_part, mode_part = s, "major"

    pc = _NOTE_TO_PC.get(root_part.strip().upper())
    if pc is None:
        raise ValueError(f"Unrecognized key root in '{key_str}'")
    mode_norm = mode_part.strip().lower()
    if mode_norm in ("min", "minor", "m"):
        mode: KeyMode = "minor"
    elif mode_norm in ("maj", "major", ""):
        mode = "major"
    else:
        raise ValueError(f"Unrecognized key mode '{mode_part}' in '{key_str}' (use major or minor)")
    return PITCH_CLASS_NAMES[pc], mode


def scale_pitch_classes(root: str, mode: KeyMode) -> set[int]:
    """Return the 7 diatonic pitch classes (0..11) for the given key."""
    root_pc = _NOTE_TO_PC[root.upper()]
    intervals = MAJOR_INTERVALS if mode == "major" else MINOR_INTERVALS
    return {(root_pc + i) % 12 for i in intervals}


def estimate_key(
    y: np.ndarray,
    sr: int,
    *,
    note_pitches_durations: list[tuple[float, float, float]] | None = None,
    key_hint: str | None = None,
    precomputed_chroma: np.ndarray | None = None,
) -> KeyEstimate:
    """Estimate musical key using note pitch-class histogram + CQT chroma correlation.

    Args:
        y: Mono audio signal.
        sr: Sample rate.
        note_pitches_durations: Optional list of (midi_float, duration_sec, confidence).
        key_hint: Optional user override (e.g., 'Am', 'C:major').
    """
    if key_hint:
        root, mode = parse_key_hint(key_hint)
        return KeyEstimate(
            root=root,
            mode=mode,
            confidence=1.0,
            candidates=[KeyCandidate(root=root, mode=mode, confidence=1.0)],
        )

    # 1. Pitch-class histogram from extracted notes (duration * confidence weighted)
    note_hist = np.zeros(12, dtype=np.float64)
    if note_pitches_durations:
        for midi_f, dur, conf in note_pitches_durations:
            pc = int(round(midi_f)) % 12
            note_hist[pc] += max(dur, 0.05) * max(conf, 0.1)
        # Slight tonic bias for first and last note of a melody (strong tonal anchor)
        first_pc = int(round(note_pitches_durations[0][0])) % 12
        last_pc = int(round(note_pitches_durations[-1][0])) % 12
        total_w = float(np.sum(note_hist)) + 1e-8
        note_hist[first_pc] += total_w * 0.08
        note_hist[last_pc] += total_w * 0.14

    # 2. CQT chroma profile from audio (reusing precomputed chroma if available)
    chroma_hist = np.zeros(12, dtype=np.float64)
    if precomputed_chroma is not None and precomputed_chroma.size > 0:
        chroma_hist = np.mean(precomputed_chroma, axis=1).astype(np.float64)
    elif len(y) >= sr // 4 and float(np.max(np.abs(y))) > 1e-5:
        try:
            chroma = safe_chroma_cqt(y, sr, hop_length=512)
            chroma_hist = np.mean(chroma, axis=1).astype(np.float64)
        except Exception:
            pass

    # Blend note histogram (cleaner when notes are extracted) + chroma
    if float(np.sum(note_hist)) > 0 and float(np.sum(chroma_hist)) > 0:
        n_norm = note_hist / float(np.sum(note_hist))
        c_norm = chroma_hist / float(np.sum(chroma_hist))
        combined = 0.65 * n_norm + 0.35 * c_norm
    elif float(np.sum(note_hist)) > 0:
        combined = note_hist / float(np.sum(note_hist))
    elif float(np.sum(chroma_hist)) > 0:
        combined = chroma_hist / float(np.sum(chroma_hist))
    else:
        return KeyEstimate(
            root="C",
            mode="major",
            confidence=0.2,
            candidates=[KeyCandidate(root="C", mode="major", confidence=0.2)],
        )

    # Correlate against all 24 major/minor key profiles
    scores: list[tuple[float, str, KeyMode]] = []
    for shift in range(12):
        maj_prof = np.roll(_MAJOR_PROFILE, shift)
        min_prof = np.roll(_MINOR_PROFILE, shift)
        corr_maj = float(np.corrcoef(combined, maj_prof)[0, 1])
        corr_min = float(np.corrcoef(combined, min_prof)[0, 1])
        if np.isnan(corr_maj):
            corr_maj = 0.0
        if np.isnan(corr_min):
            corr_min = 0.0
        scores.append((corr_maj, PITCH_CLASS_NAMES[shift], "major"))
        scores.append((corr_min, PITCH_CLASS_NAMES[shift], "minor"))

    scores.sort(key=lambda x: x[0], reverse=True)
    best_corr, best_root, best_mode = scores[0]
    second_corr = scores[1][0] if len(scores) > 1 else 0.0

    # Convert correlation + separation margin into monotonic 0..1 confidence
    margin = max(0.0, best_corr - second_corr)
    conf = float(np.clip(0.5 * max(0.0, best_corr) + 0.5 * min(1.0, margin * 3.5 + 0.35), 0.15, 0.98))

    # Scale top-3 candidates monotonically relative to primary confidence
    top_corr = max(best_corr, 1e-6)
    candidates = []
    for idx_c, (c, r, m) in enumerate(scores[:3]):
        if idx_c == 0:
            c_conf = conf
        else:
            ratio = float(np.clip((c + 1.0) / (top_corr + 1.0), 0.0, 0.99))
            c_conf = min(conf - 0.01 * idx_c, conf * ratio)
        candidates.append(
            KeyCandidate(root=r, mode=m, confidence=round(max(0.05, c_conf), 3))
        )

    return KeyEstimate(
        root=best_root,
        mode=best_mode,
        confidence=round(conf, 3),
        candidates=candidates,
    )
