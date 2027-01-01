"""Beat-synchronous chord recognition with template matching, Viterbi HMM, and polyphony gate."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from melodist.audio import safe_bass_chroma_cqt, safe_chroma_cqt
from melodist.key import _NOTE_TO_PC, PITCH_CLASS_NAMES, scale_pitch_classes
from melodist.pitch_voice import ExtractedNote
from melodist.schema import ChordEvent, KeyMode


@dataclass(frozen=True)
class ChordTemplate:
    symbol: str
    root: str
    quality: str
    vector: np.ndarray  # length-12 unit-normalized chroma template


# Chord quality definitions: (quality_name, suffix, semitone_intervals, weights)
_QUALITIES: list[tuple[str, str, tuple[int, ...], tuple[float, ...]]] = [
    ("major", "", (0, 4, 7), (1.0, 0.85, 0.9)),
    ("minor", "m", (0, 3, 7), (1.0, 0.85, 0.9)),
    ("7", "7", (0, 4, 7, 10), (1.0, 0.8, 0.82, 0.72)),
    ("maj7", "maj7", (0, 4, 7, 11), (1.0, 0.8, 0.82, 0.72)),
    ("min7", "m7", (0, 3, 7, 10), (1.0, 0.8, 0.82, 0.72)),
    ("sus2", "sus2", (0, 2, 7), (1.0, 0.78, 0.9)),
    ("sus4", "sus4", (0, 5, 7), (1.0, 0.78, 0.9)),
    ("dim", "dim", (0, 3, 6), (1.0, 0.82, 0.82)),
    ("aug", "aug", (0, 4, 8), (1.0, 0.82, 0.82)),
]


def _build_chord_templates() -> list[ChordTemplate]:
    templates: list[ChordTemplate] = []
    # Index 0: No-chord ("N")
    n_vec = np.ones(12, dtype=np.float64) / np.sqrt(12.0)
    templates.append(ChordTemplate(symbol="N", root="N", quality="none", vector=n_vec))

    for root_pc, root_name in enumerate(PITCH_CLASS_NAMES):
        for quality, suffix, intervals, weights in _QUALITIES:
            vec = np.zeros(12, dtype=np.float64)
            for iv, w in zip(intervals, weights, strict=False):
                vec[(root_pc + iv) % 12] = w
            vec /= np.linalg.norm(vec) + 1e-8
            # Mild negative weight on non-chord tones so 4-note 7th chords beat triads
            # when the 7th is genuinely present, while clean triads stay sharp.
            non_chord = vec == 0.0
            vec[non_chord] = -0.10
            templates.append(
                ChordTemplate(
                    symbol=f"{root_name}{suffix}",
                    root=root_name,
                    quality=quality,
                    vector=vec,
                )
            )
    return templates


CHORD_TEMPLATES = _build_chord_templates()
_TEMPLATE_MATRIX = np.stack([t.vector for t in CHORD_TEMPLATES], axis=0)  # [M, 12]


def check_note_polyphony(notes: list[ExtractedNote]) -> float:
    """Compute fraction of active note duration where >= 2 distinct pitch classes overlap."""
    if len(notes) < 2:
        return 0.0
    events: list[tuple[float, int, int]] = []
    for n in notes:
        pc = int(round(n.midi_float)) % 12
        events.append((n.start_sec, 1, pc))
        events.append((n.end_sec, -1, pc))
    events.sort(key=lambda e: (e[0], e[1]))

    active_counts: dict[int, int] = {}
    total_active = 0.0
    poly_active = 0.0
    prev_t = events[0][0]

    for t, delta, pc in events:
        dt = max(0.0, t - prev_t)
        if dt > 0:
            distinct_pcs = sum(1 for c in active_counts.values() if c > 0)
            if distinct_pcs >= 1:
                total_active += dt
            if distinct_pcs >= 2:
                poly_active += dt
        active_counts[pc] = active_counts.get(pc, 0) + delta
        prev_t = t

    if total_active <= 1e-6:
        return 0.0
    return float(poly_active / total_active)


def _build_transition_bonus_matrix(templates: list[ChordTemplate]) -> np.ndarray:
    """Build Circle-of-Fifths harmonic transition bonuses between chord states.

    Inspired by orchidas/Chord-Recognition & Chordino: root motion by P5/P4 (+7/+5 semitones),
    stepwise diatonic motion (+2/-2), or relative major/minor (+3/-3) receives a slight
    musical transition preference over arbitrary chromatic jumps.
    """
    m = len(templates)
    bonus = np.zeros((m, m), dtype=np.float64)
    pcs = [_NOTE_TO_PC.get(t.root.upper(), -1) for t in templates]
    for i in range(m):
        if pcs[i] < 0:
            continue
        for j in range(m):
            if i == j or pcs[j] < 0:
                continue
            iv = (pcs[j] - pcs[i]) % 12
            if iv in (5, 7):  # P4 / P5 (V->I, I->IV, ii->V)
                bonus[i, j] = 0.035
            elif iv in (3, 4, 8, 9):  # relative / mediant / submediant (I->vi, vi->IV, IV->ii)
                bonus[i, j] = 0.020
            elif iv in (2, 10):  # stepwise (IV->V, bVII->I)
                bonus[i, j] = 0.015
    return bonus


_TRANSITION_BONUS = _build_transition_bonus_matrix(CHORD_TEMPLATES)


def recognize_chords(
    y: np.ndarray,
    sr: int,
    *,
    beats_sec: list[float],
    beats_per_bar: int,
    duration_sec: float,
    trim_offset_sec: float = 0.0,
    notes: list[ExtractedNote] | None = None,
    key_root: str | None = None,
    key_mode: KeyMode = "major",
    is_polyphonic_hint: bool = True,
    source_detected: str = "instrument",
    precomputed_chroma: np.ndarray | None = None,
    tuning: float | None = None,
) -> list[ChordEvent]:
    """Recognize beat-aligned chord progression via chroma + note fusion and Viterbi HMM.

    Applies an independent polyphony gate so monophonic voice clips or single-note
    instrument riffs return [] rather than hallucinated chords.
    """
    if source_detected == "voice":
        return []

    note_poly = check_note_polyphony(notes or [])
    if not is_polyphonic_hint and note_poly < 0.22:
        return []
    if notes and len(notes) >= 4 and note_poly < 0.12 and not is_polyphonic_hint:
        return []

    if len(y) < sr // 3 or float(np.max(np.abs(y))) < 1e-5:
        return []

    # Build analysis grid segments (1 beat per step, falling back to 0.5s windows)
    if len(beats_sec) >= 2:
        boundaries = list(beats_sec)
        if boundaries[-1] < duration_sec - 0.15:
            boundaries.append(duration_sec)
    else:
        step = 0.5
        boundaries = [round(t, 4) for t in np.arange(trim_offset_sec, duration_sec, step)]
        if not boundaries or boundaries[-1] < duration_sec:
            boundaries.append(round(duration_sec, 4))

    n_steps = len(boundaries) - 1
    if n_steps <= 0:
        return []

    # Reuse precomputed harmonic CQT chroma if available (avoids duplicate HPSS/CQT)
    hop_length = 512
    if precomputed_chroma is not None and precomputed_chroma.size > 0:
        chroma = precomputed_chroma
    else:
        try:
            y_harm = librosa.effects.harmonic(y, margin=1.5)
        except Exception:
            y_harm = y
        chroma = safe_chroma_cqt(y_harm, sr, hop_length=hop_length, bins_per_octave=36, tuning=tuning)

    # Chordino-style bass-register chroma (C2-B3) for sharper chord root disambiguation
    try:
        bass_chroma = safe_bass_chroma_cqt(y, sr, hop_length=hop_length, tuning=tuning)
    except Exception:
        bass_chroma = None
    chroma_times = librosa.frames_to_time(np.arange(chroma.shape[1]), sr=sr, hop_length=hop_length) + trim_offset_sec

    # Build beat-synchronous chroma matrix [n_steps, 12], fused with extracted notes
    beat_chroma = np.zeros((n_steps, 12), dtype=np.float64)
    beat_bass = np.zeros((n_steps, 12), dtype=np.float64)
    beat_energy = np.zeros(n_steps, dtype=np.float64)

    for i in range(n_steps):
        t0, t1 = boundaries[i], boundaries[i + 1]
        mask = (chroma_times >= t0) & (chroma_times < t1)
        if np.any(mask):
            c_seg = np.mean(chroma[:, mask], axis=1)
            beat_energy[i] = float(np.linalg.norm(c_seg))
            if bass_chroma is not None and bass_chroma.shape[1] >= len(mask):
                b_seg = np.mean(bass_chroma[:, mask], axis=1)
                b_norm = np.linalg.norm(b_seg)
                if b_norm > 1e-8:
                    beat_bass[i] = b_seg / b_norm
        else:
            c_seg = np.zeros(12, dtype=np.float64)

        # Fuse extracted polyphonic notes overlapping this beat (sharpens chord pitch classes)
        note_vec = np.zeros(12, dtype=np.float64)
        if notes:
            for n in notes:
                ov = min(t1, n.end_sec) - max(t0, n.start_sec)
                if ov > 0.02:
                    pc = int(round(n.midi_float)) % 12
                    # Give slightly more weight to bass/lower notes for root clarity
                    bass_boost = 1.25 if n.midi_float < 55.0 else 1.0
                    note_vec[pc] += ov * max(n.confidence, 0.2) * bass_boost

        c_norm = c_seg / (np.linalg.norm(c_seg) + 1e-8)
        n_norm = note_vec / (np.linalg.norm(note_vec) + 1e-8)
        if float(np.sum(note_vec)) > 0 and float(np.sum(c_seg)) > 0:
            fused = 0.55 * c_norm + 0.45 * n_norm
        elif float(np.sum(note_vec)) > 0:
            fused = n_norm
        else:
            fused = c_norm

        norm = np.linalg.norm(fused)
        if norm > 1e-8:
            beat_chroma[i] = fused / norm

    # Compute emission scores: full-band template match + bass-chroma root alignment
    sims = beat_chroma @ _TEMPLATE_MATRIX.T  # [n_steps, M]

    # Bass root bonus: reward chords whose root matches the dominant bass-register pitch class
    root_indices = np.array([_NOTE_TO_PC.get(t.root.upper(), -1) for t in CHORD_TEMPLATES])
    bass_bonus = np.zeros_like(sims)
    valid_roots = root_indices >= 0
    if np.any(valid_roots):
        bass_bonus[:, valid_roots] = 0.08 * beat_bass[:, root_indices[valid_roots]]

    # Calibrated chord quality priors:
    # - Major/minor triads get a modest baseline preference
    # - 7th/maj7/min7 need only a small extra fit margin so real 7th chords win cleanly
    # - sus2/sus4/dim/aug require a clear absence of the 3rd or strong altered tone
    quality_prior = np.array(
        [
            0.0 if t.quality == "none"
            else (0.025 if t.quality in ("major", "minor")
                  else (0.015 if t.quality in ("7", "maj7", "min7") else -0.065))
            for t in CHORD_TEMPLATES
        ],
        dtype=np.float64,
    )

    # Gentle diatonic key prior if key is known
    key_prior = np.zeros(len(CHORD_TEMPLATES), dtype=np.float64)
    if key_root:
        scale_pcs = scale_pitch_classes(key_root, key_mode)
        for idx, tmpl in enumerate(CHORD_TEMPLATES):
            if tmpl.quality == "none":
                continue
            active_pcs = np.where(tmpl.vector > 0.1)[0]
            if all(int(pc) in scale_pcs for pc in active_pcs):
                key_prior[idx] = 0.04

    scores = sims + bass_bonus + quality_prior[None, :] + key_prior[None, :]
    # Silence frames favor "N"
    max_energy = float(np.max(beat_energy)) + 1e-8
    for i in range(n_steps):
        if beat_energy[i] < max_energy * 0.08:
            scores[i, :] = -1.0
            scores[i, 0] = 1.0
        else:
            # Penalize "N" when strong harmonic energy is present
            scores[i, 0] = 0.35

    # Viterbi decoding with Circle-of-Fifths transition bonuses & downbeat-aware inertia
    n_states = len(CHORD_TEMPLATES)
    dp = np.full((n_steps, n_states), -1e9, dtype=np.float64)
    back = np.zeros((n_steps, n_states), dtype=np.int32)
    dp[0] = scores[0]

    for i in range(1, n_steps):
        is_downbeat = (i % beats_per_bar) == 0
        change_penalty = 0.12 if is_downbeat else 0.24
        prev = dp[i - 1]
        # Vectorized transition matrix: prev[:, None] + bonus - penalty (diagonal has 0 penalty)
        trans = prev[:, None] + _TRANSITION_BONUS - change_penalty
        np.fill_diagonal(trans, prev)
        best_prev = np.argmax(trans, axis=0)
        dp[i] = trans[best_prev, np.arange(n_states)] + scores[i]
        back[i] = best_prev

    path = np.zeros(n_steps, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for i in range(n_steps - 2, -1, -1):
        path[i] = back[i + 1, path[i + 1]]

    # Merge contiguous identical chords into ChordEvents
    chords: list[ChordEvent] = []
    i = 0
    while i < n_steps:
        state_idx = int(path[i])
        j = i + 1
        while j < n_steps and int(path[j]) == state_idx:
            j += 1

        tmpl = CHORD_TEMPLATES[state_idx]
        if tmpl.symbol != "N":
            seg_sims = sims[i:j, state_idx]
            conf = float(np.clip(np.mean(seg_sims), 0.15, 0.99))
            bar_num = (i // beats_per_bar) + 1
            beat_num = float((i % beats_per_bar) + 1)
            chords.append(
                ChordEvent(
                    symbol=tmpl.symbol,
                    root=tmpl.root,
                    quality=tmpl.quality,
                    start_sec=round(float(boundaries[i]), 4),
                    end_sec=round(float(boundaries[j]), 4),
                    bar=bar_num,
                    beat=beat_num,
                    duration_beats=float(j - i),
                    confidence=round(conf, 3),
                )
            )
        i = j

    return chords
