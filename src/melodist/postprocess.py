"""Constructive musical post-processing: dual-layer quantization, skyline tagging, phrasing."""

from __future__ import annotations

import numpy as np

from melodist.key import PITCH_CLASS_NAMES, scale_pitch_classes
from melodist.pitch_voice import ExtractedNote
from melodist.schema import (
    ChordEvent,
    CleanupPreset,
    KeyMode,
    NoteEvent,
    NoteRole,
    PhraseEvent,
    QuantizedNoteData,
    RawNoteData,
)


def midi_to_note_name(midi: int) -> str:
    """Convert MIDI note number (0..127) to scientific pitch notation (e.g., 69 -> 'A4')."""
    midi_clamped = max(0, min(127, int(midi)))
    pc = PITCH_CLASS_NAMES[midi_clamped % 12]
    octave = (midi_clamped // 12) - 1
    return f"{pc}{octave}"


def _sec_to_beat(t_sec: float, beats_sec: list[float], tempo_bpm: float) -> float:
    """Map a timestamp in seconds to a continuous beat position (>= 0.0)."""
    beat_period = 60.0 / max(tempo_bpm, 30.0)
    if len(beats_sec) < 2:
        return max(0.0, t_sec / beat_period)

    arr = np.asarray(beats_sec, dtype=np.float64)
    if t_sec <= arr[0]:
        return max(0.0, (t_sec - arr[0]) / beat_period)
    if t_sec >= arr[-1]:
        return float(len(arr) - 1) + (t_sec - arr[-1]) / beat_period

    idx = int(np.searchsorted(arr, t_sec, side="right")) - 1
    idx = max(0, min(idx, len(arr) - 2))
    span = max(arr[idx + 1] - arr[idx], 1e-4)
    frac = (t_sec - arr[idx]) / span
    return float(idx + frac)


def _snap_pitch_to_scale(
    midi_float: float,
    scale_pcs: set[int],
    *,
    preset: CleanupPreset,
    confidence: float,
) -> int:
    """Constructively snap a fractional MIDI pitch based on cleanup preset and scale."""
    nearest = int(round(midi_float))
    if preset == "raw":
        return max(0, min(127, nearest))

    if (nearest % 12) in scale_pcs:
        return max(0, min(127, nearest))

    # Candidate adjacent in-scale semitones (-1 or +1)
    candidates = [n for n in (nearest - 1, nearest + 1) if (n % 12) in scale_pcs]
    if not candidates:
        return max(0, min(127, nearest))

    best_in_scale = min(candidates, key=lambda c: abs(c - midi_float))
    dist_semitones = abs(best_in_scale - midi_float)

    if preset == "strict":
        return max(0, min(127, best_in_scale))

    # Balanced preset: snap if pitch is already leaning toward the scale tone
    # (within 0.65 semitones, or up to 0.85 semitones when confidence is low)
    tol = 0.85 if confidence < 0.65 else 0.65
    if dist_semitones <= tol:
        return max(0, min(127, best_in_scale))
    return max(0, min(127, nearest))


def _tag_melody_harmony_roles(
    notes: list[ExtractedNote],
    *,
    is_polyphonic: bool,
) -> list[NoteRole]:
    """Tag notes as 'melody' or 'harmony' using a skyline heuristic on polyphonic clips."""
    if not notes:
        return []
    if not is_polyphonic:
        return ["melody"] * len(notes)

    roles: list[NoteRole] = []
    for i, note in enumerate(notes):
        # Check if any overlapping note is clearly higher in pitch
        is_top = True
        for j, other in enumerate(notes):
            if i == j:
                continue
            ov = min(note.end_sec, other.end_sec) - max(note.start_sec, other.start_sec)
            if ov > 0.04 and other.midi_float > note.midi_float + 0.5:
                is_top = False
                break
        roles.append("melody" if is_top else "harmony")
    return roles


def postprocess_notes(
    raw_notes: list[ExtractedNote],
    *,
    beats_sec: list[float],
    tempo_bpm: float,
    beats_per_bar: int,
    key_root: str,
    key_mode: KeyMode,
    cleanup: CleanupPreset = "balanced",
    is_polyphonic: bool = False,
) -> list[NoteEvent]:
    """Transform extracted notes into dual-layer (raw + quantized) NoteEvents."""
    if not raw_notes:
        return []

    scale_pcs = scale_pitch_classes(key_root, key_mode)
    roles = _tag_melody_harmony_roles(raw_notes, is_polyphonic=is_polyphonic)

    # Grid subdivision in beats: 1/16th = 0.25 beats, 1/8th = 0.5 beats
    grid = 0.25 if cleanup in ("balanced", "strict") else 0.0625
    min_dur_beats = 0.25 if cleanup != "raw" else 0.0625

    events: list[NoteEvent] = []
    for idx, (rn, role) in enumerate(zip(raw_notes, roles, strict=False), start=1):
        start_b_raw = _sec_to_beat(rn.start_sec, beats_sec, tempo_bpm)
        end_b_raw = _sec_to_beat(rn.end_sec, beats_sec, tempo_bpm)
        dur_b_raw = max(0.05, end_b_raw - start_b_raw)

        if cleanup == "raw":
            q_start = round(max(0.0, start_b_raw), 3)
            q_dur = round(max(min_dur_beats, dur_b_raw), 3)
            is_q = False
        else:
            q_start = round(max(0.0, round(start_b_raw / grid) * grid), 3)
            q_dur = round(max(min_dur_beats, round(dur_b_raw / grid) * grid), 3)
            is_q = True

        midi_int = _snap_pitch_to_scale(
            rn.midi_float,
            scale_pcs,
            preset=cleanup,
            confidence=rn.confidence,
        )
        cents_offset = round((rn.midi_float - round(rn.midi_float)) * 100.0, 1)

        bar = int(q_start // beats_per_bar) + 1
        beat = round((q_start % beats_per_bar) + 1.0, 3)

        events.append(
            NoteEvent(
                id=idx,
                role=role,
                confidence=round(float(np.clip(rn.confidence, 0.0, 1.0)), 3),
                velocity=max(1, min(127, int(rn.velocity))),
                raw=RawNoteData(
                    start_sec=round(rn.start_sec, 4),
                    end_sec=round(max(rn.end_sec, rn.start_sec + 0.01), 4),
                    midi_float=round(rn.midi_float, 3),
                    cents_offset=cents_offset,
                ),
                quantized=QuantizedNoteData(
                    start_beat=q_start,
                    duration_beats=q_dur,
                    bar=bar,
                    beat=beat,
                    midi=midi_int,
                    note_name=midi_to_note_name(midi_int),
                    is_quantized=is_q,
                ),
            )
        )

    # In balanced/strict monophonic mode, prevent quantized melody notes from overlapping
    if not is_polyphonic and cleanup != "raw" and len(events) > 1:
        for i in range(len(events) - 1):
            cur = events[i].quantized
            nxt = events[i + 1].quantized
            if cur.start_beat + cur.duration_beats > nxt.start_beat and nxt.start_beat > cur.start_beat:
                cur.duration_beats = round(max(0.125, nxt.start_beat - cur.start_beat), 3)

    return events


def segment_phrases(
    notes: list[NoteEvent],
    chords: list[ChordEvent],
    *,
    beats_per_bar: int,
    tempo_bpm: float,
) -> list[PhraseEvent]:
    """Group notes and chords into musical phrases using rest gaps and bar structure."""
    if not notes and not chords:
        return []

    beat_sec = 60.0 / max(tempo_bpm, 30.0)
    gap_threshold_sec = max(0.45, beat_sec * 1.15)

    # If no notes exist (e.g., pure chord track), group chords into 4-bar phrases
    if not notes:
        max_bar = max(c.bar for c in chords)
        phrases: list[PhraseEvent] = []
        p_idx = 1
        for b_start in range(1, max_bar + 1, 4):
            b_end = min(max_bar, b_start + 3)
            p_chords = [c for c in chords if b_start <= c.bar <= b_end]
            if not p_chords:
                continue
            phrases.append(
                PhraseEvent(
                    index=p_idx,
                    start_bar=b_start,
                    end_bar=b_end,
                    start_sec=p_chords[0].start_sec,
                    end_sec=p_chords[-1].end_sec,
                    note_ids=[],
                    chord_symbols=[c.symbol for c in p_chords],
                )
            )
            p_idx += 1
        return phrases

    # Split notes into phrases on rest gaps >= gap_threshold_sec or every 4 bars max
    groups: list[list[NoteEvent]] = [[notes[0]]]
    for note in notes[1:]:
        prev = groups[-1][-1]
        gap = note.raw.start_sec - prev.raw.end_sec
        phrase_bar_span = note.quantized.bar - groups[-1][0].quantized.bar
        if gap >= gap_threshold_sec or phrase_bar_span >= 4:
            groups.append([note])
        else:
            groups[-1].append(note)

    phrases = []
    for idx, grp in enumerate(groups, start=1):
        start_bar = min(n.quantized.bar for n in grp)
        end_bar = max(n.quantized.bar for n in grp)
        start_sec = min(n.raw.start_sec for n in grp)
        end_sec = max(n.raw.end_sec for n in grp)
        p_chords = [
            c.symbol
            for c in chords
            if c.end_sec > start_sec + 0.05 and c.start_sec < end_sec - 0.05
        ]
        # Deduplicate consecutive identical chord symbols in phrase summary
        dedup_chords: list[str] = []
        for sym in p_chords:
            if not dedup_chords or dedup_chords[-1] != sym:
                dedup_chords.append(sym)

        phrases.append(
            PhraseEvent(
                index=idx,
                start_bar=start_bar,
                end_bar=end_bar,
                start_sec=round(start_sec, 4),
                end_sec=round(end_sec, 4),
                note_ids=[n.id for n in grp],
                chord_symbols=dedup_chords,
            )
        )
    return phrases
