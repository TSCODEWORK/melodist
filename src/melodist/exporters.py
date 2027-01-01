"""Exporters for Standard MIDI (.mid), ABC notation, and LLM-ready Lead Sheet."""

from __future__ import annotations

import io
from pathlib import Path

import mido

from melodist.key import _NOTE_TO_PC
from melodist.rhythm import parse_time_signature
from melodist.schema import AnalysisResult, ChordEvent, NoteEvent

# Chord voicing intervals above root (placed in octave 3, MIDI 48..59)
_CHORD_VOICINGS: dict[str, tuple[int, ...]] = {
    "major": (0, 4, 7),
    "minor": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
}

# Diatonic letter + accidental mapping for pitch classes 0..11
# (letter, accidental_int: -1=flat, 0=natural, +1=sharp)
_PC_SHARP_SPELLING: list[tuple[str, int]] = [
    ("C", 0), ("C", 1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
]

# Key signature accidentals per diatonic letter for common major/minor keys
_KEY_SIG_ACCIDENTALS: dict[str, dict[str, int]] = {
    "C": {}, "Am": {},
    "G": {"F": 1}, "Em": {"F": 1},
    "D": {"F": 1, "C": 1}, "Bm": {"F": 1, "C": 1},
    "A": {"F": 1, "C": 1, "G": 1}, "F#m": {"F": 1, "C": 1, "G": 1},
    "E": {"F": 1, "C": 1, "G": 1, "D": 1}, "C#m": {"F": 1, "C": 1, "G": 1, "D": 1},
    "B": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1}, "G#m": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1},
    "F#": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1, "E": 1},
    "F": {"B": -1}, "Dm": {"B": -1},
    "Bb": {"B": -1, "E": -1}, "Gm": {"B": -1, "E": -1},
    "Eb": {"B": -1, "E": -1, "A": -1}, "Cm": {"B": -1, "E": -1, "A": -1},
    "Ab": {"B": -1, "E": -1, "A": -1, "D": -1}, "Fm": {"B": -1, "E": -1, "A": -1, "D": -1},
    "Db": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1}, "Bbm": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1},
    "C#": {"F": 1, "C": 1, "G": 1, "D": 1, "A": 1, "E": 1, "B": 1},
    "Abm": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1, "C": -1, "F": -1},
    "Ebm": {"B": -1, "E": -1, "A": -1, "D": -1, "G": -1, "C": -1},
}

_ACC_TO_ABC = {-1: "_", 0: "=", 1: "^"}


def _midi_to_abc_pitch(midi: int, bar_accidentals: dict[str, int]) -> str:
    """Convert MIDI note number to ABC pitch token, respecting key & bar accidentals."""
    letter, target_acc = _PC_SHARP_SPELLING[midi % 12]
    current_acc = bar_accidentals.get(letter, 0)
    prefix = ""
    if target_acc != current_acc:
        prefix = _ACC_TO_ABC[target_acc]
        bar_accidentals[letter] = target_acc

    octave = (midi // 12) - 1  # C4 -> octave 4
    if octave == 4:
        return f"{prefix}{letter}"
    if octave > 4:
        return f"{prefix}{letter.lower()}" + "'" * (octave - 5)
    return f"{prefix}{letter}" + "," * (4 - octave)


def _beats_to_abc_len(beats: float, unit_beats: float = 0.25) -> str:
    """Convert beat duration into ABC length multiplier relative to L:1/16 (0.25 beats)."""
    units = max(1, int(round(beats / unit_beats)))
    return "" if units == 1 else str(units)


def export_midi(
    result: AnalysisResult,
    *,
    path: str | Path | None = None,
    include_chords_track: bool | None = None,
    use_quantized: bool = True,
) -> bytes:
    """Export AnalysisResult to a Standard MIDI File (Type 1) using mido.

    Track 0: Tempo, time signature, key signature, and chord marker meta events.
    Track 1: Cleaned extracted notes (melody or full instrument performance).
    Track 2 (optional): Cleanly voiced chord track synchronized to the same grid.
    """
    ticks_per_beat = 480
    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)

    ctx = result.musical_context
    tempo_us = mido.bpm2tempo(max(30.0, ctx.tempo_bpm))
    try:
        ts_num, ts_den = parse_time_signature(ctx.time_signature)
    except ValueError:
        ts_num, ts_den = 4, 4

    def sec_to_ticks(s: float) -> int:
        return max(0, int(round(s * (ctx.tempo_bpm / 60.0) * ticks_per_beat)))

    def chord_start_end_ticks(ch: ChordEvent) -> tuple[int, int]:
        if use_quantized:
            start_b = max(0.0, (ch.bar - 1) * ts_num + (ch.beat - 1.0))
            s_tick = int(round(start_b * ticks_per_beat))
            d_ticks = max(ticks_per_beat // 2, int(round(ch.duration_beats * ticks_per_beat)))
            return s_tick, s_tick + d_ticks
        s_tick = sec_to_ticks(ch.start_sec)
        e_tick = max(s_tick + ticks_per_beat // 2, sec_to_ticks(ch.end_sec))
        return s_tick, e_tick

    # Track 0: Meta / conductor track
    meta_track = mido.MidiTrack()
    meta_track.append(mido.MetaMessage("track_name", name="Melodist Conductor", time=0))
    meta_track.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    meta_track.append(
        mido.MetaMessage("time_signature", numerator=ts_num, denominator=ts_den, time=0)
    )
    key_str = f"{ctx.key.root}{'m' if ctx.key.mode == 'minor' else ''}"
    try:
        meta_track.append(mido.MetaMessage("key_signature", key=key_str, time=0))
    except ValueError:
        pass

    if result.chords:
        last_tick = 0
        for ch in sorted(result.chords, key=lambda c: (c.bar, c.beat, c.start_sec)):
            t_tick, _ = chord_start_end_ticks(ch)
            delta = max(0, t_tick - last_tick)
            meta_track.append(mido.MetaMessage("marker", text=ch.symbol, time=delta))
            last_tick = max(last_tick, t_tick)
    meta_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_track)

    # Track 1: Extracted notes
    note_track = mido.MidiTrack()
    track_label = "Melody" if not result.meta.is_polyphonic else "Performance"
    note_track.append(mido.MetaMessage("track_name", name=track_label, time=0))
    program = 24 if result.meta.source_detected == "instrument" else 0
    note_track.append(mido.Message("program_change", program=program, channel=0, time=0))

    raw_events: list[tuple[int, int, mido.Message]] = []
    for n in result.notes:
        if use_quantized:
            start_tick = max(0, int(round(n.quantized.start_beat * ticks_per_beat)))
            dur_ticks = max(
                ticks_per_beat // 8, int(round(n.quantized.duration_beats * ticks_per_beat))
            )
            pitch = n.quantized.midi
        else:
            start_tick = sec_to_ticks(n.raw.start_sec)
            dur_ticks = max(ticks_per_beat // 8, sec_to_ticks(n.raw.end_sec) - start_tick)
            pitch = max(0, min(127, int(round(n.raw.midi_float))))

        raw_events.append(
            (start_tick, 1, mido.Message("note_on", note=pitch, velocity=n.velocity, channel=0))
        )
        raw_events.append(
            (start_tick + dur_ticks, 0, mido.Message("note_off", note=pitch, velocity=0, channel=0))
        )

    raw_events.sort(key=lambda e: (e[0], e[1]))
    prev_tick = 0
    for tick, _, msg in raw_events:
        msg.time = max(0, tick - prev_tick)
        note_track.append(msg)
        prev_tick = tick
    note_track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(note_track)

    # Track 2: Cleanly voiced chords track
    want_chords = include_chords_track if include_chords_track is not None else bool(result.chords)
    if want_chords and result.chords:
        chord_track = mido.MidiTrack()
        chord_track.append(mido.MetaMessage("track_name", name="Chords", time=0))
        chord_track.append(mido.Message("program_change", program=0, channel=1, time=0))
        ch_events: list[tuple[int, int, mido.Message]] = []
        for ch in result.chords:
            root_pc = _NOTE_TO_PC.get(ch.root.upper())
            if root_pc is None:
                continue
            intervals = _CHORD_VOICINGS.get(ch.quality, (0, 4, 7))
            base_midi = 48 + root_pc  # Octave 3
            s_tick, e_tick = chord_start_end_ticks(ch)
            for iv in intervals:
                p = max(0, min(127, base_midi + iv))
                ch_events.append(
                    (s_tick, 1, mido.Message("note_on", note=p, velocity=64, channel=1))
                )
                ch_events.append(
                    (e_tick, 0, mido.Message("note_off", note=p, velocity=0, channel=1))
                )
        ch_events.sort(key=lambda e: (e[0], e[1]))
        prev_t = 0
        for tick, _, msg in ch_events:
            msg.time = max(0, tick - prev_t)
            chord_track.append(msg)
            prev_t = tick
        chord_track.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(chord_track)

    buf = io.BytesIO()
    mid.save(file=buf)
    midi_bytes = buf.getvalue()
    if path is not None:
        Path(path).write_bytes(midi_bytes)
    return midi_bytes


def export_abc(result: AnalysisResult, *, path: str | Path | None = None) -> str:
    """Export AnalysisResult to clean, valid ABC notation with accurate accidentals."""
    ctx = result.musical_context
    key_abc = f"{ctx.key.root}{'m' if ctx.key.mode == 'minor' else ''}"
    bpb = ctx.beats_per_bar
    bpm = int(round(ctx.tempo_bpm))
    base_key_acc = _KEY_SIG_ACCIDENTALS.get(key_abc, {})

    lines = [
        "X:1",
        "T:Melodist Transcription",
        f"M:{ctx.time_signature}",
        "L:1/16",
        f"Q:1/4={bpm}",
        f"K:{key_abc}",
    ]

    melody_notes: list[NoteEvent] = [n for n in result.notes if n.role == "melody"]
    if not melody_notes:
        melody_notes = list(result.notes)

    chords_by_bar: dict[int, list[ChordEvent]] = {}
    for ch in result.chords:
        chords_by_bar.setdefault(ch.bar, []).append(ch)

    max_bar = 1
    if melody_notes:
        max_bar = max(max_bar, max(n.quantized.bar for n in melody_notes))
    if result.chords:
        max_bar = max(max_bar, max(c.bar for c in result.chords))

    notes_by_bar: dict[int, list[NoteEvent]] = {}
    for n in melody_notes:
        notes_by_bar.setdefault(n.quantized.bar, []).append(n)

    bar_tokens: list[str] = []
    for bar_num in range(1, max_bar + 1):
        bar_acc = dict(base_key_acc)
        raw_bar_notes = sorted(
            notes_by_bar.get(bar_num, []), key=lambda n: (n.quantized.beat, -n.quantized.midi)
        )
        # Keep highest note if multiple melody notes share the exact same beat slot
        bar_notes: list[NoteEvent] = []
        for n in raw_bar_notes:
            if not bar_notes or abs(n.quantized.beat - bar_notes[-1].quantized.beat) >= 0.25:
                bar_notes.append(n)

        bar_chords = sorted(chords_by_bar.get(bar_num, []), key=lambda c: c.beat)
        tokens: list[str] = []
        bar_end_beat = float(bpb + 1)

        if not bar_notes:
            if bar_chords:
                cursor = 1.0
                for ch in bar_chords:
                    if ch.beat - cursor >= 0.25:
                        tokens.append(f"z{_beats_to_abc_len(ch.beat - cursor)}")
                        cursor = ch.beat
                    dur = min(ch.duration_beats, max(0.25, bar_end_beat - cursor))
                    tokens.append(f'"{ch.symbol}"z{_beats_to_abc_len(dur)}')
                    cursor += dur
                if bar_end_beat - cursor >= 0.25:
                    tokens.append(f"z{_beats_to_abc_len(bar_end_beat - cursor)}")
            else:
                tokens.append(f"z{bpb * 4}")
        else:
            cursor_beat = 1.0
            chord_idx = 0
            for n in bar_notes:
                n_beat = max(cursor_beat, min(n.quantized.beat, bar_end_beat - 0.25))
                if n_beat - cursor_beat >= 0.25:
                    tokens.append(f"z{_beats_to_abc_len(n_beat - cursor_beat)}")
                    cursor_beat = n_beat

                chord_prefix = ""
                while chord_idx < len(bar_chords) and bar_chords[chord_idx].beat <= n_beat + 0.25:
                    chord_prefix = f'"{bar_chords[chord_idx].symbol}"'
                    chord_idx += 1

                rem_bar = max(0.25, bar_end_beat - cursor_beat)
                note_dur = min(n.quantized.duration_beats, rem_bar)
                pitch_tok = _midi_to_abc_pitch(n.quantized.midi, bar_acc)
                len_tok = _beats_to_abc_len(note_dur)
                tokens.append(f"{chord_prefix}{pitch_tok}{len_tok}")
                cursor_beat = min(bar_end_beat, cursor_beat + note_dur)

            # Emit any remaining chords or trailing rest in the bar
            while chord_idx < len(bar_chords) and cursor_beat < bar_end_beat - 0.24:
                ch = bar_chords[chord_idx]
                chord_idx += 1
                rem = max(0.25, bar_end_beat - cursor_beat)
                dur = min(ch.duration_beats, rem)
                tokens.append(f'"{ch.symbol}"z{_beats_to_abc_len(dur)}')
                cursor_beat += dur
            if bar_end_beat - cursor_beat >= 0.25:
                tokens.append(f"z{_beats_to_abc_len(bar_end_beat - cursor_beat)}")

        bar_tokens.append(" ".join(tokens))

    for i in range(0, len(bar_tokens), 4):
        chunk = bar_tokens[i : i + 4]
        end_sep = " |]" if i + 4 >= len(bar_tokens) else " |"
        lines.append("| " + " | ".join(chunk) + end_sep)

    abc_text = "\n".join(lines)
    if path is not None:
        Path(path).write_text(abc_text + "\n", encoding="utf-8")
    return abc_text


def export_lead_sheet(result: AnalysisResult, *, path: str | Path | None = None) -> str:
    """Export a compact, token-efficient LLM-ready musical lead sheet."""
    ctx = result.musical_context
    meta = result.meta
    harmony = result.harmony

    camelot_str = f" / Camelot {harmony.camelot_key}" if harmony else ""
    tuning_str = f" | **Tuning:** {ctx.tuning_cents:+.0f}¢" if abs(ctx.tuning_cents) >= 6.0 else ""

    lines = [
        "# Melodist Musical Summary",
        f"- **Source:** {meta.source_detected} ({'polyphonic' if meta.is_polyphonic else 'monophonic'}, conf {meta.source_confidence:.2f})",
        f"- **Key:** {ctx.key.label}{camelot_str} (conf {ctx.key.confidence:.2f}){tuning_str}",
        f"- **Tempo:** {ctx.tempo_bpm:.1f} BPM (conf {ctx.tempo_confidence:.2f}) | **Time Signature:** {ctx.time_signature}",
        f"- **Duration:** {meta.duration_sec:.2f}s | **Cleanup:** {meta.cleanup_preset} | **Notes:** {len(result.notes)} | **Chords:** {len(result.chords)}",
    ]

    if ctx.key.candidates and len(ctx.key.candidates) > 1:
        alts = ", ".join(f"{c.label} ({c.confidence:.2f})" for c in ctx.key.candidates[1:3])
        lines.append(f"- **Alternative Keys:** {alts}")

    if harmony and harmony.melodic_profile:
        mp = harmony.melodic_profile
        lines.append(
            f"- **Melodic Profile:** Range {mp.lowest_note}–{mp.highest_note} ({mp.range_semitones} st) | "
            f"Contour: {mp.contour} | Density: {mp.notes_per_beat:.2f} notes/beat"
        )

    if harmony and harmony.progression_loop:
        lp = harmony.progression_loop
        loop_kind = "Detected Loop" if result.chords else "Suggested Progression"
        ch_str = " - ".join(lp.chords)
        rn_str = " - ".join(lp.roman_numerals)
        rep_str = f" (×{lp.repetitions})" if lp.repetitions > 1 else ""
        lines.append(f"- **{loop_kind}:** `{ch_str}` (`{rn_str}`){rep_str}")

    if meta.warnings:
        lines.append(f"- **Warnings:** {'; '.join(meta.warnings)}")

    if result.chords:
        lines.append("")
        lines.append("## Chord Progression (Detected)")
        by_bar: dict[int, list[str]] = {}
        for ch in result.chords:
            lbl = f"{ch.symbol}({ch.roman_numeral})" if ch.roman_numeral else ch.symbol
            by_bar.setdefault(ch.bar, []).append(lbl)
        bar_strs = [f"Bar {b}: {' '.join(syms)}" for b, syms in sorted(by_bar.items())]
        lines.append(" | ".join(bar_strs))
    elif result.suggested_chords:
        lines.append("")
        lines.append("## Suggested Harmonization (Implied for Monophonic Melody)")
        bar_strs = [
            f"Bar {ch.bar}: {ch.symbol}({ch.roman_numeral})" if ch.roman_numeral else f"Bar {ch.bar}: {ch.symbol}"
            for ch in result.suggested_chords
        ]
        lines.append(" | ".join(bar_strs))

    if result.phrases:
        lines.append("")
        lines.append("## Phrases")
        note_map = {n.id: n for n in result.notes}
        for p in result.phrases:
            p_notes = [
                note_map[nid]
                for nid in p.note_ids
                if nid in note_map and note_map[nid].role == "melody"
            ]
            if not p_notes:
                p_notes = [note_map[nid] for nid in p.note_ids if nid in note_map]
            note_seq = " ".join(
                f"{n.quantized.note_name}({n.quantized.duration_beats:g}b)" for n in p_notes[:16]
            )
            if len(p_notes) > 16:
                note_seq += f" ... (+{len(p_notes) - 16} more)"
            chord_part = f" | Chords: {' - '.join(p.chord_symbols)}" if p.chord_symbols else ""
            lines.append(
                f"- **Phrase {p.index}** (Bars {p.start_bar}-{p.end_bar}, {p.start_sec:.2f}s-{p.end_sec:.2f}s){chord_part}: {note_seq or '(chordal)'}"
            )

    lines.append("")
    lines.append("## ABC Notation")
    lines.append("```abc")
    lines.append(export_abc(result))
    lines.append("```")

    text = "\n".join(lines)
    if path is not None:
        Path(path).write_text(text + "\n", encoding="utf-8")
    return text
