"""Harmonic analysis, Roman numerals, Camelot codes, progression loops & melody harmonization.

Inspired by open-source MIR projects: harmalysis (Roman numerals), MusicLang/maidi (symbolic
profiles for AI songwriting), goaisong-mcp (Camelot keys), and HMM melody harmonization.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from melodist.key import _NOTE_TO_PC, PITCH_CLASS_NAMES
from melodist.postprocess import midi_to_note_name
from melodist.schema import (
    ChordEvent,
    HarmonicAnalysis,
    KeyMode,
    MelodicProfile,
    NoteEvent,
    ProgressionLoop,
)

# Camelot wheel codes (standard DJ/AI songwriting shorthand)
_CAMELOT_MAJOR: dict[str, str] = {
    "C": "8B", "G": "9B", "D": "10B", "A": "11B", "E": "12B", "B": "1B",
    "F#": "2B", "C#": "3B", "Ab": "4B", "Eb": "5B", "Bb": "6B", "F": "7B",
}
_CAMELOT_MINOR: dict[str, str] = {
    "A": "8A", "E": "9A", "B": "10A", "F#": "11A", "C#": "12A", "Ab": "1A",
    "Eb": "2A", "Bb": "3A", "F": "4A", "C": "5A", "G": "6A", "D": "7A",
}

# Semitone offset from tonic -> (major-key Roman base, minor-key Roman base)
_ROMAN_BY_SEMITONE_MAJOR = {
    0: "I", 1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV",
    6: "#IV", 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII",
}
_ROMAN_BY_SEMITONE_MINOR = {
    0: "I", 1: "bII", 2: "II", 3: "III", 4: "#III", 5: "IV",
    6: "#IV", 7: "V", 8: "VI", 9: "#VI", 10: "VII", 11: "#VII",
}

# Diatonic triad/7th chords for HMM melody harmonization
# (semitone_offset, quality, suffix, roman_numeral, pitch_class_offsets)
_MAJOR_DIATONIC_CHORDS = [
    (0, "major", "", "I", (0, 4, 7)),
    (2, "minor", "m", "ii", (2, 5, 9)),
    (4, "minor", "m", "iii", (4, 7, 11)),
    (5, "major", "", "IV", (5, 9, 0)),
    (7, "major", "", "V", (7, 11, 2)),
    (9, "minor", "m", "vi", (9, 0, 4)),
    (11, "dim", "dim", "vii°", (11, 2, 5)),
]

_MINOR_DIATONIC_CHORDS = [
    (0, "minor", "m", "i", (0, 3, 7)),
    (2, "dim", "dim", "ii°", (2, 5, 8)),
    (3, "major", "", "III", (3, 7, 10)),
    (5, "minor", "m", "iv", (5, 8, 0)),
    (7, "minor", "m", "v", (7, 10, 2)),
    (7, "major", "", "V", (7, 11, 2)),  # Harmonic minor dominant
    (8, "major", "", "VI", (8, 0, 3)),
    (10, "major", "", "VII", (10, 2, 5)),
]

# Functional harmonic transition preferences (indices into diatonic chord lists)
_MAJOR_TRANS: dict[tuple[str, str], float] = {
    ("I", "IV"): 0.35, ("I", "V"): 0.35, ("I", "vi"): 0.35, ("I", "ii"): 0.20,
    ("ii", "V"): 0.45, ("ii", "IV"): 0.15, ("ii", "vi"): 0.15,
    ("iii", "vi"): 0.35, ("iii", "IV"): 0.30,
    ("IV", "V"): 0.45, ("IV", "I"): 0.35, ("IV", "ii"): 0.25, ("IV", "vi"): 0.15,
    ("V", "I"): 0.50, ("V", "vi"): 0.30, ("V", "IV"): 0.20,
    ("vi", "IV"): 0.45, ("vi", "ii"): 0.35, ("vi", "V"): 0.25, ("vi", "iii"): 0.15,
    ("vii°", "I"): 0.40,
}

_MINOR_TRANS: dict[tuple[str, str], float] = {
    ("i", "VI"): 0.40, ("i", "iv"): 0.35, ("i", "VII"): 0.35, ("i", "V"): 0.30, ("i", "v"): 0.25,
    ("iv", "V"): 0.45, ("iv", "VII"): 0.35, ("iv", "i"): 0.35, ("iv", "VI"): 0.20,
    ("VI", "III"): 0.40, ("VI", "VII"): 0.40, ("VI", "iv"): 0.30, ("VI", "V"): 0.30,
    ("III", "VII"): 0.40, ("III", "VI"): 0.35, ("III", "iv"): 0.25,
    ("VII", "i"): 0.45, ("VII", "III"): 0.35, ("VII", "VI"): 0.25,
    ("V", "i"): 0.50, ("V", "VI"): 0.30,
    ("v", "i"): 0.40, ("v", "VI"): 0.30,
    ("ii°", "V"): 0.40, ("ii°", "i"): 0.20,
}


def key_to_camelot(root: str, mode: KeyMode) -> str:
    """Return Camelot wheel notation (e.g., C major -> '8B', A minor -> '8A')."""
    table = _CAMELOT_MAJOR if mode == "major" else _CAMELOT_MINOR
    return table.get(root, "8B" if mode == "major" else "8A")


def chord_to_roman(
    chord_root: str,
    chord_quality: str,
    key_root: str,
    key_mode: KeyMode,
) -> tuple[str, str]:
    """Return (roman_numeral, harmonic_function) for a chord in the given key."""
    c_pc = _NOTE_TO_PC.get(chord_root.upper())
    k_pc = _NOTE_TO_PC.get(key_root.upper())
    if c_pc is None or k_pc is None:
        return "?", "unknown"

    interval = (c_pc - k_pc) % 12
    base_map = _ROMAN_BY_SEMITONE_MAJOR if key_mode == "major" else _ROMAN_BY_SEMITONE_MINOR
    base = base_map[interval]

    is_minor_q = chord_quality in ("minor", "min7", "dim")
    if is_minor_q:
        # Preserve accidental prefix (# or b), lowercase numeral letters
        prefix = base[0] if base[0] in ("b", "#") else ""
        numeral = prefix + base[len(prefix) :].lower()
    else:
        numeral = base

    suffix_map = {
        "major": "",
        "minor": "",
        "7": "7",
        "maj7": "maj7",
        "min7": "7",
        "sus2": "sus2",
        "sus4": "sus4",
        "dim": "°",
        "aug": "+",
    }
    rn = f"{numeral}{suffix_map.get(chord_quality, '')}"

    # Functional role
    if interval in (0, 9 if key_mode == "major" else 3):
        fn = "tonic"
    elif interval in (5, 2, 8 if key_mode == "minor" else -1):
        fn = "subdominant"
    elif interval in (7, 11, 10 if key_mode == "minor" else -1):
        fn = "dominant"
    else:
        fn = "chromatic"
    return rn, fn


def annotate_chords_with_roman(
    chords: list[ChordEvent],
    key_root: str,
    key_mode: KeyMode,
) -> list[ChordEvent]:
    """Attach roman_numeral and function labels to each ChordEvent in-place/copy."""
    annotated: list[ChordEvent] = []
    for ch in chords:
        rn, fn = chord_to_roman(ch.root, ch.quality, key_root, key_mode)
        annotated.append(ch.model_copy(update={"roman_numeral": rn, "function": fn}))
    return annotated


def detect_progression_loop(chords: list[ChordEvent]) -> ProgressionLoop | None:
    """Detect the dominant repeating chord progression pattern (2-8 chords)."""
    if len(chords) < 2:
        return None

    # Deduplicate adjacent identical symbols
    seq: list[tuple[str, str]] = []
    for ch in chords:
        rn = ch.roman_numeral or ch.symbol
        if not seq or seq[-1][0] != ch.symbol:
            seq.append((ch.symbol, rn))

    if len(seq) < 2:
        return None

    symbols = [s for s, _ in seq]
    romans = [r for _, r in seq]

    # Search for repeating n-grams of length 2..4 (most pop/rock/jazz loops)
    best_loop: ProgressionLoop | None = None
    best_score = 0.0
    max_len = min(4, len(symbols))
    for k in range(2, max_len + 1):
        grams = Counter(tuple(symbols[i : i + k]) for i in range(len(symbols) - k + 1))
        top_gram, count = grams.most_common(1)[0]
        if count >= 2:
            # Prefer longer repeating loops (4-chord loop beats 2-chord sub-loop)
            score = count * (k**1.3)
            if score > best_score:
                best_score = score
                idx = next(i for i in range(len(symbols) - k + 1) if tuple(symbols[i : i + k]) == top_gram)
                best_loop = ProgressionLoop(
                    chords=list(top_gram),
                    roman_numerals=romans[idx : idx + k],
                    repetitions=count,
                )

    # If clip is a single pass of 3-4 chords (e.g., 4-bar idea), surface it as the progression
    if best_loop is None and 2 <= len(symbols) <= 8:
        best_loop = ProgressionLoop(
            chords=symbols[:4],
            roman_numerals=romans[:4],
            repetitions=1,
        )
    return best_loop


def suggest_chords_for_melody(
    notes: list[NoteEvent],
    *,
    key_root: str,
    key_mode: KeyMode,
    beats_per_bar: int,
    tempo_bpm: float,
) -> list[ChordEvent]:
    """Generate musically coherent bar-by-bar chord suggestions for a monophonic melody via HMM.

    Clearly separated from detected `chords` so monophonic humming never fabricates
    "detected" chords while still giving AI songwriting apps an instant harmonization.
    """
    melody = [n for n in notes if n.role == "melody"] or list(notes)
    if not melody:
        return []

    k_pc = _NOTE_TO_PC.get(key_root.upper(), 0)
    palette = _MAJOR_DIATONIC_CHORDS if key_mode == "major" else _MINOR_DIATONIC_CHORDS
    trans_map = _MAJOR_TRANS if key_mode == "major" else _MINOR_TRANS

    max_bar = max(n.quantized.bar for n in melody)
    beat_sec = 60.0 / max(tempo_bpm, 30.0)
    bar_sec = beat_sec * beats_per_bar

    # Build pitch-class weight vector per bar (downbeat/strong-beat notes weighted higher)
    bar_pcs = np.zeros((max_bar, 12), dtype=np.float64)
    bar_has_notes = np.zeros(max_bar, dtype=bool)
    for n in melody:
        b_idx = min(max_bar - 1, max(0, n.quantized.bar - 1))
        pc = n.quantized.midi % 12
        strong_beat_boost = 1.5 if abs(n.quantized.beat - 1.0) < 0.25 else (
            1.2 if abs(n.quantized.beat - 3.0) < 0.25 else 1.0
        )
        bar_pcs[b_idx, pc] += n.quantized.duration_beats * strong_beat_boost * max(n.confidence, 0.2)
        bar_has_notes[b_idx] = True

    n_states = len(palette)
    emissions = np.zeros((max_bar, n_states), dtype=np.float64)
    for b in range(max_bar):
        total = float(np.sum(bar_pcs[b]))
        if total <= 1e-8:
            # Empty bar prefers tonic
            emissions[b, 0] = 0.5
            continue
        norm_vec = bar_pcs[b] / total
        for s_idx, (_iv, qual, _, _rn, rel_pcs) in enumerate(palette):
            chord_pcs = {(k_pc + p) % 12 for p in rel_pcs}
            # Fraction of bar's melodic weight that lands on chord tones
            coverage = sum(float(norm_vec[pc]) for pc in chord_pcs)
            # Slight tonic anchor on bar 1 and final bar, slight penalty for dim chords
            anchor = 0.18 if (b in (0, max_bar - 1) and s_idx == 0) else 0.0
            dim_pen = -0.25 if qual == "dim" else 0.0
            emissions[b, s_idx] = coverage + anchor + dim_pen

    # Viterbi decoding over bars
    dp = np.full((max_bar, n_states), -1e9, dtype=np.float64)
    back = np.zeros((max_bar, n_states), dtype=np.int32)
    dp[0] = emissions[0]

    for b in range(1, max_bar):
        for s in range(n_states):
            rn_cur = palette[s][3]
            best_val = -1e9
            best_p = 0
            for p in range(n_states):
                rn_prev = palette[p][3]
                if p == s:
                    # Slight discouragement of staying on exact same chord every bar
                    t_bonus = -0.08
                else:
                    t_bonus = trans_map.get((rn_prev, rn_cur), 0.05)
                val = dp[b - 1, p] + t_bonus
                if val > best_val:
                    best_val = val
                    best_p = p
            dp[b, s] = best_val + emissions[b, s]
            back[b, s] = best_p

    path = np.zeros(max_bar, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for b in range(max_bar - 2, -1, -1):
        path[b] = back[b + 1, path[b + 1]]

    suggested: list[ChordEvent] = []
    for b in range(max_bar):
        iv, qual, suffix, rn, _ = palette[int(path[b])]
        root_name = PITCH_CLASS_NAMES[(k_pc + iv) % 12]
        _, fn = chord_to_roman(root_name, qual, key_root, key_mode)
        conf = float(np.clip(emissions[b, int(path[b])], 0.35, 0.95))
        suggested.append(
            ChordEvent(
                symbol=f"{root_name}{suffix}",
                root=root_name,
                quality=qual,
                roman_numeral=rn,
                function=fn,
                start_sec=round(b * bar_sec, 4),
                end_sec=round((b + 1) * bar_sec, 4),
                bar=b + 1,
                beat=1.0,
                duration_beats=float(beats_per_bar),
                confidence=round(conf, 3),
            )
        )
    return suggested


def build_melodic_profile(notes: list[NoteEvent], duration_sec: float, tempo_bpm: float) -> MelodicProfile | None:
    """Summarize melodic range, rhythmic density, and contour for AI songwriting prompts."""
    melody = [n for n in notes if n.role == "melody"] or list(notes)
    if not melody:
        return None

    midis = [n.quantized.midi for n in melody]
    lo, hi = min(midis), max(midis)
    total_beats = max(1.0, duration_sec * (tempo_bpm / 60.0))
    density = len(melody) / total_beats

    if len(midis) >= 3:
        first_third = float(np.mean(midis[: max(1, len(midis) // 3)]))
        mid_third = float(np.mean(midis[len(midis) // 3 : max(2, 2 * len(midis) // 3)]))
        last_third = float(np.mean(midis[max(1, 2 * len(midis) // 3) :]))
        if mid_third > first_third + 1.5 and mid_third > last_third + 1.5:
            contour = "arch"
        elif mid_third < first_third - 1.5 and mid_third < last_third - 1.5:
            contour = "valley"
        elif last_third > first_third + 2.0:
            contour = "ascending"
        elif last_third < first_third - 2.0:
            contour = "descending"
        else:
            contour = "undulating"
    else:
        contour = "static"

    return MelodicProfile(
        lowest_note=midi_to_note_name(lo),
        highest_note=midi_to_note_name(hi),
        range_semitones=hi - lo,
        notes_per_beat=round(density, 2),
        contour=contour,
    )


def build_harmonic_analysis(
    chords: list[ChordEvent],
    suggested_chords: list[ChordEvent],
    notes: list[NoteEvent],
    *,
    key_root: str,
    key_mode: KeyMode,
    duration_sec: float,
    tempo_bpm: float,
) -> HarmonicAnalysis:
    """Assemble full harmonic & melodic intelligence summary for AI songwriting."""
    active_chords = chords if chords else suggested_chords
    return HarmonicAnalysis(
        camelot_key=key_to_camelot(key_root, key_mode),
        progression_loop=detect_progression_loop(active_chords),
        melodic_profile=build_melodic_profile(notes, duration_sec, tempo_bpm),
    )
