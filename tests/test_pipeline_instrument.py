"""Tests for polyphonic instrument analysis, chord recognition, and polyphony gate."""

from __future__ import annotations

import melodist
from tests.fixtures import synth_chord_progression, synth_melody


def test_guitar_chord_progression_am_f_c_g():
    chords = [
        ([45, 52, 57, 60, 64], 4),  # Am
        ([41, 48, 53, 57, 60], 4),  # F
        ([48, 52, 55, 60, 64], 4),  # C
        ([43, 47, 50, 55, 59], 4),  # G
    ]
    y, sr = synth_chord_progression(chords, bpm=120.0)

    res = melodist.analyze((y, sr), source="auto", cleanup="balanced")
    assert res.meta.source_detected == "instrument"
    assert res.meta.is_polyphonic is True
    assert len(res.notes) >= 8
    assert len(res.chords) >= 3

    symbols = [c.symbol for c in res.chords]
    # Verify core roots/qualities of Am - F - C - G are recognized
    assert any(s.startswith("Am") for s in symbols), f"Expected Am in {symbols}"
    assert any(s.startswith("F") for s in symbols), f"Expected F in {symbols}"
    assert any(s.startswith("C") for s in symbols), f"Expected C in {symbols}"
    assert any(s.startswith("G") for s in symbols), f"Expected G in {symbols}"

    # Verify skyline role tagging marks both melody and harmony notes on polyphonic audio
    roles = {n.role for n in res.notes}
    assert "melody" in roles
    assert "harmony" in roles


def test_monophonic_instrument_riff_does_not_hallucinate_chords():
    # Single-note plucked riff forced to source="instrument"
    riff = [(52, 1), (55, 1), (57, 1), (59, 1), (57, 1), (55, 1), (52, 2)]
    y, sr = synth_melody(riff, bpm=120.0)

    res = melodist.analyze((y, sr), source="instrument", cleanup="balanced")
    assert res.meta.source_detected == "instrument"
    assert res.meta.is_polyphonic is False
    assert res.chords == []
