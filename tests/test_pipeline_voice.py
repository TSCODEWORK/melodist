"""Tests for monophonic voice (humming, whistling, messy singing) analysis."""

from __future__ import annotations

import melodist
from tests.fixtures import synth_melody


def test_clean_c_major_melody_voice():
    # C4 D4 E4 G4 E4 D4 C4 (classic C major phrase)
    melody = [(60, 1), (62, 1), (64, 1), (67, 1), (64, 1), (62, 1), (60, 2)]
    y, sr = synth_melody(melody, bpm=120.0)

    res = melodist.analyze((y, sr), source="voice", cleanup="balanced")
    assert res.meta.source_detected == "voice"
    assert res.meta.is_polyphonic is False
    assert res.chords == []  # Never fabricate chords for monophonic voice
    assert res.musical_context.key.root == "C"
    assert res.musical_context.key.mode == "major"
    assert len(res.notes) >= 6

    extracted_midis = [n.quantized.midi for n in res.notes]
    assert extracted_midis[0] == 60
    assert extracted_midis[-1] == 60
    assert 67 in extracted_midis


def test_messy_detuned_vibrato_hum_preserves_raw_and_cleans_quantized():
    # Slightly flat/sharp hum in A minor with vibrato and background noise
    melody = [(57, 1), (60, 1), (64, 1), (62, 1), (60, 1), (57, 2)]
    detunes = [28.0, -32.0, 22.0, -25.0, 30.0, -18.0]
    y, sr = synth_melody(
        melody,
        bpm=110.0,
        vibrato_hz=5.5,
        vibrato_cents=30.0,
        detune_cents=detunes,
        noise_level=0.015,
    )

    res_balanced = melodist.analyze((y, sr), source="voice", cleanup="balanced", key="Am")
    res_raw = melodist.analyze((y, sr), source="voice", cleanup="raw", key="Am")

    assert len(res_balanced.notes) >= 5
    # Dual-layer check: raw preserves fractional pitch & cents offset
    assert any(abs(n.raw.cents_offset) > 5.0 for n in res_balanced.notes)
    assert all(n.quantized.is_quantized for n in res_balanced.notes)
    assert all(not n.quantized.is_quantized for n in res_raw.notes)

    # All cleaned notes in balanced/strict A minor should be in A natural minor scale
    am_pcs = {9, 11, 0, 2, 4, 5, 7}
    assert all((n.quantized.midi % 12) in am_pcs for n in res_balanced.notes)


def test_high_whistle_melody():
    # High whistling range: C6 E6 G6 E6 C6 (1046 - 1568 Hz)
    melody = [(84, 1), (88, 1), (91, 1), (88, 1), (84, 2)]
    y, sr = synth_melody(melody, bpm=120.0)

    res = melodist.analyze((y, sr), source="auto", cleanup="balanced")
    assert res.meta.source_detected == "voice"
    assert len(res.notes) >= 4
    midis = [n.quantized.midi for n in res.notes]
    assert 84 in midis
    assert 91 in midis
