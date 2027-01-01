"""Tests for JSON, MIDI, ABC, and LLM Lead Sheet exporters."""

from __future__ import annotations

import io
import json

import mido

import melodist
from melodist.schema import AnalysisResult
from tests.fixtures import synth_chord_progression, synth_melody


def test_json_roundtrip_and_lead_sheet_and_abc():
    y, sr = synth_melody([(60, 1), (64, 1), (67, 1), (72, 1)], bpm=120.0)
    res = melodist.analyze((y, sr), source="voice")

    raw_json = res.to_json()
    parsed = json.loads(raw_json)
    assert parsed["schema_version"] == "1.0"
    reloaded = AnalysisResult.model_validate(parsed)
    assert len(reloaded.notes) == len(res.notes)

    abc = res.to_abc()
    assert "X:1" in abc
    assert "M:4/4" in abc
    assert "K:C" in abc

    sheet = res.to_lead_sheet()
    assert "# Melodist Musical Summary" in sheet
    assert "## ABC Notation" in sheet
    assert "C major" in sheet


def test_midi_export_valid_mido_parseable_with_chords(tmp_path):
    chords = [
        ([45, 52, 57, 60, 64], 4),  # Am
        ([41, 48, 53, 57, 60], 4),  # F
    ]
    y, sr = synth_chord_progression(chords, bpm=120.0)
    res = melodist.analyze((y, sr), source="instrument")

    out_mid = tmp_path / "test.mid"
    midi_bytes = res.to_midi(out_mid)
    assert out_mid.exists()
    assert len(midi_bytes) > 100

    parsed = mido.MidiFile(file=io.BytesIO(midi_bytes))
    assert parsed.type == 1
    assert len(parsed.tracks) >= 2
    note_ons = [m for t in parsed.tracks for m in t if m.type == "note_on" and m.velocity > 0]
    assert len(note_ons) >= 4
