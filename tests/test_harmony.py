"""Tests for Roman numerals, Camelot keys, loop detection, harmonization, tuning, and stdin/batch CLI."""

from __future__ import annotations

import json
import subprocess
import sys

import melodist
from melodist.harmony import chord_to_roman, key_to_camelot
from tests.fixtures import array_to_wav_bytes, synth_chord_progression, synth_melody


def test_roman_numerals_and_camelot():
    assert key_to_camelot("C", "major") == "8B"
    assert key_to_camelot("A", "minor") == "8A"
    assert key_to_camelot("G", "minor") == "6A"

    assert chord_to_roman("C", "major", "C", "major") == ("I", "tonic")
    assert chord_to_roman("A", "minor", "C", "major") == ("vi", "tonic")
    assert chord_to_roman("F", "major", "C", "major") == ("IV", "subdominant")
    assert chord_to_roman("G", "7", "C", "major") == ("V7", "dominant")
    assert chord_to_roman("D", "min7", "C", "major") == ("ii7", "subdominant")
    assert chord_to_roman("A", "minor", "A", "minor") == ("i", "tonic")
    assert chord_to_roman("F", "major", "A", "minor") == ("VI", "subdominant")


def test_progression_loop_and_roman_annotations():
    # Two repetitions of C - G - Am - F
    bar_chords = [
        ([48, 52, 55, 60, 64], 4),  # C
        ([43, 47, 50, 55, 59], 4),  # G
        ([45, 52, 57, 60, 64], 4),  # Am
        ([41, 48, 53, 57, 60], 4),  # F
    ] * 2
    y, sr = synth_chord_progression(bar_chords, bpm=120.0)
    res = melodist.analyze((y, sr), source="instrument", key="C:major")

    assert len(res.chords) >= 4
    assert all(c.roman_numeral is not None for c in res.chords)
    assert res.harmony is not None
    assert res.harmony.camelot_key == "8B"
    assert res.harmony.progression_loop is not None
    assert res.harmony.progression_loop.repetitions >= 2
    assert res.harmony.progression_loop.roman_numerals == ["I", "V", "vi", "IV"]


def test_monophonic_melody_harmonization_is_separate_from_detected_chords():
    melody = [(60, 1), (64, 1), (67, 2), (65, 1), (62, 1), (67, 2), (64, 1), (62, 1), (60, 2)]
    y, sr = synth_melody(melody, bpm=120.0)

    res_harm = melodist.analyze((y, sr), source="voice", key="C:major", harmonize=True)
    assert res_harm.chords == []
    assert len(res_harm.suggested_chords) >= 2
    assert all(c.roman_numeral is not None for c in res_harm.suggested_chords)
    assert res_harm.harmony is not None
    assert res_harm.harmony.melodic_profile is not None
    assert "Suggested Harmonization" in res_harm.to_lead_sheet()

    res_no_harm = melodist.analyze((y, sr), source="voice", key="C:major", harmonize=False)
    assert res_no_harm.suggested_chords == []


def test_cli_stdin_pipe_and_batch_mode(tmp_path):
    y, sr = synth_melody([(60, 1), (64, 1), (67, 1), (72, 1)], bpm=120.0)
    wav_bytes = array_to_wav_bytes(y, sr)

    # 1. FFmpeg-style stdin piping: `melodist analyze - --format json`
    proc = subprocess.run(
        [sys.executable, "-m", "melodist.cli", "analyze", "-", "--format", "json"],
        input=wav_bytes,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    data = json.loads(proc.stdout.decode())
    assert data["schema_version"] == "1.0"
    assert len(data["notes"]) >= 4

    # 2. Multi-file batch mode
    f1 = tmp_path / "take1.wav"
    f2 = tmp_path / "take2.wav"
    f1.write_bytes(wav_bytes)
    f2.write_bytes(wav_bytes)
    out_dir = tmp_path / "batch_out"
    proc2 = subprocess.run(
        [
            sys.executable,
            "-m",
            "melodist.cli",
            "analyze",
            str(f1),
            str(f2),
            "--format",
            "json,leadsheet",
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        check=False,
    )
    assert proc2.returncode == 0, proc2.stderr.decode()
    assert (out_dir / "take1.melodist.json").exists()
    assert (out_dir / "take2.leadsheet.md").exists()
