"""Regression tests for security, validation, ABC accidentals, and edge cases."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import melodist
from melodist.audio import load_audio
from melodist.cli import app as cli_app
from melodist.server import _safe_filename_stem
from melodist.server import app as fastapi_app
from tests.fixtures import array_to_wav_bytes, synth_melody

runner = CliRunner()
client = TestClient(fastapi_app)


def test_empty_2d_array_raises_value_error():
    with pytest.raises(ValueError, match="no samples"):
        load_audio((np.zeros((2, 0), dtype=np.float32), 22050))


@pytest.mark.parametrize("bad_ts", ["0/4", "-2/4", "4/3", "foo/bar", "4"])
def test_invalid_time_signature_raises(bad_ts):
    y, sr = synth_melody([(60, 1), (64, 1)])
    with pytest.raises(ValueError, match="time signature"):
        melodist.analyze((y, sr), time_signature=bad_ts)


@pytest.mark.parametrize("bad_bpm", [float("inf"), float("nan"), -10.0, 5.0, 500.0])
def test_invalid_bpm_raises(bad_bpm):
    y, sr = synth_melody([(60, 1), (64, 1)])
    with pytest.raises(ValueError, match="BPM"):
        melodist.analyze((y, sr), bpm=bad_bpm)


def test_abc_cancels_key_signature_accidentals_with_natural(tmp_path):
    # G major has F# in key signature; playing F natural (MIDI 65) must emit '=F'
    y, sr = synth_melody([(67, 1), (66, 1), (65, 1), (67, 1)], bpm=120.0)
    res = melodist.analyze((y, sr), source="voice", cleanup="raw", key="G:major")
    abc_path = tmp_path / "test.abc"
    abc = res.to_abc(abc_path)
    assert abc_path.exists()
    assert "K:G" in abc
    assert "=F" in abc

    ls_path = tmp_path / "test.md"
    ls = res.to_lead_sheet(ls_path)
    assert ls_path.exists()
    assert "# Melodist Musical Summary" in ls


def test_key_candidate_confidences_are_monotonic():
    y, sr = synth_melody([(60, 1), (64, 1), (67, 1), (72, 1)], bpm=120.0)
    res = melodist.analyze((y, sr), source="voice")
    cands = res.musical_context.key.candidates
    assert len(cands) >= 2
    assert math.isclose(cands[0].confidence, res.musical_context.key.confidence, rel_tol=1e-6)
    for i in range(len(cands) - 1):
        assert cands[i].confidence >= cands[i + 1].confidence


def test_content_disposition_filename_sanitization():
    assert _safe_filename_stem('evil"; filename="x.exe\r\n.wav') == "evil___filename__x.exe"
    assert _safe_filename_stem("   ...   ") == "melodist"

    y, sr = synth_melody([(60, 1), (64, 1)], bpm=120.0)
    resp = client.post(
        "/v1/analyze/midi",
        files={"file": ('bad"name\r\n;x.wav', array_to_wav_bytes(y, sr), "audio/wav")},
        data={"source": "voice"},
    )
    assert resp.status_code == 200
    cd = resp.headers["content-disposition"]
    assert "\r" not in cd and "\n" not in cd and cd.endswith('.mid"')


def test_cli_rejects_empty_format(tmp_path):
    y, sr = synth_melody([(60, 1), (64, 1)], bpm=120.0)
    wav = tmp_path / "a.wav"
    wav.write_bytes(array_to_wav_bytes(y, sr))
    res = runner.invoke(cli_app, ["analyze", str(wav), "--format", ""])
    assert res.exit_code == 2
