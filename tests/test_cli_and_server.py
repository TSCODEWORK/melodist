"""Tests for the Typer CLI and FastAPI local HTTP server."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from melodist.cli import app as cli_app
from melodist.server import app as fastapi_app
from tests.fixtures import array_to_wav_bytes, synth_melody

runner = CliRunner()
client = TestClient(fastapi_app)


def test_cli_doctor_and_version():
    v = runner.invoke(cli_app, ["--version"])
    assert v.exit_code == 0
    assert "melodist" in v.stdout

    d = runner.invoke(cli_app, ["doctor"])
    assert d.exit_code == 0
    assert "Python" in d.stdout


def test_cli_analyze_stdout_and_outdir(tmp_path):
    y, sr = synth_melody([(60, 1), (64, 1), (67, 1), (72, 1)], bpm=120.0)
    wav_path = tmp_path / "idea.wav"
    wav_path.write_bytes(array_to_wav_bytes(y, sr))

    # Pipe-friendly JSON to stdout
    r_json = runner.invoke(cli_app, ["analyze", str(wav_path), "--format", "json"])
    assert r_json.exit_code == 0
    data = json.loads(r_json.stdout)
    assert data["schema_version"] == "1.0"
    assert len(data["notes"]) >= 4

    # Write all formats to --out-dir
    out_dir = tmp_path / "out"
    r_all = runner.invoke(
        cli_app,
        ["analyze", str(wav_path), "--format", "all", "--out-dir", str(out_dir)],
    )
    assert r_all.exit_code == 0
    assert (out_dir / "idea.melodist.json").exists()
    assert (out_dir / "idea.mid").exists()
    assert (out_dir / "idea.abc").exists()
    assert (out_dir / "idea.leadsheet.md").exists()


def test_server_health_playground_and_analyze():
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    idx = client.get("/")
    assert idx.status_code == 200
    assert "Melodist" in idx.text

    y, sr = synth_melody([(60, 1), (64, 1), (67, 1), (72, 1)], bpm=120.0)
    wav_bytes = array_to_wav_bytes(y, sr)

    resp = client.post(
        "/v1/analyze",
        files={"file": ("hum.wav", wav_bytes, "audio/wav")},
        data={"source": "voice", "cleanup": "balanced"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["schema_version"] == "1.0"
    assert "lead_sheet" in body
    assert "abc" in body
    assert len(body["notes"]) >= 4

    resp_mid = client.post(
        "/v1/analyze/midi",
        files={"file": ("hum.wav", wav_bytes, "audio/wav")},
        data={"source": "voice"},
    )
    assert resp_mid.status_code == 200
    assert resp_mid.headers["content-type"] == "audio/midi"
    assert resp_mid.content.startswith(b"MThd")
