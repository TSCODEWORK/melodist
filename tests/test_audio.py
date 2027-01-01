"""Tests for audio ingestion, decoding, and preprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from melodist.audio import TARGET_SR, load_audio
from tests.fixtures import array_to_wav_bytes, synth_melody


def test_load_audio_from_tuple_resamples_and_mono():
    t = np.linspace(0, 1.0, 44100, endpoint=False, dtype=np.float32)
    stereo = np.stack([0.5 * np.sin(2 * np.pi * 440 * t), 0.5 * np.sin(2 * np.pi * 440 * t)], axis=1)
    loaded = load_audio((stereo, 44100))
    assert loaded.sample_rate == TARGET_SR
    assert loaded.samples.ndim == 1
    assert abs(loaded.duration_sec - 1.0) < 0.02
    assert loaded.warnings == []


def test_load_audio_from_wav_bytes_and_file(tmp_path):
    y, sr = synth_melody([(60, 1), (64, 1), (67, 1)])
    wav_bytes = array_to_wav_bytes(y, sr)

    loaded_bytes = load_audio(wav_bytes)
    assert loaded_bytes.sample_rate == TARGET_SR
    assert loaded_bytes.duration_sec > 1.0

    wav_file = tmp_path / "melody.wav"
    wav_file.write_bytes(wav_bytes)
    loaded_file = load_audio(wav_file)
    assert abs(loaded_file.duration_sec - loaded_bytes.duration_sec) < 0.01


def test_load_audio_warns_on_silence_and_clipping():
    silent = np.zeros(22050, dtype=np.float32)
    loaded_s = load_audio((silent, 22050))
    assert any("silent" in w.lower() or "quiet" in w.lower() for w in loaded_s.warnings)

    clipped = np.ones(22050, dtype=np.float32)
    loaded_c = load_audio((clipped, 22050))
    assert len(loaded_c.warnings) > 0


def test_load_audio_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_audio("/nonexistent/path/audio.wav")
