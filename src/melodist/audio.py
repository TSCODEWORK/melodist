"""Audio ingestion, decoding (soundfile + ffmpeg fallback), and preprocessing."""

from __future__ import annotations

import io
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 22050
MAX_DURATION_SEC = 300.0  # 5 minutes

AudioInput = str | Path | bytes | tuple[np.ndarray, int]


@dataclass
class LoadedAudio:
    """Preprocessed mono float32 audio ready for downstream MIR stages."""

    samples: np.ndarray  # mono float32 at sample_rate, trimmed & normalized
    raw_samples: np.ndarray  # mono float32 at sample_rate, untrimmed
    sample_rate: int
    duration_sec: float
    trim_offset_sec: float
    rms_db: float
    warnings: list[str] = field(default_factory=list)


def has_ffmpeg() -> bool:
    """Return True if ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


def _decode_with_ffmpeg(
    *,
    path: Path | None = None,
    data: bytes | None = None,
    target_sr: int = TARGET_SR,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> tuple[np.ndarray, int]:
    """Decode arbitrary audio formats to mono float32 PCM via ffmpeg safely."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg is required to decode this audio format but was not found on PATH. "
            "Install ffmpeg (e.g., `brew install ffmpeg` or `apt install ffmpeg`)."
        )

    input_arg = str(path.resolve()) if path is not None else "pipe:0"
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file,pipe",
    ]
    if path is not None:
        cmd.append("-nostdin")
    cmd.extend(
        [
            "-i",
            input_arg,
            "-t",
            f"{max_duration_sec + 1.0:.2f}",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "pipe:1",
        ]
    )

    try:
        proc = subprocess.run(
            cmd,
            input=data if path is None else None,
            capture_output=True,
            check=False,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("ffmpeg timed out while decoding audio.") from exc

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"ffmpeg failed to decode audio: {err or 'unknown error'}")

    samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if samples.size == 0:
        raise ValueError("Decoded audio is empty.")
    return samples, target_sr


def _load_raw_audio(
    audio: AudioInput,
    target_sr: int = TARGET_SR,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> tuple[np.ndarray, int]:
    """Load audio from path, bytes, or (ndarray, sr) tuple."""
    if isinstance(audio, tuple):
        arr, sr = audio
        arr = np.asarray(arr, dtype=np.float32)
        if arr.size == 0:
            raise ValueError("Audio clip contains no samples.")
        if arr.ndim == 2:
            # Handle both (samples, channels) and (channels, samples)
            if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
                arr = arr.mean(axis=0)
            else:
                arr = arr.mean(axis=1)
        elif arr.ndim != 1:
            raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
        if sr <= 0:
            raise ValueError(f"Invalid sample rate: {sr}")
        if sr != target_sr:
            arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr)
        return arr.astype(np.float32, copy=False), target_sr

    if isinstance(audio, (str, Path)):
        path = Path(audio)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            if data.size == 0:
                raise ValueError("Audio clip contains no samples.")
            if data.ndim == 2:
                data = data.mean(axis=1)
            if sr != target_sr:
                data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
            return data.astype(np.float32, copy=False), target_sr
        except ValueError:
            raise
        except Exception:
            return _decode_with_ffmpeg(
                path=path, target_sr=target_sr, max_duration_sec=max_duration_sec
            )

    if isinstance(audio, (bytes, bytearray)):
        raw_bytes = bytes(audio)
        if not raw_bytes:
            raise ValueError("Audio bytes are empty.")
        try:
            data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if data.size == 0:
                raise ValueError("Audio clip contains no samples.")
            if data.ndim == 2:
                data = data.mean(axis=1)
            if sr != target_sr:
                data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
            return data.astype(np.float32, copy=False), target_sr
        except ValueError:
            raise
        except Exception:
            return _decode_with_ffmpeg(
                data=raw_bytes, target_sr=target_sr, max_duration_sec=max_duration_sec
            )

    raise TypeError(f"Unsupported audio input type: {type(audio).__name__}")


def load_audio(
    audio: AudioInput,
    *,
    target_sr: int = TARGET_SR,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> LoadedAudio:
    """Decode, validate, normalize, and gently trim audio for analysis."""
    y, sr = _load_raw_audio(audio, target_sr=target_sr, max_duration_sec=max_duration_sec)

    if y.size == 0:
        raise ValueError("Audio clip contains no samples.")

    # Replace any NaN/Inf safely
    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    duration_sec = float(len(y) / sr)
    warnings: list[str] = []

    if duration_sec < 0.25:
        warnings.append("Audio clip is very short (< 0.25s); musical estimates may be unreliable.")

    if duration_sec > max_duration_sec:
        warnings.append(
            f"Audio clip ({duration_sec:.1f}s) exceeds {max_duration_sec:.0f}s limit; truncated."
        )
        y = y[: int(max_duration_sec * sr)]
        duration_sec = float(len(y) / sr)

    # Remove DC offset
    y = y - float(np.mean(y))

    # Measure signal level and clipping before normalization
    peak = float(np.max(np.abs(y)))
    rms = float(np.sqrt(np.mean(y * y)) + 1e-12)
    rms_db = float(20.0 * np.log10(rms))

    if peak >= 0.99:
        warnings.append("Input audio appears clipped (peak >= 0.99).")
    if rms_db < -50.0:
        warnings.append("Input audio is very quiet (RMS < -50 dB).")

    # Normalize to -1 dBFS peak if signal is non-silent
    raw_samples = y.copy()
    if peak > 1e-6:
        y_norm = y * (0.89125 / peak)
    else:
        y_norm = y.copy()
        warnings.append("Input audio is effectively silent.")

    # Gentle leading/trailing silence trim while tracking offset
    trim_offset_sec = 0.0
    if peak > 1e-5 and len(y_norm) > sr // 4:
        trimmed, idx = librosa.effects.trim(y_norm, top_db=40, frame_length=2048, hop_length=512)
        if len(trimmed) >= sr // 5:
            y_trimmed = trimmed
            trim_offset_sec = float(idx[0] / sr)
        else:
            y_trimmed = y_norm
    else:
        y_trimmed = y_norm

    return LoadedAudio(
        samples=y_trimmed.astype(np.float32, copy=False),
        raw_samples=raw_samples.astype(np.float32, copy=False),
        sample_rate=sr,
        duration_sec=duration_sec,
        trim_offset_sec=trim_offset_sec,
        rms_db=round(rms_db, 2),
        warnings=warnings,
    )


def estimate_tuning_deviation(y: np.ndarray, sr: int) -> float:
    """Estimate global concert-pitch tuning deviation in fractions of a semitone (-0.5..+0.5).

    Inspired by NNLS Chroma / Chordino: handles guitars/instruments tuned slightly off A=440 Hz.
    """
    if len(y) < sr // 3 or float(np.max(np.abs(y))) < 1e-5:
        return 0.0
    try:
        tuning = float(librosa.estimate_tuning(y=y, sr=sr, bins_per_octave=36))
        if not np.isfinite(tuning):
            return 0.0
        return float(np.clip(tuning, -0.5, 0.5))
    except Exception:
        return 0.0


def safe_chroma_cqt(
    y: np.ndarray,
    sr: int,
    *,
    hop_length: int = 512,
    bins_per_octave: int = 36,
    tuning: float | None = None,
) -> np.ndarray:
    """Compute tuning-aware CQT chroma cleanly on any clip length without short-signal warnings."""
    # 7-octave CQT decimates by 2^6=64; 1024*64 = 65536 samples avoids n_fft > len warnings
    min_samples = max(66000, int(3.0 * sr))
    orig_frames = 1 + len(y) // hop_length
    y_in = np.pad(y, (0, min_samples - len(y)), mode="constant") if len(y) < min_samples else y
    chroma = librosa.feature.chroma_cqt(
        y=y_in,
        sr=sr,
        hop_length=hop_length,
        bins_per_octave=bins_per_octave,
        tuning=tuning,
    )
    return chroma[:, :orig_frames]


def safe_bass_chroma_cqt(
    y: np.ndarray,
    sr: int,
    *,
    hop_length: int = 512,
    tuning: float | None = None,
) -> np.ndarray:
    """Compute low-register bass chroma (C2-B3, 2 octaves) for Chordino-style root clarity."""
    min_samples = max(66000, int(3.0 * sr))
    orig_frames = 1 + len(y) // hop_length
    y_in = np.pad(y, (0, min_samples - len(y)), mode="constant") if len(y) < min_samples else y
    chroma = librosa.feature.chroma_cqt(
        y=y_in,
        sr=sr,
        hop_length=hop_length,
        fmin=float(librosa.note_to_hz("C2")),
        n_octaves=2,
        bins_per_octave=36,
        tuning=tuning,
    )
    return chroma[:, :orig_frames]

