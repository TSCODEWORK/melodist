"""Local ONNX model management and caching for Melodist."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

BASIC_PITCH_ONNX_FILENAME = "basic_pitch_nmp.onnx"
BASIC_PITCH_ONNX_URL = (
    "https://raw.githubusercontent.com/spotify/basic-pitch/main/"
    "basic_pitch/saved_models/icassp_2022/nmp.onnx"
)
# Verified SHA-256 of Spotify's icassp_2022/nmp.onnx (can be overridden via MELODIST_BASIC_PITCH_SHA256)
BASIC_PITCH_ONNX_SHA256: str | None = (
    "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
)
MAX_MODEL_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB safety cap


def get_cache_dir() -> Path:
    """Return the local cache directory for Melodist model weights."""
    env_dir = os.environ.get("MELODIST_CACHE_DIR")
    if env_dir:
        cache_dir = Path(env_dir).expanduser()
    else:
        cache_dir = Path.home() / ".cache" / "melodist"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_basic_pitch_model_path(*, download: bool = True) -> Path | None:
    """Return path to cached Basic Pitch ONNX model, downloading it if needed."""
    custom_path = os.environ.get("MELODIST_BASIC_PITCH_PATH")
    if custom_path:
        p = Path(custom_path).expanduser()
        if p.exists():
            return p

    cache_dir = get_cache_dir()
    model_path = cache_dir / BASIC_PITCH_ONNX_FILENAME
    expected_sha = os.environ.get("MELODIST_BASIC_PITCH_SHA256", BASIC_PITCH_ONNX_SHA256)

    if model_path.exists() and model_path.stat().st_size > 100_000:
        if not expected_sha or sha256_file(model_path).lower() == expected_sha.lower():
            return model_path
        # Cached file corrupted; re-download if allowed
        if not download:
            return None

    if not download:
        return None

    url = os.environ.get("MELODIST_MODEL_URL", BASIC_PITCH_ONNX_URL)
    parsed_url = urllib.parse.urlparse(url)
    if parsed_url.scheme not in ("https", "http"):
        raise ValueError(f"Unsupported model URL scheme '{parsed_url.scheme}'; use https:// or http://.")

    tmp_fd, tmp_name = tempfile.mkstemp(dir=str(cache_dir), suffix=".tmp")
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "melodist/0.1.0"})
        downloaded = 0
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > MAX_MODEL_DOWNLOAD_BYTES:
                    raise RuntimeError("Downloaded model file exceeds maximum allowed size (50 MB).")
                out.write(chunk)

        if tmp_path.stat().st_size < 100_000:
            raise RuntimeError("Downloaded Basic Pitch ONNX file appears corrupted (too small).")

        if expected_sha:
            actual_sha = sha256_file(tmp_path)
            if actual_sha.lower() != expected_sha.lower():
                raise RuntimeError(
                    f"SHA-256 mismatch for {BASIC_PITCH_ONNX_FILENAME}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )

        tmp_path.replace(model_path)
        return model_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
