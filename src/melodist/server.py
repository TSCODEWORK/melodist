"""FastAPI local HTTP API server & web playground for Melodist."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response

from melodist import __version__, analyze
from melodist.audio import has_ffmpeg
from melodist.models import get_basic_pitch_model_path
from melodist.schema import CleanupPreset, SourceMode

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Melodist API",
    version=__version__,
    description="Open-source audio-to-musical-understanding HTTP API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _safe_filename_stem(raw_name: str | None) -> str:
    """Sanitize uploaded filename stem for safe Content-Disposition headers."""
    stem = Path(raw_name or "melodist").stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("._-")
    return cleaned[:80] or "melodist"


@app.get("/", response_class=HTMLResponse)
def playground_index() -> HTMLResponse:
    """Serve the bundled minimal local web playground."""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Melodist API</h1><p>Playground UI not found.</p>")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    """Health check and local backend readiness."""
    bp = get_basic_pitch_model_path(download=False)
    return {
        "status": "ok",
        "version": __version__,
        "ffmpeg": has_ffmpeg(),
        "basic_pitch_cached": bp is not None and bp.exists(),
    }


async def _read_upload_bytes(file: UploadFile) -> bytes:
    """Read uploaded file with a strict upper bound to prevent OOM."""
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    return data


@app.post("/v1/analyze")
async def analyze_endpoint(
    file: UploadFile = File(...),
    source: SourceMode = Form("auto"),
    cleanup: CleanupPreset = Form("balanced"),
    key: str | None = Form(None),
    bpm: float | None = Form(None),
    time_signature: str | None = Form(None),
    harmonize: bool = Form(True),
    include_abc: bool = Form(True),
    include_lead_sheet: bool = Form(True),
) -> JSONResponse:
    """Analyze an uploaded audio clip and return Musical IR JSON (+ optional ABC & Lead Sheet)."""
    raw_bytes = await _read_upload_bytes(file)
    try:
        result = await run_in_threadpool(
            analyze,
            raw_bytes,
            source=source,
            cleanup=cleanup,
            key=key or None,
            bpm=bpm,
            time_signature=time_signature or None,
            harmonize=harmonize,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Internal audio analysis error.") from exc

    payload = result.to_dict()
    if include_abc:
        payload["abc"] = result.to_abc()
    if include_lead_sheet:
        payload["lead_sheet"] = result.to_lead_sheet()
    return JSONResponse(content=payload)


@app.post("/v1/analyze/midi")
async def analyze_midi_endpoint(
    file: UploadFile = File(...),
    source: SourceMode = Form("auto"),
    cleanup: CleanupPreset = Form("balanced"),
    key: str | None = Form(None),
    bpm: float | None = Form(None),
    time_signature: str | None = Form(None),
) -> Response:
    """Analyze an uploaded audio clip and return Standard MIDI (.mid) binary directly."""
    raw_bytes = await _read_upload_bytes(file)
    try:
        result = await run_in_threadpool(
            analyze,
            raw_bytes,
            source=source,
            cleanup=cleanup,
            key=key or None,
            bpm=bpm,
            time_signature=time_signature or None,
        )
        midi_bytes = result.to_midi()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Internal MIDI export error.") from exc

    filename = f"{_safe_filename_stem(file.filename)}.mid"
    return Response(
        content=midi_bytes,
        media_type="audio/midi",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
