"""Typer CLI for Melodist (`melodist analyze`, `melodist serve`, `melodist doctor`, `melodist models`)."""

from __future__ import annotations

import platform
import sys
import threading
import time
import webbrowser
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from melodist import __version__
from melodist import analyze as run_analyze
from melodist.audio import has_ffmpeg
from melodist.models import get_basic_pitch_model_path, get_cache_dir, sha256_file
from melodist.schema import CleanupPreset, SourceMode

app = typer.Typer(
    name="melodist",
    help="Melodist: open-source audio-to-musical-understanding engine.",
    no_args_is_help=True,
    add_completion=False,
)
models_app = typer.Typer(help="Manage cached local ONNX models.")
app.add_typer(models_app, name="models")

console = Console()
err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"melodist {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show Melodist version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Melodist CLI."""


@app.command("analyze")
def analyze_cmd(
    audio_files: list[str] = typer.Argument(
        ...,
        help="Path(s) to audio file(s) (.wav, .mp3, .m4a, .flac, .ogg, .webm), or '-' to read from stdin.",
    ),
    source: SourceMode = typer.Option(
        "auto",
        "--source",
        "-s",
        help="Input source mode: auto, voice, or instrument.",
    ),
    cleanup: CleanupPreset = typer.Option(
        "balanced",
        "--cleanup",
        "-c",
        help="Constructive cleanup preset: raw, balanced, or strict.",
    ),
    key: str | None = typer.Option(
        None,
        "--key",
        "-k",
        help="Optional key hint override (e.g. 'C:major', 'Am', 'F# minor').",
    ),
    bpm: float | None = typer.Option(
        None,
        "--bpm",
        "-b",
        min=20.0,
        max=300.0,
        help="Optional tempo hint override in BPM (20-300).",
    ),
    time_signature: str | None = typer.Option(
        None,
        "--time-signature",
        "-t",
        help="Optional time signature override (e.g. '4/4', '3/4').",
    ),
    harmonize: bool = typer.Option(
        True,
        "--harmonize/--no-harmonize",
        help="Suggest diatonic chord progressions for monophonic melodies.",
    ),
    fmt: str = typer.Option(
        "leadsheet",
        "--format",
        "-f",
        help="Output format(s): leadsheet, json, abc, midi, or comma-separated / 'all'.",
    ),
    out_dir: Path | None = typer.Option(
        None,
        "--out-dir",
        "-o",
        help="Directory to write output files. If omitted, prints to stdout (except midi).",
    ),
    offline: bool = typer.Option(
        False,
        "--offline",
        help="Disable first-run ONNX model downloads (use cached model or DSP fallback).",
    ),
) -> None:
    """Analyze one or more audio clips (or stdin '-') into Musical IR JSON, MIDI, ABC, and/or Lead Sheet."""
    formats = [f.strip().lower() for f in fmt.split(",") if f.strip()]
    if "all" in formats:
        formats = ["json", "midi", "abc", "leadsheet"]

    valid_formats = {"json", "midi", "abc", "leadsheet"}
    invalid = [f for f in formats if f not in valid_formats]
    if not formats or invalid:
        err_console.print(
            f"[red]Unsupported or empty format(s): {', '.join(invalid) or '(empty)'}. "
            f"Choose from: leadsheet, json, abc, midi, all.[/red]"
        )
        raise typer.Exit(code=2)

    if len(audio_files) > 1 and out_dir is None:
        err_console.print(
            "[red]Batch mode with multiple files requires --out-dir / -o.[/red]"
        )
        raise typer.Exit(code=2)

    for raw_target in audio_files:
        if raw_target == "-":
            audio_input: bytes | Path = sys.stdin.buffer.read()
            if not audio_input:
                err_console.print("[red]No audio bytes received on stdin.[/red]")
                raise typer.Exit(code=1)
            stem = "stdin"
        else:
            p = Path(raw_target)
            if not p.exists():
                err_console.print(f"[red]Audio file not found:[/red] {p}")
                raise typer.Exit(code=2)
            audio_input = p
            stem = p.stem

        try:
            result = run_analyze(
                audio_input,
                source=source,
                cleanup=cleanup,
                key=key,
                bpm=bpm,
                time_signature=time_signature,
                harmonize=harmonize,
                allow_model_download=not offline,
            )
        except Exception as exc:
            err_console.print(f"[red]Analysis failed ({raw_target}):[/red] {exc}")
            raise typer.Exit(code=1) from exc

        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            written: list[Path] = []
            if "json" in formats:
                wp = out_dir / f"{stem}.melodist.json"
                result.to_json(wp)
                written.append(wp)
            if "midi" in formats:
                wp = out_dir / f"{stem}.mid"
                result.to_midi(wp)
                written.append(wp)
            if "abc" in formats:
                wp = out_dir / f"{stem}.abc"
                result.to_abc(wp)
                written.append(wp)
            if "leadsheet" in formats:
                wp = out_dir / f"{stem}.leadsheet.md"
                result.to_lead_sheet(wp)
                written.append(wp)
            for wp in written:
                err_console.print(f"[green]Wrote[/green] {wp}")
            continue

        # Stdout mode (single input, pipe-friendly)
        if "midi" in formats:
            default_mid = Path(f"{stem}.mid")
            result.to_midi(default_mid)
            err_console.print(f"[green]Wrote MIDI[/green] {default_mid}")

        text_outputs: list[str] = []
        if "leadsheet" in formats:
            text_outputs.append(result.to_lead_sheet())
        if "abc" in formats:
            text_outputs.append(result.to_abc())
        if "json" in formats:
            text_outputs.append(result.to_json())

        if text_outputs:
            typer.echo("\n\n".join(text_outputs))


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Host interface to bind."),
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on."),
    open_browser: bool = typer.Option(
        False,
        "--open",
        help="Open the local web playground in your default browser.",
    ),
) -> None:
    """Start the local Melodist HTTP API server and web playground."""
    try:
        import uvicorn
    except ImportError as exc:
        err_console.print(
            "[red]Server dependencies not installed.[/red] "
            "Install with: [bold]pip install 'melodist[server]'[/bold]"
        )
        raise typer.Exit(code=1) from exc

    browser_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{browser_host}:{port}"
    console.print(f"[bold cyan]Melodist[/bold cyan] v{__version__} listening on [link={url}]{url}[/link]")
    if open_browser:
        def _delayed_open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_delayed_open, daemon=True).start()
    uvicorn.run("melodist.server:app", host=host, port=port, log_level="info")


@app.command("doctor")
def doctor_cmd() -> None:
    """Check local runtime dependencies, ONNX providers, and cached models."""
    table = Table(title=f"Melodist Doctor (v{__version__})")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details")

    table.add_row("Python", "OK", f"{platform.python_version()} ({platform.machine()})")
    table.add_row(
        "ffmpeg",
        "OK" if has_ffmpeg() else "MISSING",
        "Available on PATH" if has_ffmpeg() else "Install ffmpeg for mp3/m4a/webm decoding",
    )

    try:
        import onnxruntime as ort

        table.add_row("onnxruntime", "OK", f"v{ort.__version__} ({', '.join(ort.get_available_providers())})")
    except Exception as exc:
        table.add_row("onnxruntime", "ERROR", str(exc))

    try:
        import swift_f0  # noqa: F401

        table.add_row("swift-f0", "OK", "Installed (monophonic voice backend)")
    except Exception as exc:
        table.add_row("swift-f0", "FALLBACK", f"Will use librosa.pyin ({exc})")

    bp_path = get_basic_pitch_model_path(download=False)
    if bp_path is not None and bp_path.exists():
        table.add_row(
            "Basic Pitch ONNX",
            "CACHED",
            f"{bp_path} ({bp_path.stat().st_size // 1024} KB)",
        )
    else:
        table.add_row(
            "Basic Pitch ONNX",
            "NOT CACHED",
            f"Auto-downloads on first instrument analysis to {get_cache_dir()}",
        )

    console.print(table)


@models_app.command("download")
def models_download_cmd() -> None:
    """Download and verify local ONNX model weights."""
    console.print("Checking/downloading Basic Pitch ONNX model...")
    try:
        path = get_basic_pitch_model_path(download=True)
        assert path is not None
    except Exception as exc:
        err_console.print(f"[red]Model download failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]Ready:[/green] {path} ({path.stat().st_size // 1024} KB, sha256={sha256_file(path)[:16]}...)"
    )


@models_app.command("status")
def models_status_cmd() -> None:
    """Show cached model status."""
    path = get_basic_pitch_model_path(download=False)
    if path is not None:
        console.print(f"Basic Pitch ONNX: [green]cached[/green] at {path}")
    else:
        console.print(f"Basic Pitch ONNX: [yellow]not cached[/yellow] (cache dir: {get_cache_dir()})")


if __name__ == "__main__":
    sys.exit(app())
