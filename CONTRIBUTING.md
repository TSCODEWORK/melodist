# Contributing to Melodist

Thanks for your interest in contributing to Melodist! Melodist aims to be a clean, fast, 100% local, developer-first engine for musical understanding.

## Local Setup

```bash
uv venv --python 3.12
uv pip install -e ".[all]"
```

## Running Tests & Quality Checks

```bash
# Unit & integration tests (deterministic synthetic audio, zero copyrighted files)
.venv/bin/pytest -v

# Linting
.venv/bin/ruff check src tests

# Real-world Creative Commons + synthetic benchmark harness
PYTHONPATH=. .venv/bin/python scripts/eval_real_audio.py
```

## Design Principles

1. **CPU-first & lightweight by default:** Core dependencies must stay installable without PyTorch/TensorFlow or a GPU. Heavier models belong in optional extras.
2. **Non-destructive Musical IR:** Always preserve raw timestamps/pitch/confidence alongside constructively quantized musical intent.
3. **No copyrighted audio in git:** Keep automated tests deterministic via `tests/fixtures.py` and keep downloaded evaluation clips in `.eval_audio/` (gitignored).
4. **Pull requests:** Include focused tests for new MIR heuristics, exporters, or API endpoints, and verify both `pytest` and `ruff check` pass.
