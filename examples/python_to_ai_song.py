"""Example: Turn a hummed melody or guitar clip into an AI songwriting prompt.

Usage:
    python examples/python_to_ai_song.py path/to/idea.wav
"""

from __future__ import annotations

import sys

import melodist


def build_ai_songwriting_prompt(audio_path: str) -> str:
    result = melodist.analyze(audio_path, source="auto", cleanup="balanced", harmonize=True)
    lead_sheet = result.to_lead_sheet()

    return (
        "You are an expert songwriter and music producer. "
        "Below is the structured musical analysis of a raw musical idea captured by the user.\n\n"
        f"{lead_sheet}\n\n"
        "Using this exact key, tempo, chord progression (or suggested harmonization), and melodic motifs:\n"
        "1. Propose a full song structure (Intro, Verse, Pre-Chorus, Chorus, Bridge, Outro).\n"
        "2. Expand the chord progression for each section using Roman numerals and chord symbols.\n"
        "3. Suggest instrumentation, groove/drum pattern, and bassline ideas that fit the melody.\n"
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python examples/python_to_ai_song.py <audio_file>")
        raise SystemExit(1)
    print(build_ai_songwriting_prompt(sys.argv[1]))
