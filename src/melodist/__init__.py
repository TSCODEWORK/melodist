"""Melodist — Open-source audio-to-musical-understanding engine."""

from melodist.audio import AudioInput
from melodist.exporters import export_abc, export_lead_sheet, export_midi
from melodist.pipeline import analyze
from melodist.schema import (
    AnalysisResult,
    ChordEvent,
    CleanupPreset,
    DetectedSource,
    KeyCandidate,
    KeyEstimate,
    KeyMode,
    MetaInfo,
    MusicalContext,
    NoteEvent,
    NoteRole,
    PhraseEvent,
    QuantizedNoteData,
    RawNoteData,
    SourceMode,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "analyze",
    "export_abc",
    "export_lead_sheet",
    "export_midi",
    "AudioInput",
    "AnalysisResult",
    "ChordEvent",
    "CleanupPreset",
    "DetectedSource",
    "KeyCandidate",
    "KeyEstimate",
    "KeyMode",
    "MetaInfo",
    "MusicalContext",
    "NoteEvent",
    "NoteRole",
    "PhraseEvent",
    "QuantizedNoteData",
    "RawNoteData",
    "SourceMode",
]
