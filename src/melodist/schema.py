"""Pydantic v2 Layered Musical IR schema for Melodist."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceMode = Literal["auto", "voice", "instrument"]
DetectedSource = Literal["voice", "instrument"]
CleanupPreset = Literal["raw", "balanced", "strict"]
NoteRole = Literal["melody", "harmony"]
KeyMode = Literal["major", "minor"]


class MetaInfo(BaseModel):
    """Metadata about the input audio, routing, and processing configuration."""

    source_requested: SourceMode = "auto"
    source_detected: DetectedSource = "voice"
    is_polyphonic: bool = False
    source_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    cleanup_preset: CleanupPreset = "balanced"
    duration_sec: float = Field(ge=0.0)
    sample_rate: int = 22050
    rms_db: float = -60.0
    trim_offset_sec: float = 0.0
    backends: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class KeyCandidate(BaseModel):
    """Candidate key and confidence score."""

    root: str
    mode: KeyMode
    confidence: float = Field(ge=0.0, le=1.0)

    @property
    def label(self) -> str:
        return f"{self.root} {self.mode}"


class KeyEstimate(BaseModel):
    """Estimated musical key with top alternative candidates."""

    root: str
    mode: KeyMode
    confidence: float = Field(ge=0.0, le=1.0)
    candidates: list[KeyCandidate] = Field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.root} {self.mode}"


class MusicalContext(BaseModel):
    """Global musical context inferred from the clip."""

    key: KeyEstimate
    tempo_bpm: float = Field(gt=0.0)
    tempo_confidence: float = Field(ge=0.0, le=1.0)
    time_signature: str = "4/4"
    tuning_cents: float = 0.0
    beats_sec: list[float] = Field(default_factory=list)
    downbeats_sec: list[float] = Field(default_factory=list)

    @property
    def beats_per_bar(self) -> int:
        try:
            return max(1, int(self.time_signature.split("/")[0]))
        except (ValueError, IndexError):
            return 4


class RawNoteData(BaseModel):
    """Unquantized human performance timing and pitch."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    midi_float: float
    cents_offset: float


class QuantizedNoteData(BaseModel):
    """Constructively cleaned, beat- and scale-aligned musical intent."""

    start_beat: float = Field(ge=0.0)
    duration_beats: float = Field(gt=0.0)
    bar: int = Field(ge=1)
    beat: float = Field(ge=1.0)
    midi: int = Field(ge=0, le=127)
    note_name: str
    is_quantized: bool = True


class NoteEvent(BaseModel):
    """A single musical note with dual raw + quantized representation."""

    id: int = Field(ge=1)
    role: NoteRole = "melody"
    confidence: float = Field(ge=0.0, le=1.0)
    velocity: int = Field(default=80, ge=1, le=127)
    raw: RawNoteData
    quantized: QuantizedNoteData


class ChordEvent(BaseModel):
    """A detected or suggested chord span aligned to seconds and bar/beat coordinates."""

    symbol: str
    root: str
    quality: str
    roman_numeral: str | None = None
    function: str | None = None
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    bar: int = Field(ge=1)
    beat: float = Field(ge=1.0)
    duration_beats: float = Field(gt=0.0)
    confidence: float = Field(ge=0.0, le=1.0)


class ProgressionLoop(BaseModel):
    """Detected core repeating chord progression pattern."""

    chords: list[str] = Field(default_factory=list)
    roman_numerals: list[str] = Field(default_factory=list)
    repetitions: int = Field(default=1, ge=1)


class MelodicProfile(BaseModel):
    """Compact melodic summary (range, density, contour) for AI songwriting."""

    lowest_note: str
    highest_note: str
    range_semitones: int = Field(ge=0)
    notes_per_beat: float = Field(ge=0.0)
    contour: str


class HarmonicAnalysis(BaseModel):
    """High-level harmonic and melodic intelligence for downstream AI composition."""

    camelot_key: str
    progression_loop: ProgressionLoop | None = None
    melodic_profile: MelodicProfile | None = None


class PhraseEvent(BaseModel):
    """A logical musical phrase grouping notes and chords."""

    index: int = Field(ge=1)
    start_bar: int = Field(ge=1)
    end_bar: int = Field(ge=1)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    note_ids: list[int] = Field(default_factory=list)
    chord_symbols: list[str] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    """Top-level Layered Musical IR returned by melodist.analyze()."""

    schema_version: str = "1.0"
    meta: MetaInfo
    musical_context: MusicalContext
    notes: list[NoteEvent] = Field(default_factory=list)
    chords: list[ChordEvent] = Field(default_factory=list)
    suggested_chords: list[ChordEvent] = Field(default_factory=list)
    phrases: list[PhraseEvent] = Field(default_factory=list)
    harmony: HarmonicAnalysis | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_json(self, path: str | Path | None = None, *, indent: int = 2) -> str:
        payload = self.model_dump_json(indent=indent)
        if path is not None:
            Path(path).write_text(payload + "\n", encoding="utf-8")
        return payload

    def to_midi(
        self,
        path: str | Path | None = None,
        *,
        include_chords_track: bool | None = None,
        use_quantized: bool = True,
    ) -> bytes:
        from melodist.exporters import export_midi

        return export_midi(
            self,
            path=path,
            include_chords_track=include_chords_track,
            use_quantized=use_quantized,
        )

    def to_abc(self, path: str | Path | None = None) -> str:
        from melodist.exporters import export_abc

        return export_abc(self, path=path)

    def to_lead_sheet(self, path: str | Path | None = None) -> str:
        from melodist.exporters import export_lead_sheet

        return export_lead_sheet(self, path=path)
