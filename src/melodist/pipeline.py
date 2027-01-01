"""Staged Melodist analysis pipeline with clean internal stage protocols."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from melodist.audio import AudioInput, load_audio
from melodist.chords import check_note_polyphony, recognize_chords
from melodist.key import estimate_key
from melodist.pitch_instrument import extract_instrument_notes
from melodist.pitch_voice import ExtractedNote, extract_voice_notes
from melodist.postprocess import postprocess_notes, segment_phrases
from melodist.rhythm import estimate_rhythm
from melodist.router import estimate_polyphony_and_source
from melodist.schema import (
    AnalysisResult,
    CleanupPreset,
    MetaInfo,
    MusicalContext,
    SourceMode,
)


class PitchExtractor(Protocol):
    """Internal protocol for swappable pitch/note extraction backends."""

    def __call__(
        self, y: np.ndarray, sr: int, *, trim_offset_sec: float = 0.0
    ) -> tuple[list[ExtractedNote], str]: ...


def analyze(
    audio: AudioInput,
    *,
    source: SourceMode = "auto",
    cleanup: CleanupPreset = "balanced",
    key: str | None = None,
    bpm: float | None = None,
    time_signature: str | None = None,
    allow_model_download: bool = True,
) -> AnalysisResult:
    """Analyze an audio clip and return a Layered Musical IR (AnalysisResult).

    Args:
        audio: File path, raw audio bytes, or (numpy.ndarray, sample_rate) tuple.
        source: "auto" (default), "voice" (hum/whistle/sing), or "instrument" (guitar/piano).
        cleanup: "raw", "balanced" (default), or "strict" constructive quantization.
        key: Optional key hint override (e.g. "C:major", "Am", "F# minor").
        bpm: Optional tempo hint override in BPM.
        time_signature: Optional time signature override (e.g. "4/4", "3/4").
        allow_model_download: Allow first-run download of Basic Pitch ONNX weights (~230 KB).
    """
    # 1. Audio ingestion & preprocessing
    loaded = load_audio(audio)
    warnings = list(loaded.warnings)
    backends: dict[str, str] = {}

    # 2. Source routing & initial polyphony estimate
    route = estimate_polyphony_and_source(loaded.samples, loaded.sample_rate, requested=source)

    # 3. Pitch & note extraction
    if route.source_detected == "voice":
        extracted_notes, pitch_backend = extract_voice_notes(
            loaded.samples,
            loaded.sample_rate,
            trim_offset_sec=loaded.trim_offset_sec,
        )
        is_polyphonic = False
    else:
        extracted_notes, pitch_backend, inst_warnings = extract_instrument_notes(
            loaded.samples,
            loaded.sample_rate,
            trim_offset_sec=loaded.trim_offset_sec,
            allow_download=allow_model_download,
        )
        warnings.extend(inst_warnings)
        note_poly = check_note_polyphony(extracted_notes)
        # Refine polyphony decision using actual overlapping extracted notes
        if len(extracted_notes) <= 2 and note_poly < 0.25:
            is_polyphonic = False
        elif note_poly >= 0.25:
            is_polyphonic = True
        elif note_poly < 0.12 and route.polyphony_score < 0.55:
            is_polyphonic = False
        else:
            is_polyphonic = route.is_polyphonic
    backends["pitch"] = pitch_backend

    # 4. Rhythm, tempo & beat grid estimation (informed by note onsets)
    note_onsets = sorted({n.start_sec for n in extracted_notes})
    rhythm = estimate_rhythm(
        loaded.samples,
        loaded.sample_rate,
        duration_sec=loaded.duration_sec,
        trim_offset_sec=loaded.trim_offset_sec,
        bpm_hint=bpm,
        time_signature_hint=time_signature,
        note_onsets_sec=note_onsets,
    )
    warnings.extend(rhythm.warnings)
    backends["rhythm"] = "librosa_beat_track"

    # 5. Key & scale estimation (reusing harmonic chroma from router)
    note_stats = [(n.midi_float, n.end_sec - n.start_sec, n.confidence) for n in extracted_notes]
    key_est = estimate_key(
        loaded.samples,
        loaded.sample_rate,
        note_pitches_durations=note_stats,
        key_hint=key,
        precomputed_chroma=route.chroma,
    )
    backends["key"] = "krumhansl_chroma"

    # 6. Chord recognition (polyphonic instrument path with independent polyphony gate)
    bpb = int(rhythm.time_signature.split("/")[0]) if "/" in rhythm.time_signature else 4
    chords = recognize_chords(
        loaded.samples,
        loaded.sample_rate,
        beats_sec=rhythm.beats_sec,
        beats_per_bar=bpb,
        duration_sec=loaded.duration_sec,
        trim_offset_sec=loaded.trim_offset_sec,
        notes=extracted_notes,
        key_root=key_est.root,
        key_mode=key_est.mode,
        is_polyphonic_hint=is_polyphonic,
        source_detected=route.source_detected,
        precomputed_chroma=route.chroma,
    )
    backends["chords"] = "chroma_hmm" if chords else "none"

    # 7. Constructive musical post-processing (dual-layer raw + quantized, phrasing)
    notes = postprocess_notes(
        extracted_notes,
        beats_sec=rhythm.beats_sec,
        tempo_bpm=rhythm.tempo_bpm,
        beats_per_bar=bpb,
        key_root=key_est.root,
        key_mode=key_est.mode,
        cleanup=cleanup,
        is_polyphonic=is_polyphonic,
    )
    phrases = segment_phrases(
        notes,
        chords,
        beats_per_bar=bpb,
        tempo_bpm=rhythm.tempo_bpm,
    )

    return AnalysisResult(
        schema_version="1.0",
        meta=MetaInfo(
            source_requested=source,
            source_detected=route.source_detected,
            is_polyphonic=is_polyphonic,
            source_confidence=route.confidence,
            cleanup_preset=cleanup,
            duration_sec=round(loaded.duration_sec, 4),
            sample_rate=loaded.sample_rate,
            rms_db=loaded.rms_db,
            trim_offset_sec=round(loaded.trim_offset_sec, 4),
            backends=backends,
            warnings=warnings,
        ),
        musical_context=MusicalContext(
            key=key_est,
            tempo_bpm=rhythm.tempo_bpm,
            tempo_confidence=rhythm.tempo_confidence,
            time_signature=rhythm.time_signature,
            beats_sec=rhythm.beats_sec,
            downbeats_sec=rhythm.downbeats_sec,
        ),
        notes=notes,
        chords=chords,
        phrases=phrases,
    )
