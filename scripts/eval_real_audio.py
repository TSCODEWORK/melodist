"""Real-world & synthetic MIR benchmark harness for Melodist recursive improvement."""

from __future__ import annotations

import time
from dataclasses import dataclass

import librosa
import numpy as np

import melodist
from tests.fixtures import synth_chord_progression, synth_melody


@dataclass
class BenchRow:
    name: str
    duration_sec: float
    runtime_sec: float
    source: str
    poly: bool
    key: str
    key_conf: float
    tempo_bpm: float
    time_sig: str
    n_notes: int
    n_chords: int
    n_phrases: int
    sample_chords: list[str]
    sample_melody: list[str]
    warnings: list[str]


def eval_clip(name: str, audio, **kwargs) -> BenchRow:
    t0 = time.perf_counter()
    res = melodist.analyze(audio, **kwargs)
    dt = time.perf_counter() - t0
    mel = [n.quantized.note_name for n in res.notes if n.role == "melody"][:10]
    ch = [c.symbol for c in res.chords[:10]]
    return BenchRow(
        name=name,
        duration_sec=res.meta.duration_sec,
        runtime_sec=dt,
        source=res.meta.source_detected,
        poly=res.meta.is_polyphonic,
        key=res.musical_context.key.label,
        key_conf=res.musical_context.key.confidence,
        tempo_bpm=res.musical_context.tempo_bpm,
        time_sig=res.musical_context.time_signature,
        n_notes=len(res.notes),
        n_chords=len(res.chords),
        n_phrases=len(res.phrases),
        sample_chords=ch,
        sample_melody=mel,
        warnings=res.meta.warnings,
    )


def run_synthetic_accuracy_suite() -> dict[str, float]:
    """Compute quantitative accuracy on ground-truth synthetic test cases."""
    scores: dict[str, float] = {}

    # 1. Messy detuned + vibrato + noisy hum (ground truth: Am melody, 110 BPM)
    gt_midis = [57, 60, 64, 62, 60, 59, 57, 64, 60, 57]
    mel = [(m, 1.0) for m in gt_midis]
    detunes = [25, -30, 18, -22, 32, -15, 20, -28, 15, -10]
    y_hum, sr = synth_melody(
        mel, bpm=110.0, vibrato_hz=5.5, vibrato_cents=28.0, detune_cents=detunes, noise_level=0.02
    )
    res_hum = melodist.analyze((y_hum, sr), source="auto", cleanup="balanced")
    pred_midis = [n.quantized.midi for n in res_hum.notes]
    # Note pitch accuracy (exact MIDI match rate via longest common subsequence)
    lcs = _lcs_len(gt_midis, pred_midis)
    scores["messy_hum_note_recall"] = round(lcs / len(gt_midis), 3)
    scores["messy_hum_key_ok"] = 1.0 if res_hum.musical_context.key.root == "A" and res_hum.musical_context.key.mode == "minor" else 0.0
    scores["messy_hum_bpm_err"] = round(abs(res_hum.musical_context.tempo_bpm - 110.0), 1)
    scores["messy_hum_no_chords"] = 1.0 if len(res_hum.chords) == 0 else 0.0

    # 2. 4-chord progression (C - G - Am - F at 100 BPM)
    gt_chords = ["C", "G", "Am", "F"]
    prog = [
        ([48, 52, 55, 60, 64], 4),
        ([43, 47, 50, 55, 59], 4),
        ([45, 52, 57, 60, 64], 4),
        ([41, 48, 53, 57, 60], 4),
    ]
    y_prog, sr = synth_chord_progression(prog, bpm=100.0)
    res_prog = melodist.analyze((y_prog, sr), source="auto", cleanup="balanced")
    pred_chords = [c.symbol for c in res_prog.chords]
    scores["prog_chord_lcs"] = round(_lcs_len(gt_chords, pred_chords) / len(gt_chords), 3)
    scores["prog_key_ok"] = 1.0 if res_prog.musical_context.key.root == "C" and res_prog.musical_context.key.mode == "major" else 0.0

    # 3. Jazz 7th progression (Dm7 - G7 - Cmaj7 - Am7 at 96 BPM)
    gt_jazz = ["Dm7", "G7", "Cmaj7", "Am7"]
    jazz_prog = [
        ([50, 53, 57, 60], 4),
        ([43, 47, 50, 53, 59], 4),
        ([48, 52, 55, 59, 64], 4),
        ([45, 52, 55, 60, 64], 4),
    ]
    y_jazz, sr = synth_chord_progression(jazz_prog, bpm=96.0)
    res_jazz = melodist.analyze((y_jazz, sr), source="instrument", cleanup="balanced")
    pred_jazz = [c.symbol for c in res_jazz.chords]
    # Root match rate
    gt_roots = ["D", "G", "C", "A"]
    pred_roots = [c.root for c in res_jazz.chords]
    scores["jazz_root_lcs"] = round(_lcs_len(gt_roots, pred_roots) / len(gt_roots), 3)
    scores["jazz_exact_lcs"] = round(_lcs_len(gt_jazz, pred_jazz) / len(gt_jazz), 3)
    print(f"  [synth jazz] expected={gt_jazz} got={pred_jazz}")
    print(f"  [synth prog] expected={gt_chords} got={pred_chords}")
    print(f"  [synth hum]  expected={gt_midis} got={pred_midis} key={res_hum.musical_context.key.label} bpm={res_hum.musical_context.tempo_bpm}")
    return scores


def _lcs_len(a: list, b: list) -> int:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[m][n]


def main() -> None:
    print("=== SYNTHETIC GROUND-TRUTH BENCHMARK ===")
    synth_scores = run_synthetic_accuracy_suite()
    for k, v in synth_scores.items():
        print(f"  {k}: {v}")

    print("\n=== REAL-WORLD CREATIVE COMMONS AUDIO BENCHMARK ===")
    real_clips = ["trumpet", "pistachio", "sweetwaltz", "brahms", "fishin", "robin"]
    for clip in real_clips:
        path = librosa.example(clip)
        row = eval_clip(clip, path)
        rtf = row.duration_sec / max(row.runtime_sec, 1e-4)
        print(
            f"\n[{row.name}] dur={row.duration_sec:.1f}s | time={row.runtime_sec:.2f}s ({rtf:.1f}x RTF) | "
            f"src={row.source} (poly={row.poly})"
        )
        print(
            f"  key={row.key} ({row.key_conf}) | tempo={row.tempo_bpm} BPM ({row.time_sig}) | "
            f"notes={row.n_notes} chords={row.n_chords} phrases={row.n_phrases}"
        )
        if row.sample_chords:
            print(f"  chords[:10]: {row.sample_chords}")
        if row.sample_melody:
            print(f"  melody[:10]: {row.sample_melody}")
        if row.warnings:
            print(f"  warnings: {row.warnings}")


if __name__ == "__main__":
    main()
