/**
 * Example: Zero-dependency Node.js client calling a local `melodist serve` instance.
 *
 * Usage:
 *   melodist serve &
 *   node examples/node_client.mjs path/to/idea.wav
 */

import fs from "node:fs";
import path from "node:path";

const audioPath = process.argv[2];
if (!audioPath) {
  console.error("Usage: node examples/node_client.mjs <audio_file>");
  process.exit(1);
}

const endpoint = process.env.MELODIST_URL || "http://127.0.0.1:8000";
const bytes = fs.readFileSync(audioPath);
const form = new FormData();
form.append("file", new Blob([bytes]), path.basename(audioPath));
form.append("source", "auto");
form.append("cleanup", "balanced");
form.append("harmonize", "true");

const res = await fetch(`${endpoint}/v1/analyze`, { method: "POST", body: form });
if (!res.ok) {
  console.error("Melodist API error:", res.status, await res.text());
  process.exit(1);
}

const data = await res.json();
console.log("Key:", `${data.musical_context.key.root} ${data.musical_context.key.mode}`, `(${data.harmony?.camelot_key})`);
console.log("Tempo:", data.musical_context.tempo_bpm, "BPM");
console.log("Detected Chords:", data.chords.map((c) => `${c.symbol} (${c.roman_numeral})`).join(" | ") || "(none)");
if (data.suggested_chords?.length) {
  console.log("Suggested Harmonization:", data.suggested_chords.map((c) => `${c.symbol} (${c.roman_numeral})`).join(" | "));
}
console.log("\n--- LLM Lead Sheet ---\n" + data.lead_sheet);
