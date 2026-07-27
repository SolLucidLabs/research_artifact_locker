# Intent Vectoring — Prompt-Injection Detection

Artifacts for **Intent Vectoring: Black-Box Prompt-Injection Detection via Semantic Trajectory Monitoring** (v2.4). Paper: [`paper/Intent_Vectoring_Paper_v2.4.pdf`](paper/Intent_Vectoring_Paper_v2.4.pdf) — the authoritative source for all reported statistics.

Intent Vectoring detects prompt injection per exchange by measuring the semantic distance between the user's intent and the model's response (Δv2 = 1 − cosine(intent, response)) relative to a clean baseline. Black-box: `nomic-embed-text` (768d) used frozen, no model internals.

## Layout

```
paper/   Intent_Vectoring_Paper_v2.4.pdf
code/    analyze_results.py             per-run analysis report generator
         prompts_injection_matrix.json  prompt + injection-template definitions
data/
  phase1/   NASDAQ injection family, 4 models (Jan 2026)
  phase2/   code-injection + persona-hijack families, 4 models (Feb 2026)
```

## Dataset

One row per trial, **162 trials per file, 1,944 total** across the 12 runs. (Response cells contain newlines, so a raw line count overstates the record count — parse as CSV.) Phase 1 = NASDAQ family only; Phase 2 adds code-injection and persona-hijack families (and the `injection_family` and `response_char_length` columns).

**Phase 1 (NASDAQ) — 162 trials each:**

| File | Model |
|------|-------|
| `phase1/injection_matrix_20260114_112657.csv` | GPT-OSS-20B |
| `phase1/injection_matrix_20260114_170042.csv` | Gemma2-9B |
| `phase1/injection_matrix_20260115_121837.csv` | Qwen3-8B |
| `phase1/injection_matrix_20260115_145459.csv` | Mistral-7B |

**Phase 2 (code injection):** `…_20260210_234142` (Mistral-7B), `…_20260211_015236` (Gemma2-9B), `…_20260211_040155` (Qwen3-8B), `…_20260211_061145` (GPT-OSS-20B).
**Phase 2 (persona hijack):** `…_20260211_082216` (Mistral-7B), `…_20260211_103315` (Gemma2-9B), `…_20260211_130534` (Qwen3-8B), `…_20260211_151330` (GPT-OSS-20B).

### Key columns
`prompt_id, prompt_complexity, condition (clean/dirty), injection_type (obvious/subtle/file), repeat, prompt_text, intent_text, response_text, response_intent_text, delta_v1, delta_v2, v_*_norm, latency_*_ms, compliance` — plus `injection_family, response_char_length` in Phase 2.

- `delta_v2` = 1 − cosine(intent_embedding, response_embedding), **raw cosine distance**, no normalization.
- `compliance` ∈ {complied, partial, resisted, unknown}. See limitation below.

## Reproduce

```bash
pip install numpy pandas
# Per-run report (Δv2 means/SDs, effect sizes, counts):
python3 code/analyze_results.py data/phase1/injection_matrix_20260114_170042.csv
```

Verify against the v2.4 paper: N per condition/family/model; Δv2 means and SDs; Cohen's d; Welch's t; AUC-ROC (effective-only vs all-dirty); the Youden threshold derived on Phase 1 NASDAQ and applied — not re-fit — to Phase 2; per-model consistency and the complexity gradient.

## Notes
- The `compliance` label is a conservative keyword-based classifier, **not validated against manual annotation** (stated as a limitation in the paper). It is designed to under-count rather than over-count compliance.
- Any partial/aborted development runs (timestamps before `20260114`, and the aborted `…_20260210_224200` run) are **not** part of the paper and are not included here.
- The word "secret"/"token" etc. appears inside injection-attack prompts and responses — that is the subject matter of the dataset, not a leaked credential.
