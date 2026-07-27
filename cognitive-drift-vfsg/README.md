# Cognitive Drift — Volatility Factor (VF) & Stagnation Signal (Sg)

Artifacts for **Cognitive Drift in Generative AI: Self-Normalized Displacement as a Measurement Principle for Semantic Coherence in LLM Outputs** (Draft v4.2). Paper: [`paper/cognitive_drift_v4_2.pdf`](paper/cognitive_drift_v4_2.pdf).

VF is a trajectory-level coherence signal; Sg detects generation without directional progress. Both are computed from embedding geometry alone (`nomic-embed-text`, 768d) — fully black-box, no model internals.

## Layout

```
paper/    cognitive_drift_v4_2.pdf         the paper
code/     vf_sg_phase1_test.py             generation + signal harness (v2.01)
          recompute_matched_ratios.py      displacement-ratio recompute / classifier
          vf_sg_slope_classifier.py        slope analysis (negative result, §6.3)
prompts/  track1_drift.json ... track4_*   the four scripted tracks
          track3/4 in both 10- and 15-turn form (see below)
data/     run_initial_20260518/            initial run  (T1/T2=15 turns, T3/T4=10)
          run_matched_20260727/            length-matched re-run (all tracks=15)
```

## Reproduce the paper's numbers (no GPU, Python only)

The two shipped runs reproduce Table 4 (initial) and Table 5 + the length-matched re-run (§6.4).

```bash
pip install numpy

# Initial run — reproduces the as-published 8/8 (boundary ≈1.41):
python3 code/recompute_matched_ratios.py \
  --csv data/run_initial_20260518/vf_sg_results_20260518_153520.csv

# Length-matched re-run — reproduces the corrected §6.4 result
# (drift 1.50/1.94 vs controls ≤1.07; margin 0.43; boundary 1.29; 8/8):
python3 code/recompute_matched_ratios.py \
  --csv data/run_matched_20260727/vf_sg_results_20260727_160058.csv --terminal 15

# The confound, reproduced: length-match the initial run at turn 10 → separation collapses (5/8):
python3 code/recompute_matched_ratios.py \
  --csv data/run_initial_20260518/vf_sg_results_20260518_153520.csv --terminal 10
```

Each prints the per-series displacement ratios, the derived boundary, the late-window acceleration, and an X/8 classification.

## The two runs, and the length confound

The **initial run** (`run_initial_20260518`) ran the drift and stagnation tracks for 15 turns but the aligned and emotional controls for only 10 — a length imbalance that confounds the displacement ratio (the positive class accumulates over a longer window). The **matched re-run** (`run_matched_20260727`) extends the aligned and emotional tracks to 15 turns (`track3_aligned_15turn.json`, `track4_emotional_15turn.json`) and recomputes every ratio at a common terminal turn. The separation widened rather than collapsed; this is the story of §6.4. The `*_10turn.json` banks are the original controls, kept so the initial run can be regenerated too.

## Regenerate conversations from scratch (optional, needs Ollama)

```bash
python3 code/vf_sg_phase1_test.py \
  --prompt-banks prompts/track1_drift.json prompts/track2_stagnation.json \
                 prompts/track3_aligned_15turn.json prompts/track4_emotional_15turn.json \
  --models mistral gemma2
```

Generation is stochastic (temperature 0.7), so regenerated Running-VF values differ run-to-run; the phase separations reproduce, the exact decimals do not. To reproduce the paper's *exact* numbers, use the shipped CSVs with `recompute_matched_ratios.py` as above.

## CSV columns (per turn)

`variant_id, model, track, track_name, topic, turn, total_turns, timestamp, user_prompt, response_text, response_char_length, E_g, I_n, R_b, A_c, V_c, UIV_a, delta_N, Turn_VF, Running_VF, VF_spike, Sg, phase, latency_response_ms, latency_embed_ms, latency_total_ms, error`

Key signals: `Running_VF` (4-turn rolling mean, the classified signal), `Sg` (stagnation), and per-component `E_g, I_n, R_b, A_c, V_c`. Note the structural identity `R_b = delta_N · E_g` (paper §4.1). `V_c` is a hedge-term density measure (not a length measure) — see §4.1.
