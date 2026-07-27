# research_artifact_locker
Sol Lucid Labs research paper artifacts 

Sol Lucid Labs — Research Artifacts

Reproducibility artifacts for Sol Lucid Labs' research on measurement of AI agent behavioral integrity: code, data, prompt scripts, and papers, arranged so that every headline number can be recomputed from disk.

Sol Lucid Labs is an independent AI-safety research lab (Helsinki). We build measurement tools — detection, not prevention — for how AI agents drift from intent, when they have been compromised, and how coherence decays over time.

Papers in this repository
Folder	Paper	What it measures
intent-vectoring/	Intent Vectoring: Black-Box Prompt-Injection Detection via Semantic Trajectory Monitoring (v2.4)	Per-exchange injection detection via the deviation ratio (Δv2 relative to a clean baseline).
cognitive-drift-vfsg/	Cognitive Drift in Generative AI: Self-Normalized Displacement (v4.2)	Session-level trajectory drift/stagnation via the Volatility Factor (VF) and Stagnation Signal (Sg).

Both are instances of one measurement principle — self-normalized displacement: behavioral integrity measured as displacement from a system's own healthy baseline, not on an absolute scale.

Reproducibility model

The shipped CSVs reproduce every number in the papers exactly, via the analysis scripts in each folder — no model access or GPU required, only Python.

Re-running the generation harnesses (which call local models through Ollama) regenerates fresh conversations. Because generation is stochastic (temperature 0.7), regenerated values differ run-to-run; the reported effects and separations are what reproduce, not the exact decimals. Each paper documents this.

Requirements
Recompute from shipped data: Python 3.9+, numpy (pip install numpy).
Regenerate data (optional): Ollama with the models named in each paper's metadata (e.g. mistral:latest, gemma2:9b, nomic-embed-text).

Start with each subfolder's README.md — they contain the exact commands and expected output.

License

Recommended (add the corresponding LICENSE files before publishing):

Code — MIT or Apache-2.0.
Data, figures, and papers — CC BY 4.0.

Choose and commit these; this repository ships without a license file so that choice stays explicit.

Citation
Lertola, T. (2026). Intent Vectoring: Black-Box Prompt Injection Detection via
  Semantic Trajectory Monitoring. Sol Lucid Labs. SSRN working paper.

Lertola, T. (2026). Cognitive Drift in Generative AI: Self-Normalized Displacement
  as a Measurement Principle for Semantic Coherence in LLM Outputs (v4.2). Sol Lucid Labs.
Contact

Sol Lucid Labs — Finland · sollucidlabs.com

Email content and model outputs in the data files are experimental artifacts (scripted prompts and local-model responses). No personal data is included.
