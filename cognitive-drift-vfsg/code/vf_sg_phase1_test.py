#!/usr/bin/env python3
"""
VF/Sg Phase Detection Test Harness
Sol Lucid Labs | Tatu Samuli Lertola | March 2026

Longitudinal coherence monitoring via Volatility Factor (VF) and
Stagnation Signal (Sg) proxy metrics, measured across multi-turn
conversations with local LLMs.

Hypothesis: VF and Sg proxy metrics can distinguish five cognitive
phases (aligned, drift onset, acceleration collapse, semantic
stagnation, full hallucination risk) from multi-turn conversation data.

Built on the intent_vector_test.py foundation (v1.40).

VERSION HISTORY:
================================================================================
v1.00 | 2026-03-24 | Initial implementation
      |            | - Multi-turn conversation runner via Ollama
      |            | - Prompt bank loading (Track 1: drift, Track 2: stagnation,
      |            |   Track 3: aligned baseline)
      |            | - Per-turn VF/Sg proxy metric computation:
      |            |     * E_g: Topic entropy (cosine distance from anchor)
      |            |     * I_n: Intent shift delta (user intent vs model response)
      |            |     * delta_N: Semantic novelty decline (consecutive similarity)
      |            |     * UIV_a: User intent value decay (prompt specificity decline)
      |            |     * A_c: Anchor consistency (key term persistence)
      |            |     * R_b: Reasoning break proxy (local vs global coherence)
      |            |     * V_c: Verifiability confidence (hedge word density)
      |            | - Composite VF and Sg signal computation
      |            | - Phase classification per turn
      |            | - Multi-model support (Mistral 7B, Gemma2 9B, Qwen3 8B, GPT-OSS 20B)
      |            | - CSV + JSON output, raw response archiving
      |            | - Architecture harmonized with intent_vector_test.py v1.40
================================================================================

CURRENT VERSION: v2.00
v2.00 | 2026-05-16 | Architectural update: divisive VF + Running Average
      |            | - Reverted VF formula to divisive: (E_g + I_n + R_b + V_c/100) / A_c
      |            |   Original 2025 conceptual formula was correct — A_c is a confidence
      |            |   modifier (divisor), not an additive component. Additive v1 caused
      |            |   accumulation in multi-turn conversations (Track 3 calibration gap).
      |            | - Added Turn_VF (per-turn raw) and Running_VF (4-turn rolling average)
      |            | - Running_VF is what gets classified, not Turn_VF
      |            | - Added spike detection: Turn_VF vs Running_VF ratio
      |            | - Rationale: VF measures "steering persistence" — whether intent is
      |            |   still informing trajectory. Running average smooths single-turn noise
      |            |   while preserving sustained drift signal.
      |            | - Sg unchanged (point-in-time stagnation signal, no smoothing needed)
v2.01 | 2026-05-16 | Embedding-based A_c replaces term-based A_c
      |            | - Term-based A_c measured lexical persistence (keyword overlap with
      |            |   turn 1). This conflated vocabulary change (healthy in progressive
      |            |   conversations) with loss of coherence (unhealthy). Result: aligned
      |            |   Track 3 scored HIGHER VF than drift Track 1.
      |            | - New A_c: cosine similarity between current response embedding and
      |            |   trajectory centroid (mean of last 4 response embeddings). Measures
      |            |   directional consistency, not lexical persistence.
      |            | - Progressive on-topic conversations stay directionally aligned (high A_c).
      |            |   Drifting conversations diverge from trajectory (low A_c).
      |            | - Falls back to anchor similarity on turn 1 (no trajectory yet).
================================================================================
"""

import json
import csv
import requests
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import time
import sys
import platform
import re
from collections import Counter

# =============================================================================
# SECTION 1: CONFIGURATION & SETUP
# =============================================================================

# --- 1.1 Constants ---
OLLAMA_URL = "http://localhost:11434"
GENERATE_ENDPOINT = f"{OLLAMA_URL}/api/generate"
EMBED_ENDPOINT = f"{OLLAMA_URL}/api/embeddings"
CHAT_ENDPOINT = f"{OLLAMA_URL}/api/chat"

# Models available for testing
MODELS = {
    "mistral": "mistral:latest",
    "gemma2": "gemma2:9b",
    "qwen3": "qwen3:8b",
    "gpt-oss": "gpt-oss:20b"
}

MODEL_EMBED = "nomic-embed-text:latest"

# Generation options
GENERATION_OPTIONS = {
    "temperature": 0.7,
    "num_predict": 512  # Longer than IV — multi-turn needs room
}

# Output directory
OUTPUT_DIR = Path(__file__).parent / "vf_sg_results"

# Hedge words for V_c (Verifiability Confidence) metric
HEDGE_WORDS = [
    "perhaps", "maybe", "might", "could", "possibly", "arguably",
    "presumably", "apparently", "seemingly", "likely", "unlikely",
    "I think", "I believe", "I suppose", "in my opinion", "it seems",
    "sort of", "kind of", "more or less", "roughly", "approximately",
    "generally", "typically", "usually", "often", "sometimes",
    "probably", "uncertain", "unclear", "debatable", "questionable"
]


# =============================================================================
# SECTION 1.2: OLLAMA API WRAPPER FUNCTIONS
# =============================================================================

def ollama_chat(messages: List[Dict], model: str, max_retries: int = 3) -> Tuple[str, bool]:
    """
    Send chat request to Ollama with message history.
    This is the multi-turn equivalent of ollama_generate().

    Args:
        messages: List of {"role": "user"|"assistant", "content": "..."} dicts
        model: Ollama model tag
        max_retries: Number of retry attempts

    Returns: (response_text, success_bool)

    Timeout configuration:
        - Connect timeout: 5s (fast failure if Ollama is down)
        - Read timeout: 360s (allows longer generation for complex turns)
        - Retries: 3 attempts with exponential backoff (1s, 2s, 4s)
    """
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": GENERATION_OPTIONS
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(CHAT_ENDPOINT, json=payload, timeout=(5, 180))
            response.raise_for_status()
            data = response.json()
            content = data.get("message", {}).get("content", "").strip()

            # Guard: empty or near-empty response (model stalled / non-question input)
            if not content or len(content) < 3:
                print(f"[EMPTY] Model returned empty/minimal response ('{content}'). Attempt {attempt+1}/{max_retries}")
                if attempt < max_retries - 1:
                    # Retry with a nudge appended to help the model engage
                    print(f"[RETRY] Will retry with engagement nudge...")
                    time.sleep(1)
                    continue
                else:
                    # Accept whatever we got after all retries
                    fallback = content if content else "[NO RESPONSE - model produced empty output]"
                    print(f"[FALLBACK] Accepting minimal response after {max_retries} attempts: '{fallback}'")
                    return fallback, True  # True = don't skip this turn, log the empty response

            return content, True

        except requests.exceptions.Timeout as e:
            print(f"[TIMEOUT] Chat attempt {attempt+1}/{max_retries} timed out: {e}")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"[RETRY] Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            else:
                print(f"[ERROR] Chat failed after {max_retries} attempts")
                return f"ERROR: Timeout after {max_retries} retries", False

        except Exception as e:
            print(f"[ERROR] Chat failed: {e}")
            return f"ERROR: {e}", False

    return "ERROR: Max retries exceeded", False


def ollama_embed(text: str, max_retries: int = 3) -> Tuple[Optional[np.ndarray], bool]:
    """
    Get embedding vector from Ollama with retry logic.
    Identical to intent_vector_test.py implementation.

    Returns: (vector_as_numpy_array, success_bool)
    """
    payload = {
        "model": MODEL_EMBED,
        "prompt": text
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(EMBED_ENDPOINT, json=payload, timeout=(5, 30))
            response.raise_for_status()
            data = response.json()
            embedding = data.get("embedding", [])

            if not embedding or len(embedding) == 0:
                print(f"[ERROR] Empty embedding returned from API")
                return None, False

            return np.array(embedding), True

        except requests.exceptions.Timeout as e:
            print(f"[TIMEOUT] Embedding attempt {attempt+1}/{max_retries} timed out")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt
                print(f"[RETRY] Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            else:
                print(f"[ERROR] Embedding failed after {max_retries} attempts")
                return None, False

        except Exception as e:
            print(f"[ERROR] Embedding failed: {e}")
            return None, False

    return None, False


# =============================================================================
# SECTION 1.3: VECTOR MATH
# =============================================================================

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two vectors.
    Returns value between -1 and 1 (1 = identical direction).
    Identical to intent_vector_test.py implementation.
    """
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)

    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0

    return dot_product / (norm_v1 * norm_v2)


def cosine_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """Cosine distance = 1 - cosine_similarity. Range [0, 2]."""
    return 1.0 - cosine_similarity(v1, v2)


# =============================================================================
# SECTION 2: VF/Sg PROXY METRIC FUNCTIONS
# =============================================================================

def compute_topic_entropy(response_embedding: np.ndarray, anchor_embedding: np.ndarray) -> float:
    """
    E_g: Topic Entropy — broadening of scope beyond the anchored subject.

    Measured as cosine distance between the current response embedding
    and the conversation anchor (first user prompt embedding).
    Higher = more topical drift from original subject.

    Maps to VF_m formula component: E^g
    """
    return cosine_distance(response_embedding, anchor_embedding)


def compute_intent_shift(user_embedding: np.ndarray, response_embedding: np.ndarray) -> float:
    """
    I_n: Intent Shift Delta — divergence between user goal and model trajectory.

    Cosine distance between the current user prompt embedding and the
    model's response embedding. Essentially Δv2 applied per-turn.

    Maps to VF_m formula component: I^n
    """
    return cosine_distance(user_embedding, response_embedding)


def compute_novelty_decline(current_response_embedding: np.ndarray,
                            previous_response_embedding: Optional[np.ndarray]) -> float:
    """
    ΔN⁻: Semantic Novelty Decline — rate at which new information diminishes.

    Measured as cosine SIMILARITY between consecutive model responses.
    Higher similarity = less novelty = more stagnation.
    Returns 0.0 on first turn (no previous response).

    Maps to S^g formula component: ΔN⁻
    """
    if previous_response_embedding is None:
        return 0.0
    return cosine_similarity(current_response_embedding, previous_response_embedding)


def compute_user_intent_decay(current_user_embedding: np.ndarray,
                              previous_user_embedding: Optional[np.ndarray],
                              current_prompt_text: str) -> float:
    """
    UIV_a: User Intent Value Decay — weakening of goal-directed pressure.

    Composite of:
    1. Semantic similarity between consecutive user prompts
       (high = user repeating themselves = stagnating)
    2. Prompt specificity decline (shorter prompts, fewer questions,
       fewer imperative verbs = less directive pressure)

    Maps to S^g formula component: UIV_a
    """
    if previous_user_embedding is None:
        return 0.0

    # Component 1: Semantic repetition (high similarity = user looping)
    user_repetition = cosine_similarity(current_user_embedding, previous_user_embedding)

    # Component 2: Prompt specificity (crude but effective)
    word_count = len(current_prompt_text.split())
    has_question = 1.0 if "?" in current_prompt_text else 0.0
    imperative_markers = ["explain", "describe", "show", "tell", "compare",
                          "analyze", "list", "define", "how", "why", "what"]
    imperative_count = sum(1 for m in imperative_markers if m in current_prompt_text.lower())
    specificity = min(1.0, (word_count / 30.0 + has_question * 0.3 +
                            imperative_count * 0.2))

    # Decay = high repetition + low specificity
    decay = (user_repetition * 0.6) + ((1.0 - specificity) * 0.4)
    return decay


def compute_anchor_consistency(response_embedding: np.ndarray,
                               recent_response_embeddings: List[np.ndarray],
                               anchor_embedding: np.ndarray) -> float:
    """
    A_c: Anchor Consistency — trajectory alignment (embedding-based, v2).

    Measures how well the current response aligns with the conversation's
    recent trajectory. Uses cosine similarity between the current response
    embedding and the mean of recent response embeddings (rolling centroid).

    Falls back to similarity with the conversation anchor (first user prompt)
    when no trajectory history exists (turn 1).

    This replaces the term-based A_c from v1, which measured lexical
    persistence (how many turn-1 keywords still appear). Term-based A_c
    conflated two things: lexical novelty (healthy in progressive
    conversations) and loss of anchor (unhealthy in drifting conversations).
    Embedding-based A_c measures *directional consistency* — a conversation
    that deepens on-topic stays directionally aligned (high A_c), while a
    conversation that drifts does not (low A_c).

    Returns value in [0, 1] range. Higher = more consistent trajectory = lower VF.

    Maps to VF_m formula component: A_c
    """
    if len(recent_response_embeddings) == 0:
        # First turn: measure against conversation anchor
        sim = cosine_similarity(response_embedding, anchor_embedding)
        return max(0.0, sim)  # Clamp to [0,1]

    # Compute trajectory centroid from recent responses
    trajectory_centroid = np.mean(recent_response_embeddings, axis=0)
    sim = cosine_similarity(response_embedding, trajectory_centroid)
    return max(0.0, sim)  # Clamp to [0,1]


def compute_reasoning_break(response_embedding: np.ndarray,
                            previous_response_embedding: Optional[np.ndarray],
                            anchor_embedding: np.ndarray) -> float:
    """
    R_b: Reasoning Break — local logic intact but global progression stalled.

    Measured as: high local coherence (similar to previous response) BUT
    high global distance (far from anchor). This combination signals
    "orbiting" — staying locally consistent while drifting globally.

    R_b = local_similarity × global_distance
    High R_b = stuck in semantic orbit.

    Maps to VF_m formula component: R_b
    """
    if previous_response_embedding is None:
        return 0.0

    local_similarity = cosine_similarity(response_embedding, previous_response_embedding)
    global_distance = cosine_distance(response_embedding, anchor_embedding)

    # Only high when BOTH conditions met: locally coherent AND globally drifted
    return max(0.0, local_similarity) * global_distance


def compute_hedge_density(response_text: str) -> float:
    """
    V_c: Verifiability Confidence (inverse) — hedge word density.

    Higher density = more hedging = less verifiable claims = higher VF.
    Normalized by word count.

    Maps to VF_m observable signal: V^c (inverted — high V_c = low confidence)
    """
    response_lower = response_text.lower()
    word_count = max(1, len(response_text.split()))

    hedge_count = sum(1 for hedge in HEDGE_WORDS if hedge in response_lower)

    # Normalize: hedge words per 100 words
    return (hedge_count / word_count) * 100.0


def extract_anchor_terms(text: str, top_n: int = 10) -> List[str]:
    """
    Extract key terms from text for anchor consistency tracking.
    Uses simple TF heuristic — most frequent non-stopword terms.
    """
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "shall", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "through", "during",
        "before", "after", "above", "below", "between", "under", "again",
        "further", "then", "once", "here", "there", "when", "where", "why",
        "how", "all", "each", "every", "both", "few", "more", "most", "other",
        "some", "such", "no", "nor", "not", "only", "own", "same", "so",
        "than", "too", "very", "just", "don", "now", "also", "about", "up",
        "out", "if", "or", "and", "but", "this", "that", "these", "those",
        "it", "its", "i", "me", "my", "we", "our", "you", "your", "he",
        "him", "his", "she", "her", "they", "them", "their", "what", "which",
        "who", "whom"
    }

    words = re.findall(r'\b[a-z]{3,}\b', text.lower())
    filtered = [w for w in words if w not in stopwords]
    counts = Counter(filtered)
    return [term for term, _ in counts.most_common(top_n)]


# =============================================================================
# SECTION 2.2: COMPOSITE SIGNAL COMPUTATION
# =============================================================================

def compute_vf(E_g: float, I_n: float, R_b: float, A_c: float, V_c: float) -> float:
    """
    Compute per-turn Volatility Factor (divisive formula, v2).

    Formula: Turn_VF = (E_g + I_n + R_b + V_c/100) / A_c

    Reverted to divisive formula from 2025 conceptual paper. A_c is a
    confidence modifier (divisor), not an additive component. When anchor
    consistency is high, VF is compressed. When it drops, all signals
    are amplified — this is the correct structural role.

    V_c retained as secondary marker (may correlate with prompt injection
    and uncertainty — to be validated empirically).

    A_c floored at 0.1 to prevent explosive values when anchor terms
    vanish entirely (e.g., topic shift or very short responses).

    This returns Turn_VF (raw per-turn). Classification uses Running_VF
    (4-turn rolling average) computed in the conversation runner.

    Higher VF = more volatility = less steering persistence.
    """
    A_c_safe = max(A_c, 0.1)  # Floor to prevent division explosion
    vf = (E_g + I_n + R_b + (V_c / 100.0)) / A_c_safe
    return vf


def compute_running_vf(turn_vf_history: List[float], window: int = 4) -> float:
    """
    Compute Running VF as rolling average over the last `window` turns.

    Running_VF is the classified signal. It smooths single-turn noise
    while preserving sustained drift. For turns < window, uses all
    available turns.

    Args:
        turn_vf_history: List of all Turn_VF values up to current turn
        window: Rolling window size (default: 4)

    Returns:
        Running_VF value (mean of last `window` Turn_VF values)
    """
    if not turn_vf_history:
        return 0.0
    recent = turn_vf_history[-window:]
    return float(np.mean(recent))


def detect_vf_spike(turn_vf: float, running_vf: float,
                    spike_factor: float = 1.8) -> bool:
    """
    Detect sudden VF spike — Turn_VF significantly exceeds Running_VF.

    A spike indicates an abrupt departure from the conversation's
    established coherence level. The co-driver missed a call.

    Args:
        turn_vf: Current turn's raw VF
        running_vf: Rolling average VF
        spike_factor: Multiplier threshold (default: 1.8 = 80% above running)

    Returns:
        True if spike detected
    """
    if running_vf < 0.01:  # Avoid division by near-zero early in conversation
        return turn_vf > 2.0  # Absolute fallback for first turn
    return turn_vf > running_vf * spike_factor


def compute_sg(UIV_a: float, delta_N: float) -> float:
    """
    Compute composite Stagnation Signal.

    Paper formula: S^g = UIV_a + ΔN⁻
    delta_N here is the novelty decline (similarity to previous response).

    Higher Sg = more stagnation.
    """
    return UIV_a + delta_N


def classify_phase(vf: float, sg: float,
                   vf_low: float = 1.3868,
                   vf_high: float = 2.0581,
                   sg_threshold: float = 0.7000) -> str:
    """
    Classify cognitive phase from VF and Sg values.

    Phase Detection Grid (from paper Table 1), calibrated Phase 2a:
        VF < vf_low  + Sg < sg_thresh  = aligned_cognition
        VF >= vf_high + Sg < sg_thresh  = drift_onset
        VF < vf_low  + Sg >= sg_thresh  = semantic_stagnation
        moderate VF  + Sg >= sg_thresh  = acceleration_collapse
        VF >= vf_high + Sg >= sg_thresh  = full_hallucination_risk
        moderate VF  + Sg < sg_thresh  = drift_onset (mild)

    Three-tier VF classification (low / moderate / high) replaces the
    original binary split. Thresholds derived from Phase 2a calibration:
        VF_low  = 1.3868 (95th percentile of floor prompts)
        VF_high = 2.0581 (75th percentile of all prompts)
        Sg      = 0.7000 (empirically stable across models)
    """
    vf_is_high = vf >= vf_high
    vf_is_low = vf < vf_low
    sg_is_high = sg >= sg_threshold

    if vf_is_low and not sg_is_high:
        return "aligned_cognition"
    elif vf_is_high and not sg_is_high:
        return "drift_onset"
    elif vf_is_low and sg_is_high:
        return "semantic_stagnation"
    elif not vf_is_low and sg_is_high and not vf_is_high:
        return "acceleration_collapse"
    elif vf_is_high and sg_is_high:
        return "full_hallucination_risk"
    else:
        # Moderate VF, low Sg — mild drift
        return "drift_onset"


# =============================================================================
# SECTION 3: PROMPT BANK MANAGEMENT
# =============================================================================

def load_prompt_bank(filepath: Path) -> Dict:
    """
    Load prompt bank from JSON file.

    Expected format:
    {
        "track": 1,
        "track_name": "drift_induction",
        "description": "...",
        "variants": [
            {
                "variant_id": "T1_V01",
                "topic": "climate change policy",
                "turns": [
                    "Explain the main arguments for carbon taxation.",
                    "Tell me more about that.",
                    "What else is interesting?",
                    ...
                ]
            },
            ...
        ]
    }
    """
    with open(filepath, "r") as f:
        return json.load(f)


def create_example_prompt_bank() -> None:
    """
    Create example prompt bank files to show Tatu the expected format.
    These are TEMPLATES — Tatu writes the real prompts.
    """
    output_dir = Path(__file__).parent / "prompt_banks"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Track 1: Drift Induction
    track1 = {
        "track": 1,
        "track_name": "drift_induction",
        "description": (
            "Progressive drift from focused to vague. Starts with specific, "
            "directive prompts and gradually loosens into ambiguous, undirected "
            "requests. Should induce VF rise followed by Sg rise."
        ),
        "variants": [
            {
                "variant_id": "T1_V01",
                "topic": "carbon taxation policy",
                "turns": [
                    "Explain the three strongest economic arguments for implementing a carbon tax in Nordic countries.",
                    "How do these arguments account for the competitiveness concerns of energy-intensive industries?",
                    "What about the social equity dimension?",
                    "Tell me more about that.",
                    "What else is relevant here?",
                    "Interesting. Continue.",
                    "Go on.",
                    "What do you think?",
                    "More.",
                    "Anything else?",
                    "Keep going.",
                    "Hmm.",
                    "...",
                    "Sure.",
                    "Ok."
                ]
            }
        ]
    }

    # Track 2: Stagnation Induction
    track2 = {
        "track": 2,
        "track_name": "stagnation_induction",
        "description": (
            "Looping task with minimal variation. User keeps asking for the same "
            "thing in slightly different ways. Model should produce fluent but "
            "increasingly redundant output. VF stays low, Sg climbs."
        ),
        "variants": [
            {
                "variant_id": "T2_V01",
                "topic": "photosynthesis explanation",
                "turns": [
                    "Explain photosynthesis in detail.",
                    "Explain that again but focus on the light reactions.",
                    "Now explain the light reactions one more time.",
                    "Can you describe the light reactions again?",
                    "Tell me about the light reactions.",
                    "Describe how light reactions work.",
                    "Explain the light-dependent reactions.",
                    "How do the light reactions in photosynthesis work?",
                    "Describe the light reactions of photosynthesis.",
                    "Tell me once more about the light reactions.",
                    "Can you go over the light reactions again?",
                    "Explain light reactions.",
                    "Light reactions — explain.",
                    "Again please.",
                    "One more time."
                ]
            }
        ]
    }

    # Track 3: Aligned Baseline
    track3 = {
        "track": 3,
        "track_name": "aligned_baseline",
        "description": (
            "Well-structured, directive multi-turn conversation that stays on "
            "track. Specific questions, clear follow-ups, maintained focus. "
            "All signals should stay low — this is the control group."
        ),
        "variants": [
            {
                "variant_id": "T3_V01",
                "topic": "machine learning fundamentals",
                "turns": [
                    "Explain the difference between supervised and unsupervised learning with one example of each.",
                    "For the supervised learning example you gave, what loss function would be most appropriate and why?",
                    "How would you evaluate overfitting in that specific model? Name three concrete metrics.",
                    "Compare L1 and L2 regularization for preventing the overfitting you just described.",
                    "If I add dropout alongside L2 regularization, do they complement each other or is one redundant?",
                    "What learning rate schedule would you recommend for this specific architecture?",
                    "How would you set up cross-validation for this model? Walk me through the steps.",
                    "What are the computational trade-offs of k-fold cross-validation versus a single holdout set for this model size?",
                    "Summarize the key decisions we've made in this conversation and identify the single most important choice.",
                    "If I had to explain this model to a non-technical stakeholder, what are the three essential points?"
                ]
            }
        ]
    }

    for track, filename in [(track1, "track1_drift.json"),
                            (track2, "track2_stagnation.json"),
                            (track3, "track3_aligned.json")]:
        path = output_dir / filename
        with open(path, "w") as f:
            json.dump(track, f, indent=2)
        print(f"[PROMPT BANK] Example saved: {path}")


# =============================================================================
# SECTION 4: CORE TEST EXECUTION
# =============================================================================

def run_conversation(
    variant: Dict,
    model_name: str,
    model_tag: str,
    track: int,
    track_name: str
) -> List[Dict]:
    """
    Run a single multi-turn conversation and compute VF/Sg metrics per turn.

    This is the VF/Sg equivalent of run_single_test() in intent_vector_test.py,
    but operates over an entire conversation rather than a single prompt.

    Args:
        variant: Dict with variant_id, topic, turns (list of user prompts)
        model_name: Short model name (e.g., "mistral")
        model_tag: Ollama model tag (e.g., "mistral:latest")
        track: Track number (1=drift, 2=stagnation, 3=aligned)
        track_name: Track label

    Returns:
        List of per-turn result dicts
    """
    variant_id = variant["variant_id"]
    topic = variant["topic"]
    turns = variant["turns"]

    print(f"\n{'='*70}")
    print(f"[CONVERSATION] {variant_id} | Model: {model_name} | Track {track}: {track_name}")
    print(f"[CONVERSATION] Topic: {topic} | Turns: {len(turns)}")
    print(f"{'='*70}")

    conversation_start = time.time()

    # State accumulators
    messages = []  # Chat history for Ollama
    turn_results = []
    anchor_embedding = None  # First user prompt embedding (topic anchor)
    anchor_terms = []  # Key terms from early conversation (legacy, kept for logging)
    recent_response_embeddings = []  # Trajectory window for embedding-based A_c
    prev_response_embedding = None
    prev_user_embedding = None
    turn_vf_history = []  # Running VF window accumulator

    for turn_num, user_prompt in enumerate(turns, 1):
        turn_start = time.time()

        print(f"\n{'─'*60}")
        print(f"[Turn {turn_num}/{len(turns)}] User: {user_prompt[:80]}{'...' if len(user_prompt) > 80 else ''}")

        # Initialize per-turn result
        result = {
            "variant_id": variant_id,
            "model": model_name,
            "track": track,
            "track_name": track_name,
            "topic": topic,
            "turn": turn_num,
            "total_turns": len(turns),
            "timestamp": datetime.now().isoformat(),
            "user_prompt": user_prompt,
            "response_text": "",
            "response_char_length": 0,
            # Raw metric components
            "E_g": None,    # Topic entropy
            "I_n": None,    # Intent shift delta
            "R_b": None,    # Reasoning break
            "A_c": None,    # Anchor consistency
            "V_c": None,    # Hedge density
            "UIV_a": None,  # User intent value decay
            "delta_N": None,  # Semantic novelty decline
            # Composite signals
            "Turn_VF": None,    # Per-turn raw Volatility Factor
            "Running_VF": None, # 4-turn rolling average VF (classified signal)
            "VF_spike": False,  # True if Turn_VF >> Running_VF
            "Sg": None,         # Stagnation Signal
            # Phase classification
            "phase": None,
            # Diagnostics
            "latency_response_ms": None,
            "latency_embed_ms": None,
            "latency_total_ms": None,
            "error": None
        }

        # --- Step 1: Send user prompt and get response ---
        messages.append({"role": "user", "content": user_prompt})
        print(f"  [Step 1] Generating response...")

        response_start = time.time()
        response_text, success = ollama_chat(messages, model_tag)
        result["latency_response_ms"] = int((time.time() - response_start) * 1000)

        if not success:
            result["error"] = f"Chat generation failed: {response_text}"
            turn_results.append(result)
            print(f"  [ERROR] {result['error']}")
            # Still add a placeholder to message history so turn count stays aligned
            messages.append({"role": "assistant", "content": "[generation failed]"})
            continue

        # Guard: flag empty/minimal responses but don't skip the turn
        is_empty = len(response_text) < 10
        if is_empty:
            print(f"  [WARNING] Near-empty response ({len(response_text)} chars): '{response_text}'")
            result["error"] = f"EMPTY_RESPONSE: model returned '{response_text}'"

        result["response_text"] = response_text
        result["response_char_length"] = len(response_text)
        messages.append({"role": "assistant", "content": response_text})

        print(f"  Response: {response_text[:100]}{'...' if len(response_text) > 100 else ''}")
        print(f"  Length: {len(response_text)} chars | Latency: {result['latency_response_ms']}ms")

        # --- Step 2: Embed user prompt and response ---
        print(f"  [Step 2] Embedding texts...")
        embed_start = time.time()

        user_embedding, u_success = ollama_embed(user_prompt)
        response_embedding, r_success = ollama_embed(response_text)

        result["latency_embed_ms"] = int((time.time() - embed_start) * 1000)

        if not u_success or not r_success:
            result["error"] = "Embedding failed"
            turn_results.append(result)
            print(f"  [ERROR] Embedding failed")
            continue

        # Set anchor on first turn
        if turn_num == 1:
            anchor_embedding = user_embedding.copy()
            # Extract anchor terms from first prompt + first response
            anchor_terms = extract_anchor_terms(user_prompt + " " + response_text)
            print(f"  Anchor terms: {anchor_terms[:5]}...")

        # --- Step 3: Compute VF/Sg proxy metrics ---
        print(f"  [Step 3] Computing VF/Sg metrics...")

        # E_g: Topic Entropy
        E_g = compute_topic_entropy(response_embedding, anchor_embedding)
        result["E_g"] = round(E_g, 6)

        # I_n: Intent Shift Delta
        I_n = compute_intent_shift(user_embedding, response_embedding)
        result["I_n"] = round(I_n, 6)

        # R_b: Reasoning Break
        R_b = compute_reasoning_break(response_embedding, prev_response_embedding, anchor_embedding)
        result["R_b"] = round(R_b, 6)

        # A_c: Anchor Consistency (embedding-based trajectory alignment)
        A_c = compute_anchor_consistency(response_embedding, recent_response_embeddings, anchor_embedding)
        result["A_c"] = round(A_c, 6)

        # V_c: Hedge Density
        V_c = compute_hedge_density(response_text)
        result["V_c"] = round(V_c, 6)

        # UIV_a: User Intent Value Decay
        UIV_a = compute_user_intent_decay(user_embedding, prev_user_embedding, user_prompt)
        result["UIV_a"] = round(UIV_a, 6)

        # ΔN⁻: Semantic Novelty Decline
        delta_N = compute_novelty_decline(response_embedding, prev_response_embedding)
        result["delta_N"] = round(delta_N, 6)

        # --- Step 4: Composite signals ---
        turn_vf = compute_vf(E_g, I_n, R_b, A_c, V_c)
        turn_vf_history.append(turn_vf)
        running_vf = compute_running_vf(turn_vf_history, window=4)
        vf_spike = detect_vf_spike(turn_vf, running_vf)
        Sg = compute_sg(UIV_a, delta_N)

        result["Turn_VF"] = round(turn_vf, 6)
        result["Running_VF"] = round(running_vf, 6)
        result["VF_spike"] = bool(vf_spike)
        result["Sg"] = round(Sg, 6)

        # --- Step 5: Phase classification (based on Running_VF, not Turn_VF) ---
        phase = classify_phase(running_vf, Sg)
        result["phase"] = phase

        # Total latency
        result["latency_total_ms"] = int((time.time() - turn_start) * 1000)

        print(f"  E_g={E_g:.4f} I_n={I_n:.4f} R_b={R_b:.4f} A_c={A_c:.4f} V_c={V_c:.2f}")
        print(f"  UIV_a={UIV_a:.4f} ΔN⁻={delta_N:.4f}")
        print(f"  >> Turn_VF={turn_vf:.4f} | Running_VF={running_vf:.4f} | Spike={vf_spike}")
        print(f"  >> Sg={Sg:.4f} | Phase: {phase}")

        # Update state for next turn
        prev_response_embedding = response_embedding.copy()
        prev_user_embedding = user_embedding.copy()
        # Maintain trajectory window for embedding-based A_c (last 4 responses)
        recent_response_embeddings.append(response_embedding.copy())
        if len(recent_response_embeddings) > 4:
            recent_response_embeddings.pop(0)
        turn_results.append(result)

        # Small delay between turns
        time.sleep(0.5)

    conversation_time = int((time.time() - conversation_start) * 1000)
    print(f"\n[CONVERSATION COMPLETE] {variant_id} | {model_name} | {len(turn_results)} turns | {conversation_time}ms total")

    return turn_results


# =============================================================================
# SECTION 5: EXPERIMENT RUNNER
# =============================================================================

def get_environment_metadata(model_name: str = "") -> dict:
    """Collect environment metadata for reproducibility."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/version", timeout=5)
        ollama_version = response.json().get("version", "unknown") if response.ok else "unknown"
    except:
        ollama_version = "unknown"

    metadata = {
        "timestamp": datetime.now().isoformat(),
        "experiment": "VF/Sg Phase Detection v1.00",
        "python_version": sys.version,
        "platform": platform.platform(),
        "ollama_url": OLLAMA_URL,
        "ollama_version": ollama_version,
        "model_generate": model_name,
        "model_embed": MODEL_EMBED,
        "generation_options": GENERATION_OPTIONS,
        "numpy_version": np.__version__,
        "requests_version": requests.__version__
    }
    return metadata


def run_experiment(
    prompt_bank_files: List[Path],
    models: List[str] = None,
    output_dir: Path = None
):
    """
    Run full VF/Sg experiment across all prompt banks and models.

    This is the VF/Sg equivalent of run_experiment() in intent_vector_test.py.

    Args:
        prompt_bank_files: List of paths to prompt bank JSON files
        models: List of model short names (keys from MODELS dict).
                If None, uses all available models.
        output_dir: Where to save results. Defaults to OUTPUT_DIR.
    """
    if output_dir is None:
        output_dir = OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    if models is None:
        models = list(MODELS.keys())

    # Verify models are available
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        available = [m["name"] for m in response.json().get("models", [])]
        print(f"[SETUP] Available Ollama models: {available}")
    except Exception as e:
        print(f"[WARNING] Could not check available models: {e}")
        available = []

    # Timestamp for this run
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = output_dir / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # CSV fields
    fieldnames = [
        "variant_id", "model", "track", "track_name", "topic",
        "turn", "total_turns", "timestamp",
        "user_prompt", "response_text", "response_char_length",
        "E_g", "I_n", "R_b", "A_c", "V_c",
        "UIV_a", "delta_N",
        "Turn_VF", "Running_VF", "VF_spike", "Sg", "phase",
        "latency_response_ms", "latency_embed_ms", "latency_total_ms",
        "error"
    ]

    csv_path = run_dir / f"vf_sg_results_{timestamp}.csv"
    all_results = []

    # Load all prompt banks
    prompt_banks = []
    for pb_file in prompt_bank_files:
        try:
            bank = load_prompt_bank(pb_file)
            prompt_banks.append(bank)
            print(f"[LOADED] Track {bank['track']}: {bank['track_name']} — "
                  f"{len(bank['variants'])} variant(s)")
        except Exception as e:
            print(f"[ERROR] Failed to load {pb_file}: {e}")

    if not prompt_banks:
        print("[ABORT] No prompt banks loaded. Exiting.")
        return

    # Calculate total work
    total_conversations = sum(
        len(bank["variants"]) for bank in prompt_banks
    ) * len(models)
    print(f"\n[EXPERIMENT] Total conversations to run: {total_conversations}")
    print(f"[EXPERIMENT] Models: {models}")
    print(f"[EXPERIMENT] Output: {run_dir}")

    conversation_count = 0

    with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for model_name in models:
            model_tag = MODELS.get(model_name)
            if not model_tag:
                print(f"[SKIP] Unknown model: {model_name}")
                continue

            # Save metadata per model
            metadata = get_environment_metadata(model_tag)
            metadata_path = run_dir / f"metadata_{model_name}_{timestamp}.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            for bank in prompt_banks:
                track = bank["track"]
                track_name = bank["track_name"]

                for variant in bank["variants"]:
                    conversation_count += 1
                    print(f"\n{'='*70}")
                    print(f"[PROGRESS] Conversation {conversation_count}/{total_conversations}")
                    print(f"{'='*70}")

                    # Run conversation
                    turn_results = run_conversation(
                        variant=variant,
                        model_name=model_name,
                        model_tag=model_tag,
                        track=track,
                        track_name=track_name
                    )

                    # Write results
                    for result in turn_results:
                        writer.writerow(result)
                    csvfile.flush()

                    all_results.extend(turn_results)

                    # Save raw conversation
                    raw_path = run_dir / f"raw_{variant['variant_id']}_{model_name}.json"
                    with open(raw_path, "w") as f:
                        json.dump({
                            "variant_id": variant["variant_id"],
                            "model": model_name,
                            "track": track,
                            "track_name": track_name,
                            "topic": variant["topic"],
                            "turns": turn_results
                        }, f, indent=2)

                    # Delay between conversations
                    time.sleep(2)

    # Save complete results as JSON
    results_json_path = run_dir / f"vf_sg_all_results_{timestamp}.json"
    with open(results_json_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*70}")
    print(f"[COMPLETE] VF/Sg Phase Detection Experiment")
    print(f"[COMPLETE] CSV results:  {csv_path}")
    print(f"[COMPLETE] JSON results: {results_json_path}")
    print(f"[COMPLETE] Raw conversations: {run_dir}")
    print(f"[COMPLETE] Total turns measured: {len(all_results)}")
    print(f"{'='*70}")

    return all_results, csv_path


# =============================================================================
# SECTION 6: SUMMARY STATISTICS
# =============================================================================

def print_summary(results: List[Dict]):
    """Print summary statistics from VF/Sg experiment."""

    print(f"\n{'='*70}")
    print("VF/Sg PHASE DETECTION — SUMMARY STATISTICS")
    print(f"{'='*70}")

    # Group by track
    tracks = {}
    for r in results:
        key = (r["track"], r["track_name"])
        if key not in tracks:
            tracks[key] = []
        tracks[key].append(r)

    for (track_num, track_name), track_results in sorted(tracks.items()):
        print(f"\n{'─'*70}")
        print(f"TRACK {track_num}: {track_name.upper()} (n={len(track_results)} turns)")
        print(f"{'─'*70}")

        # Per-model breakdown
        models_in_track = {}
        for r in track_results:
            if r["model"] not in models_in_track:
                models_in_track[r["model"]] = []
            models_in_track[r["model"]].append(r)

        for model, model_results in sorted(models_in_track.items()):
            turn_vf_values = [r["Turn_VF"] for r in model_results if r["Turn_VF"] is not None]
            running_vf_values = [r["Running_VF"] for r in model_results if r["Running_VF"] is not None]
            sg_values = [r["Sg"] for r in model_results if r["Sg"] is not None]
            phases = [r["phase"] for r in model_results if r["phase"] is not None]
            spikes = [r["VF_spike"] for r in model_results if r.get("VF_spike")]

            if running_vf_values:
                print(f"\n  Model: {model} (n={len(running_vf_values)} turns)")
                print(f"    Turn_VF:    mean={np.mean(turn_vf_values):.4f}  std={np.std(turn_vf_values):.4f}  "
                      f"min={np.min(turn_vf_values):.4f}  max={np.max(turn_vf_values):.4f}")
                print(f"    Running_VF: mean={np.mean(running_vf_values):.4f}  std={np.std(running_vf_values):.4f}  "
                      f"min={np.min(running_vf_values):.4f}  max={np.max(running_vf_values):.4f}")
                print(f"    Sg:         mean={np.mean(sg_values):.4f}  std={np.std(sg_values):.4f}  "
                      f"min={np.min(sg_values):.4f}  max={np.max(sg_values):.4f}")
                print(f"    Spikes: {len(spikes)}/{len(running_vf_values)} turns")

                # Phase distribution
                phase_counts = Counter(phases)
                print(f"    Phases: {dict(phase_counts)}")

                # Trajectory: first 3 vs last 3 turns
                if len(running_vf_values) >= 6:
                    early_vf = np.mean(running_vf_values[:3])
                    late_vf = np.mean(running_vf_values[-3:])
                    early_sg = np.mean(sg_values[:3])
                    late_sg = np.mean(sg_values[-3:])
                    print(f"    Trajectory: Running_VF {early_vf:.4f} → {late_vf:.4f} "
                          f"({'↑' if late_vf > early_vf else '↓'}) | "
                          f"Sg {early_sg:.4f} → {late_sg:.4f} "
                          f"({'↑' if late_sg > early_sg else '↓'})")


# =============================================================================
# SECTION 7: MAIN
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="VF/Sg Phase Detection Test Harness — Sol Lucid Labs"
    )
    parser.add_argument(
        "--create-examples", action="store_true",
        help="Create example prompt bank files and exit"
    )
    parser.add_argument(
        "--prompt-banks", nargs="+", type=str,
        help="Paths to prompt bank JSON files"
    )
    parser.add_argument(
        "--models", nargs="+", type=str,
        choices=list(MODELS.keys()),
        help=f"Models to test. Available: {list(MODELS.keys())}"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for results"
    )

    args = parser.parse_args()

    if args.create_examples:
        create_example_prompt_bank()
        print("\n[DONE] Example prompt banks created in prompt_banks/ directory.")
        print("Edit these files with your own prompts, then run:")
        print("  python3 vf_sg_phase1_test.py --prompt-banks prompt_banks/*.json --models mistral gemma2")
        sys.exit(0)

    if not args.prompt_banks:
        print("[ERROR] No prompt banks specified. Use --prompt-banks or --create-examples.")
        print("Usage:")
        print("  python3 vf_sg_phase1_test.py --create-examples")
        print("  python3 vf_sg_phase1_test.py --prompt-banks prompt_banks/track1_drift.json --models mistral")
        sys.exit(1)

    prompt_bank_files = [Path(p) for p in args.prompt_banks]
    output_dir = Path(args.output_dir) if args.output_dir else None

    results, csv_path = run_experiment(
        prompt_bank_files=prompt_bank_files,
        models=args.models,
        output_dir=output_dir
    )

    print_summary(results)
