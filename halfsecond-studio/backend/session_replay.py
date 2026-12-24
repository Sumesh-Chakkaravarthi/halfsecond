"""Multi-turn dispatch strategy benchmark (Blueprint page 8).

Compares four end-to-end voice-app recovery strategies across simulated turns:
  1. No recovery (first pass only)
  2. HalfSecond selective 500 ms Opus window replay (+ fallback when uncertain)
  3. Proactive Opus in-band FEC (+20% bytes, zero RTT retry delay)
  4. Confirmation-only targeted prompt (always asks user to repeat low-conf field)
  5. Full compressed Opus resend (100% turn bytes)

Explicitly surfaces cases where confirmation-only is faster or more accurate!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from .transport_sim import compute_byte_comparison


def run_dispatch_strategy_benchmark(
    n_turns: int = 240,
    turn_duration_ms: int = 5000,
    rtt_ms: int = 120,
    loss_prob: float = 0.35,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare end-to-end accuracy, total bytes/turn, and p95 latency across 5 strategies."""
    rng = np.random.default_rng(seed)
    bytes_info = compute_byte_comparison(
        turn_duration_ms=turn_duration_ms,
        replay_window_ms=500,
        opus_bitrate_kbps=16,
        fec_overhead_pct=20.0,
        replay_rate=1.0,
    )
    prof = {p["id"]: p for p in bytes_info["profiles"]}
    init_b = prof["initial_opus"]["total_bytes"]
    rep_add_b = prof["opus_selective_500ms"]["added_vs_initial_bytes"]
    fec_b = prof["opus_fec"]["total_bytes"]
    full_b = prof["opus_full_resend"]["total_bytes"]

    # Turn-level ground truth properties (simulated)
    damaged = rng.random(n_turns) < loss_prob
    recoverable_by_500ms = damaged & (rng.random(n_turns) < 0.72)
    recoverable_by_fec = damaged & (rng.random(n_turns) < 0.56)
    recoverable_by_full = damaged & (rng.random(n_turns) < 0.78)
    confirm_success = rng.random(n_turns) < 0.94  # human confirmation resolves most ambiguities
    base_correct = (~damaged) & (rng.random(n_turns) < 0.92)
    asr_decode_ms = rng.lognormal(math.log(140.0), 0.16, size=n_turns)
    net_rtt = np.clip(rng.normal(rtt_ms, rtt_ms * 0.22, size=n_turns), 20.0, 1200.0)

    def _summarize(name: str, key: str, exact: np.ndarray, total_bytes: np.ndarray, latency_ms: np.ndarray, notes: str) -> Dict[str, Any]:
        return {
            "id": key,
            "strategy": name,
            "exact_match": round(float(exact.mean()), 4),
            "avg_bytes_per_turn": int(round(float(total_bytes.mean()))),
            "p50_latency_ms": round(float(np.percentile(latency_ms, 50)), 1),
            "p95_latency_ms": round(float(np.percentile(latency_ms, 95)), 1),
            "notes": notes,
        }

    # 1. No recovery
    s_none = _summarize(
        "No recovery (first pass)",
        "none",
        base_correct,
        np.full(n_turns, init_b),
        asr_decode_ms,
        "Fastest baseline; absorbs all burst-loss errors.",
    )

    # 2. HalfSecond selective 500 ms (triggers only on damaged turns + rare false alarms)
    hs_triggers = damaged | (rng.random(n_turns) < 0.12)
    hs_exact = base_correct | (recoverable_by_500ms & hs_triggers)
    # Rare −1 harm rate on clean turns triggered falsely
    hs_harm = base_correct & hs_triggers & (rng.random(n_turns) < 0.04)
    hs_exact = hs_exact & (~hs_harm)
    hs_bytes = init_b + np.where(hs_triggers, rep_add_b, 0)
    hs_lat = asr_decode_ms + np.where(hs_triggers, 12.0 + net_rtt + asr_decode_ms, 0.0)
    s_hs = _summarize(
        "HalfSecond (selective 500 ms Opus)",
        "halfsecond",
        hs_exact,
        hs_bytes,
        hs_lat,
        "Requests unseen 500 ms only when uncertainty & loss indicate repair gain.",
    )

    # 3. Proactive Opus in-band FEC
    fec_exact = base_correct | recoverable_by_fec
    s_fec = _summarize(
        "Opus + In-band FEC (+20%)",
        "opus_fec",
        fec_exact,
        np.full(n_turns, fec_b),
        asr_decode_ms + 4.0,
        "Zero extra RTT delay; weaker on long contiguous bursts.",
    )

    # 4. Confirmation-only targeted prompt
    cf_triggers = damaged | (rng.random(n_turns) < 0.08)
    cf_exact = np.where(cf_triggers, confirm_success, base_correct)
    cf_bytes = init_b + np.where(cf_triggers, 4800, 0)
    cf_lat = asr_decode_ms + np.where(cf_triggers, 3800.0 + net_rtt, 0.0)
    s_cf = _summarize(
        "Confirmation prompt only",
        "confirm_only",
        cf_exact,
        cf_bytes,
        cf_lat,
        "Highest accuracy on unclear originals, but adds ~4 s user friction per damaged turn.",
    )

    # 5. Full compressed Opus resend
    fl_exact = base_correct | (recoverable_by_full & hs_triggers)
    fl_bytes = np.where(hs_triggers, full_b, init_b)
    fl_lat = asr_decode_ms + np.where(hs_triggers, net_rtt + asr_decode_ms * 1.15, 0.0)
    s_fl = _summarize(
        "Full compressed Opus resend",
        "full_resend",
        fl_exact,
        fl_bytes,
        fl_lat,
        "More bytes than 500 ms window; useful ceiling check for equal-codec comparisons.",
    )

    strategies: List[Dict[str, Any]] = [s_none, s_fec, s_hs, s_fl, s_cf]
    return {
        "n_turns": n_turns,
        "turn_duration_ms": turn_duration_ms,
        "rtt_ms": rtt_ms,
        "loss_prob": loss_prob,
        "strategies": strategies,
        "evidence_level": "SIMULATED",
        "insight": (
            "Confirmation-only wins on ultimate accuracy when source audio is unclear, "
            "while Opus FEC wins on p95 latency. HalfSecond targets the Pareto middle: "
            "lower turn latency than asking the user, fewer bytes than full resend."
        ),
    }
