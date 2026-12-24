"""Live push-to-talk dispatch turn buffer, fault injection, RFC 7587 byte
accounting, and RTT wall-time simulator (Blueprint page 8).
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import SETTINGS
from .neural_selector import inspect_forward_pass

SR = SETTINGS.natural_audio.sample_rate_hz


def compute_byte_comparison(
    turn_duration_ms: int = 6000,
    replay_window_ms: int = 500,
    opus_bitrate_kbps: int = 16,
    fec_overhead_pct: float = 20.0,
    ipv6: bool = False,
    include_srtp: bool = True,
    replay_rate: float = 0.73,
) -> Dict[str, Any]:
    """Compare equal-codec payload + protocol bytes including headers & FEC (RFC 7587)."""
    ip_hdr = SETTINGS.transport.ip_v6_header_bytes if ipv6 else SETTINGS.transport.ip_header_bytes
    rtp_udp_ip = SETTINGS.transport.rtp_header_bytes + SETTINGS.transport.udp_header_bytes + ip_hdr
    srtp = SETTINGS.transport.srtp_auth_tag_bytes if include_srtp else 0
    pkt_overhead = rtp_udp_ip + srtp
    frame_ms = SETTINGS.transport.opus_frame_ms  # 20 ms

    turn_sec = turn_duration_ms / 1000.0
    win_sec = replay_window_ms / 1000.0
    n_turn_pkts = int(math.ceil(turn_duration_ms / frame_ms))
    n_win_pkts = int(math.ceil(replay_window_ms / frame_ms))

    # Raw 16 kHz mono PCM16
    pcm_turn_payload = int(round(turn_sec * SR * 2))
    pcm_win_payload = int(round(win_sec * SR * 2))
    req_resp_ctrl = (
        SETTINGS.transport.request_json_overhead_bytes
        + SETTINGS.transport.response_header_overhead_bytes
    )

    # Opus compressed payloads at chosen bitrate
    opus_turn_payload = int(round(turn_sec * opus_bitrate_kbps * 1000 / 8))
    opus_win_payload = int(round(win_sec * opus_bitrate_kbps * 1000 / 8))
    opus_turn_headers = n_turn_pkts * pkt_overhead
    opus_win_headers = n_win_pkts * pkt_overhead
    fec_bytes = int(round(opus_turn_payload * (fec_overhead_pct / 100.0)))

    profiles = [
        {
            "id": "initial_opus",
            "label": f"Initial Opus stream ({opus_bitrate_kbps} kb/s)",
            "initial_payload_bytes": opus_turn_payload,
            "initial_header_bytes": opus_turn_headers,
            "repair_payload_bytes": 0,
            "repair_protocol_bytes": 0,
            "total_bytes": opus_turn_payload + opus_turn_headers,
            "added_vs_initial_bytes": 0,
            "note": "Baseline single-pass degraded transmission.",
        },
        {
            "id": "opus_selective_500ms",
            "label": f"Opus + HalfSecond ({replay_window_ms} ms × {replay_rate:.0%} rate)",
            "initial_payload_bytes": opus_turn_payload,
            "initial_header_bytes": opus_turn_headers,
            "repair_payload_bytes": int(round(opus_win_payload * replay_rate)),
            "repair_protocol_bytes": int(round((opus_win_headers + req_resp_ctrl) * replay_rate)),
            "total_bytes": opus_turn_payload
            + opus_turn_headers
            + int(round((opus_win_payload + opus_win_headers + req_resp_ctrl) * replay_rate)),
            "added_vs_initial_bytes": int(
                round((opus_win_payload + opus_win_headers + req_resp_ctrl) * replay_rate)
            ),
            "note": "Equal-codec selective window recovery with request/response framing.",
        },
        {
            "id": "opus_fec",
            "label": f"Opus + In-band FEC (+{fec_overhead_pct:.0f}%)",
            "initial_payload_bytes": opus_turn_payload + fec_bytes,
            "initial_header_bytes": opus_turn_headers,
            "repair_payload_bytes": 0,
            "repair_protocol_bytes": 0,
            "total_bytes": opus_turn_payload + fec_bytes + opus_turn_headers,
            "added_vs_initial_bytes": fec_bytes,
            "note": "RFC 7587 proactive redundancy — zero extra RTT delay.",
        },
        {
            "id": "opus_full_resend",
            "label": f"Opus + Full compressed resend ({turn_duration_ms / 1000:.1f} s)",
            "initial_payload_bytes": opus_turn_payload,
            "initial_header_bytes": opus_turn_headers,
            "repair_payload_bytes": opus_turn_payload,
            "repair_protocol_bytes": opus_turn_headers + req_resp_ctrl,
            "total_bytes": 2 * (opus_turn_payload + opus_turn_headers) + req_resp_ctrl,
            "added_vs_initial_bytes": opus_turn_payload + opus_turn_headers + req_resp_ctrl,
            "note": "Resending the entire compressed turn for comparison against 500 ms.",
        },
        {
            "id": "pcm16_500ms_trap",
            "label": f"Raw PCM16 window ({replay_window_ms} ms) — TRAP!",
            "initial_payload_bytes": opus_turn_payload,
            "initial_header_bytes": opus_turn_headers,
            "repair_payload_bytes": pcm_win_payload,
            "repair_protocol_bytes": req_resp_ctrl + opus_win_headers,
            "total_bytes": opus_turn_payload + opus_turn_headers + pcm_win_payload + req_resp_ctrl + opus_win_headers,
            "added_vs_initial_bytes": pcm_win_payload + req_resp_ctrl + opus_win_headers,
            "note": "Demonstrates why uncompressed 500 ms PCM16 (16,000 B) exceeds a whole 6 s Opus 16 kb/s turn (12,000 B)!",
        },
        {
            "id": "pcm16_full_turn",
            "label": f"Raw PCM16 full turn ({turn_duration_ms / 1000:.1f} s)",
            "initial_payload_bytes": pcm_turn_payload,
            "initial_header_bytes": opus_turn_headers,
            "repair_payload_bytes": 0,
            "repair_protocol_bytes": 0,
            "total_bytes": pcm_turn_payload + opus_turn_headers,
            "added_vs_initial_bytes": pcm_turn_payload - opus_turn_payload,
            "note": "Uncompressed baseline: 192,000 payload bytes for 6 s @ 16 kHz mono PCM16.",
        },
    ]

    bitrate_sweep = []
    for br in (8, 12, 16, 24, 32, 48, 64):
        turn_p = int(round(turn_sec * br * 1000 / 8))
        win_p = int(round(win_sec * br * 1000 / 8))
        bitrate_sweep.append(
            {
                "bitrate_kbps": br,
                "opus_turn_payload_bytes": turn_p,
                "opus_win_payload_bytes": win_p,
                "opus_win_with_headers_bytes": win_p + opus_win_headers + req_resp_ctrl,
                "pcm16_win_payload_bytes": pcm_win_payload,
                "pcm_win_exceeds_opus_turn": pcm_win_payload > turn_p,
            }
        )

    # Bitrate where full Opus turn payload equals raw PCM16 replay window payload
    crossover_kbps = round((pcm_win_payload * 8) / max(turn_sec * 1000.0, 1.0), 2)
    insight = (
        f"At {turn_duration_ms / 1000:.1f} s turn length, raw {replay_window_ms} ms PCM16 "
        f"costs {pcm_win_payload:,} B — exceeding an entire compressed Opus turn whenever "
        f"bitrate < {crossover_kbps:.1f} kb/s. Equal-codec accounting at {opus_bitrate_kbps} kb/s "
        f"gives {opus_win_payload:,} B payload (+{opus_win_headers + req_resp_ctrl:,} B headers/control) "
        f"vs {opus_turn_payload + opus_turn_headers + req_resp_ctrl:,} B for full Opus resend."
    )

    return {
        "turn_duration_ms": turn_duration_ms,
        "replay_window_ms": replay_window_ms,
        "profiles": profiles,
        "bitrate_sweep": bitrate_sweep,
        "crossover_kbps": crossover_kbps,
        "insight": insight,
    }


def simulate_latency(
    rtt_ms: int = 120,
    jitter_ms: int = 28,
    asr_decode_ms: int = 145,
    selector_ms: int = 12,
    replay_rate: float = 0.73,
    loss_prob: float = 0.04,
    trials: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Monte Carlo end-to-end added wall-time distribution (Blueprint page 8)."""
    rng = np.random.default_rng(seed)
    base_decode = rng.lognormal(mean=math.log(max(asr_decode_ms, 10)), sigma=0.18, size=trials)
    do_replay = rng.random(trials) < replay_rate
    net_rtt = np.clip(rng.normal(rtt_ms, jitter_ms, size=trials), 15.0, 2500.0)
    timeout_penalty = np.where(rng.random(trials) < loss_prob, rtt_ms * 1.6, 0.0)
    redecode = rng.lognormal(mean=math.log(max(asr_decode_ms, 10)), sigma=0.18, size=trials)

    total_added = np.where(do_replay, selector_ms + net_rtt + redecode + timeout_penalty, selector_ms)
    no_replay_total = base_decode
    # Human targeted confirmation turn: TTS prompt (~1.4s) + think (~1.2s) + reply (~1.8s)
    confirm_est = 4400.0 + rtt_ms + asr_decode_ms

    counts, edges = np.histogram(total_added, bins=24)
    centers = ((edges[:-1] + edges[1:]) * 0.5).tolist()

    return {
        "p50_ms": round(float(np.percentile(total_added, 50)), 1),
        "p95_ms": round(float(np.percentile(total_added, 95)), 1),
        "p99_ms": round(float(np.percentile(total_added, 99)), 1),
        "mean_ms": round(float(np.mean(total_added)), 1),
        "no_replay_p95_ms": round(float(np.percentile(no_replay_total, 95)), 1),
        "confirmation_turn_est_ms": round(float(confirm_est), 1),
        "histogram_bins_ms": [round(float(c), 1) for c in centers],
        "histogram_counts": [int(c) for c in counts],
        "note": (
            "Added wall time = selector + RTT + packet-loss retry + full contextual "
            "re-decode. A 500 ms audio window says NOTHING about wall-clock latency!"
        ),
    }


def compute_estimator(
    clips: int = 800,
    duration_ms: int = 6000,
    window_ms: int = 500,
    stride_ms: int = 100,
    corruption_variants: int = 3,
    sec_per_decode: float = 0.2,
    gpu_speedup_factor: float = 14.0,
    gpu_hourly_usd: float = 0.69,
    workers_cpu: int = 4,
) -> Dict[str, Any]:
    """Compute-Before-Spending calculator matching Blueprint page 9 math exactly."""
    windows_per_clip = max(1, (duration_ms - window_ms) // stride_ms + 1)
    decodes_per_cv = windows_per_clip + 1  # +1 for initial degraded first pass
    total_decodes = clips * corruption_variants * decodes_per_cv
    serial_sec = total_decodes * sec_per_decode
    serial_hours = serial_sec / 3600.0
    cpu_parallel_hours = serial_hours / max(float(workers_cpu), 1.0)
    gpu_minutes = (serial_sec / max(gpu_speedup_factor, 1.0)) / 60.0
    est_usd = (gpu_minutes / 60.0) * gpu_hourly_usd

    if serial_hours <= 1.5:
        rec = "Run locally on CPU — renting a GPU adds setup friction for minimal gain."
    elif gpu_minutes <= 60:
        rec = f"Time 100 real decodes first! If confirmed, a short GPU burst (~{gpu_minutes:.0f} min, ~${est_usd:.2f}) beats {serial_hours:.1f} h serial CPU."
    else:
        rec = f"Batch decodes with SQLite cache + mixed precision on GPU (~{gpu_minutes / 60:.1f} h, ~${est_usd:.2f}). Never rent before benchmarking 100 clips."

    return {
        "windows_per_clip": windows_per_clip,
        "decodes_per_clip_variant": decodes_per_cv,
        "total_decodes": total_decodes,
        "serial_hours": round(serial_hours, 2),
        "cpu_parallel_hours": round(cpu_parallel_hours, 2),
        "gpu_minutes": round(gpu_minutes, 1),
        "estimated_gpu_usd": round(est_usd, 2),
        "recommendation": rec,
        "cache_savings_note": "Parse BOTH questions ('boxes' and 'gate') from each cached transcript to cut labeling compute in half.",
    }


def check_early_exit(
    n_clips: int,
    no_replay_acc: float,
    best_rule_acc: float,
    oracle_acc: float,
) -> Dict[str, Any]:
    """Week 1 Early-Exit Feasibility Gate (Blueprint page 9)."""
    headroom_over_rule = (oracle_acc - best_rule_acc) * 100.0
    total_headroom = (oracle_acc - no_replay_acc) * 100.0
    if headroom_over_rule < 2.0:
        verdict = "EARLY EXIT TRIGGERED — < 2.0 pp ceiling over strongest rule"
        action = (
            f"On {n_clips} natural dev clips, even a hindsight oracle only beats the "
            f"baseline by {headroom_over_rule:+.2f} pp. Stop neural training, inspect "
            "impairment realism, or publish the ceiling finding directly."
        )
    elif headroom_over_rule < 5.0:
        verdict = "PROCEED WITH CAUTION — Narrow headroom"
        action = (
            f"Oracle headroom is {headroom_over_rule:+.2f} pp over the best rule. "
            "Double down on error analysis, calibration, and optional skip cost before scaling."
        )
    else:
        verdict = "GREEN LIGHT — Meaningful recoverable headroom"
        action = (
            f"Oracle beats the best rule by {headroom_over_rule:+.2f} pp "
            f"({total_headroom:+.2f} pp above no replay). Freeze the protocol and scale labeling."
        )
    return {
        "headroom_over_rule_pp": round(headroom_over_rule, 2),
        "total_recovery_headroom_pp": round(total_headroom, 2),
        "verdict": verdict,
        "action": action,
    }


class DispatchBufferManager:
    """In-memory single-request, TTL-expiring sample-indexed client turn manager."""

    def __init__(self) -> None:
        self._turns: Dict[str, Dict[str, Any]] = {}

    def _now_ms(self) -> int:
        return int(time.time() * 1000)

    def _public_view(self, t: Dict[str, Any]) -> Dict[str, Any]:
        now = self._now_ms()
        remaining = max(0, int(t["expires_at_ms"] - now))
        buffer_active = bool(t["opt_in_buffer"] and (not t["cleared"]) and remaining > 0)
        return {
            "turn_id": t["turn_id"],
            "session_id": t["session_id"],
            "status": t["status"] if buffer_active or t["requests_used"] > 0 else "EXPIRED",
            "created_at_ms": t["created_at_ms"],
            "expires_at_ms": t["expires_at_ms"],
            "remaining_ttl_ms": remaining if not t["cleared"] else 0,
            "buffer_active": buffer_active,
            "opt_in_buffer": t["opt_in_buffer"],
            "requests_used": t["requests_used"],
            "max_requests": SETTINGS.transport.max_requests_per_turn,
            "sample_rate_hz": SR,
            "total_samples": t["total_samples"],
            "duration_ms": t["duration_ms"],
            "transcript": t["transcript"],
            "query_field": t["query_field"],
            "loss_spans_ms": t["loss_spans_ms"],
            "first_parse": t["first_parse"],
            "first_confidence": t["first_confidence"],
            "recommended_window": t["recommended_window"],
            "fallback_prompt": t["fallback_prompt"],
            "byte_ledger": t["byte_ledger"],
            "event_log": t["event_log"][-20:],
            "evidence_level": "SYNTHETIC_AUDIO",
        }

    def create_turn(
        self,
        session_id: str,
        utterance_id: str,
        transcript: str,
        boxes_true: int,
        gate_true: int,
        duration_ms: int,
        loss_spans_ms: List[Tuple[int, int]],
        query_field: str,
        codec: str,
        rtt_ms: int,
        buffer_ttl_ms: int,
        opt_in_buffer: bool,
        seed: int,
    ) -> Dict[str, Any]:
        now = self._now_ms()
        turn_id = f"trn-{uuid.uuid4().hex[:8]}"
        valid_spans = [(lo, min(hi, duration_ms)) for lo, hi in loss_spans_ms if 0 <= lo < hi]

        # Estimate damaged field parse (clearly synthetic simulation).
        field_spans = {
            "boxes": (int(duration_ms * 0.14), int(duration_ms * 0.34)),
            "gate": (int(duration_ms * 0.70), int(duration_ms * 0.90)),
        }
        inspection = inspect_forward_pass(
            query_field=query_field,
            duration_ms=duration_ms,
            loss_spans_ms=valid_spans,
            field_spans_ms=field_spans,
            transcript=transcript,
            seed=seed,
        )

        def _overlaps(span: Tuple[int, int]) -> bool:
            return any(max(span[0], lo) < min(span[1], hi) for lo, hi in valid_spans)

        box_damaged = _overlaps(field_spans["boxes"])
        gate_damaged = _overlaps(field_spans["gate"])
        first_parse = {
            "boxes": ((boxes_true + 35) % 100) if box_damaged else boxes_true,
            "gate": ((gate_true + 10) % 100) if gate_damaged else gate_true,
        }
        first_conf = {
            "boxes": 0.41 if box_damaged else 0.94,
            "gate": 0.38 if gate_damaged else 0.93,
        }

        bitrate = {"pcm16_16k": 256, "opus_16k": 16, "opus_24k": 24, "opus_32k": 32, "opus_16k_fec": 16}.get(
            codec, 16
        )
        byte_summary = compute_byte_comparison(
            turn_duration_ms=duration_ms,
            replay_window_ms=500,
            opus_bitrate_kbps=min(bitrate, 64),
            fec_overhead_pct=20.0 if codec == "opus_16k_fec" else 0.0,
        )
        init_prof = byte_summary["profiles"][0]
        rec_win = {
            "window_index": inspection["chosen_window_index"],
            "start_ms": inspection["chosen_start_ms"],
            "end_ms": inspection["chosen_end_ms"],
            "start_sample": inspection["chosen_start_ms"] * (SR // 1000),
            "length_samples": 500 * (SR // 1000),
            "expected_gain": inspection["chosen_expected_gain"],
            "decision": inspection["decision"],
        }

        turn = {
            "turn_id": turn_id,
            "session_id": session_id,
            "utterance_id": utterance_id,
            "status": "AWAITING_REPLAY" if inspection["decision"] == "REQUEST" else "CONFIRMED",
            "created_at_ms": now,
            "expires_at_ms": now + buffer_ttl_ms,
            "opt_in_buffer": opt_in_buffer,
            "cleared": False,
            "requests_used": 0,
            "total_samples": duration_ms * (SR // 1000),
            "duration_ms": duration_ms,
            "transcript": transcript,
            "boxes_true": boxes_true,
            "gate_true": gate_true,
            "query_field": query_field,
            "codec": codec,
            "rtt_ms": rtt_ms,
            "loss_spans_ms": valid_spans,
            "field_spans_ms": field_spans,
            "first_parse": first_parse,
            "first_confidence": first_conf,
            "recommended_window": rec_win,
            "fallback_prompt": None,
            "byte_ledger": {
                "codec": codec,
                "initial_payload_bytes": init_prof["initial_payload_bytes"],
                "initial_header_bytes": init_prof["initial_header_bytes"],
                "repair_payload_bytes": 0,
                "repair_protocol_bytes": 0,
                "total_bytes": init_prof["total_bytes"],
            },
            "event_log": [
                {
                    "ts_ms": now,
                    "event": "TURN_CAPTURED",
                    "detail": f"Local buffer {'retained' if opt_in_buffer else 'DISABLED'} ({duration_ms} ms, {duration_ms * 16:,} samples, TTL {buffer_ttl_ms // 1000}s).",
                },
                {
                    "ts_ms": now + 18,
                    "event": "FIRST_DECODE",
                    "detail": f"Degraded parse boxes={first_parse['boxes']} ({first_conf['boxes']:.0%}), gate={first_parse['gate']} ({first_conf['gate']:.0%}).",
                },
                {
                    "ts_ms": now + 26,
                    "event": "SELECTOR_RECOMMEND",
                    "detail": f"Query='{query_field}' → {rec_win['decision']} [{rec_win['start_ms']}–{rec_win['end_ms']} ms], est gain {rec_win['expected_gain']:+.2f}.",
                },
            ],
        }
        self._turns[turn_id] = turn
        return self._public_view(turn)

    def clear_buffer(self, turn_id: str, session_id: str) -> Dict[str, Any]:
        if turn_id not in self._turns:
            raise KeyError("Turn not found")
        t = self._turns[turn_id]
        if t["session_id"] != session_id:
            raise PermissionError("Session mismatch — buffer access denied")
        t["cleared"] = True
        t["status"] = "BUFFER_CLEARED"
        t["event_log"].append(
            {
                "ts_ms": self._now_ms(),
                "event": "BUFFER_CLEARED",
                "detail": "User cleared local sender audio buffer. Replay disabled immediately.",
            }
        )
        return self._public_view(t)

    def request_window(
        self,
        turn_id: str,
        session_id: str,
        start_sample: int,
        length_samples: int,
        fault_mode: str = "none",
        rtt_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        if turn_id not in self._turns:
            raise KeyError("Turn not found")
        t = self._turns[turn_id]
        now = self._now_ms()
        eff_rtt = int(rtt_ms if rtt_ms is not None else t["rtt_ms"])

        def _reject(reason: str, label: str, prompt: Optional[str] = None) -> Dict[str, Any]:
            t["fallback_prompt"] = prompt
            t["event_log"].append({"ts_ms": now, "event": "REQUEST_REJECTED", "detail": reason})
            return {
                "turn": self._public_view(t),
                "accepted": False,
                "reason": reason,
                "outcome_label": label,
                "repaired_parse": dict(t["first_parse"]),
                "added_wall_time_ms": float(eff_rtt if fault_mode == "late" else 14.0),
                "payload_bytes": 0,
                "protocol_bytes": SETTINGS.transport.request_json_overhead_bytes,
                "needs_confirmation": True,
                "confirmation_prompt": prompt,
            }

        # Validate session, opt-in, TTL, one-request-per-turn cap, and sample range
        if t["session_id"] != session_id:
            return _reject(
                "Session ID mismatch — cross-session replay refused.",
                "SESSION_REJECTED",
                "Please repeat your order in the active session.",
            )
        if not t["opt_in_buffer"] or t["cleared"]:
            return _reject(
                "Local sender buffer is disabled or cleared.",
                "BUFFER_UNAVAILABLE",
                f"Buffer unavailable — please confirm the {t['query_field']} value.",
            )
        if fault_mode == "expired" or now >= t["expires_at_ms"]:
            t["status"] = "EXPIRED"
            return _reject(
                "Buffer TTL expired — original local audio purged.",
                "EXPIRED",
                f"Recording expired — could you repeat just the {t['query_field']} value?",
            )
        if t["requests_used"] >= SETTINGS.transport.max_requests_per_turn or fault_mode == "duplicate":
            return _reject(
                "One-request-per-turn limit enforced (duplicate rejected).",
                "DUPLICATE_BLOCKED",
                f"One replay already consumed — please confirm {t['query_field']} directly.",
            )
        if start_sample + length_samples > t["total_samples"]:
            return _reject(
                "Requested sample span lies outside the buffered turn.",
                "RANGE_INVALID",
                f"Invalid span — please confirm the {t['query_field']} value.",
            )

        t["requests_used"] += 1
        win_ms = length_samples / (SR / 1000.0)
        start_ms = start_sample / (SR / 1000.0)
        end_ms = start_ms + win_ms
        codec = t["codec"]
        if codec == "pcm16_16k":
            payload_b = length_samples * 2
        else:
            br = {"opus_16k": 16, "opus_24k": 24, "opus_32k": 32, "opus_16k_fec": 16}.get(codec, 16)
            payload_b = int(round((win_ms / 1000.0) * br * 1000 / 8))
        n_pkts = int(math.ceil(win_ms / 20.0))
        proto_b = n_pkts * 50 + SETTINGS.transport.request_json_overhead_bytes + SETTINGS.transport.response_header_overhead_bytes

        t["byte_ledger"]["repair_payload_bytes"] += payload_b
        t["byte_ledger"]["repair_protocol_bytes"] += proto_b
        t["byte_ledger"]["total_bytes"] += payload_b + proto_b

        if fault_mode == "missing":
            t["status"] = "FALLBACK"
            prompt = f"Reply timed out — did you say {t['first_parse'][t['query_field']]} for {t['query_field']}?"
            t["fallback_prompt"] = prompt
            t["event_log"].append(
                {"ts_ms": now, "event": "RESPONSE_MISSING", "detail": f"Packet lost after {eff_rtt * 2} ms timeout → fallback prompt."}
            )
            return {
                "turn": self._public_view(t),
                "accepted": False,
                "reason": "Simulated missing sender response (timeout).",
                "outcome_label": "MISSING_FALLBACK",
                "repaired_parse": dict(t["first_parse"]),
                "added_wall_time_ms": float(eff_rtt * 2.5),
                "payload_bytes": 0,
                "protocol_bytes": proto_b,
                "needs_confirmation": True,
                "confirmation_prompt": prompt,
            }

        if fault_mode == "late":
            t["status"] = "FALLBACK"
            prompt = f"Late window discarded — please confirm {t['query_field']} value."
            t["fallback_prompt"] = prompt
            t["event_log"].append(
                {"ts_ms": now, "event": "RESPONSE_LATE", "detail": f"Window arrived after deadline ({eff_rtt * 4} ms) — dropped safely."}
            )
            return {
                "turn": self._public_view(t),
                "accepted": False,
                "reason": "Simulated late arrival beyond turn deadline.",
                "outcome_label": "LATE_DISCARDED",
                "repaired_parse": dict(t["first_parse"]),
                "added_wall_time_ms": float(eff_rtt * 4.0),
                "payload_bytes": payload_b,
                "protocol_bytes": proto_b,
                "needs_confirmation": True,
                "confirmation_prompt": prompt,
            }

        # Evaluate whether spliced window overlaps the target field's damaged span
        repaired = dict(t["first_parse"])
        qf = t["query_field"]
        f_lo, f_hi = t["field_spans_ms"][qf]
        overlap_ms = max(0.0, min(end_ms, f_hi) - max(start_ms, f_lo))
        frac = overlap_ms / max(f_hi - f_lo, 1.0)
        needs_confirm = False
        prompt = None

        if fault_mode == "corrupted_original":
            repaired[qf] = (t[f"{qf}_true"] + 2) % 100
            outcome = "ORIGINAL_UNCLEAR"
            needs_confirm = True
            prompt = f"Original sender clip is also unclear — please confirm your {qf} number."
            t["status"] = "FALLBACK"
        elif frac >= 0.45:
            repaired[qf] = t[f"{qf}_true"]
            outcome = "REPAIRED"
            t["status"] = "REPAIRED"
            t["first_confidence"][qf] = 0.91
        else:
            outcome = "WRONG_WINDOW"
            needs_confirm = True
            prompt = f"That 500 ms missed the {qf} field — did you mean {repaired[qf]}?"
            t["status"] = "FALLBACK"

        t["fallback_prompt"] = prompt
        added_ms = float(12 + eff_rtt + 145)
        t["event_log"].append(
            {
                "ts_ms": now,
                "event": f"REPLAY_{outcome}",
                "detail": f"Spliced [{start_ms:.0f}–{end_ms:.0f} ms] ({payload_b:,} B payload + {proto_b:,} B proto, +{added_ms:.0f} ms).",
            }
        )
        return {
            "turn": self._public_view(t),
            "accepted": True,
            "reason": f"Sample-aligned splice [{start_ms:.0f}–{end_ms:.0f} ms] completed.",
            "outcome_label": outcome,
            "repaired_parse": repaired,
            "added_wall_time_ms": added_ms,
            "payload_bytes": payload_b,
            "protocol_bytes": proto_b,
            "needs_confirmation": needs_confirm,
            "confirmation_prompt": prompt,
        }
