"""Realistic packet-loss channel models and packet-loss concealment (PLC) proxies.

Extends simple contiguous zeroed erasures with:
  - Gilbert–Elliott two-state Markov burst packet-loss simulation
  - Zero-insertion erasure vs Linear-hold vs Overlap-Add (OLA) PLC proxy
  - Codec delay & sample-alignment drift compensation simulator
  - Additive background noise / 8-bit quantization stress tests
  - Signal-to-noise ratio (SNR), MSE, and frame-loss diagnostics
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from .config import SETTINGS

SR = SETTINGS.natural_audio.sample_rate_hz


def gilbert_elliott_mask(
    n_frames: int,
    p_good_to_bad: float = 0.08,
    p_bad_to_good: float = 0.28,
    loss_in_bad: float = 1.0,
    loss_in_good: float = 0.01,
    seed: int = 42,
) -> Tuple[np.ndarray, List[int]]:
    """Generate a correlated bursty packet-loss mask via 2-state Markov chain.

    Returns:
        loss_mask: boolean array [n_frames] (True = lost packet)
        states: integer state sequence [n_frames] (0 = GOOD, 1 = BAD)
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros(n_frames, dtype=bool)
    states: List[int] = []
    state = 0  # start in GOOD state
    for i in range(n_frames):
        states.append(state)
        if state == 0:
            mask[i] = bool(rng.random() < loss_in_good)
            if rng.random() < p_good_to_bad:
                state = 1
        else:
            mask[i] = bool(rng.random() < loss_in_bad)
            if rng.random() < p_bad_to_good:
                state = 0
    return mask, states


def mask_to_ms_spans(frame_mask: np.ndarray, frame_ms: int = 20) -> List[Tuple[int, int]]:
    """Collapse contiguous True packet frames into millisecond [start, end] spans."""
    spans: List[Tuple[int, int]] = []
    start: int | None = None
    for idx, lost in enumerate(frame_mask):
        if lost and start is None:
            start = idx * frame_ms
        elif (not lost) and start is not None:
            spans.append((start, idx * frame_ms))
            start = None
    if start is not None:
        spans.append((start, len(frame_mask) * frame_ms))
    return spans


def apply_plc_proxy(
    source: np.ndarray,
    frame_mask: np.ndarray,
    method: str = "zero",
    frame_ms: int = 20,
    sample_rate: int = SR,
) -> np.ndarray:
    """Apply loss + concealment strategy: 'zero', 'fade_repeat', or 'ola_decay'."""
    samples_per_frame = int(sample_rate * frame_ms // 1000)
    out = source.copy()
    last_good: np.ndarray | None = None
    burst_depth = 0

    for i, is_lost in enumerate(frame_mask):
        lo = i * samples_per_frame
        hi = min(len(out), lo + samples_per_frame)
        seg_len = hi - lo
        if seg_len <= 0:
            break
        if not is_lost:
            last_good = source[lo:hi].copy()
            burst_depth = 0
            continue

        burst_depth += 1
        if method == "zero":
            out[lo:hi] = 0.0
        elif method == "fade_repeat":
            if last_good is None or len(last_good) != seg_len:
                out[lo:hi] = 0.0
            else:
                # Exponential attenuation mimics simple VoIP frame repetition PLC
                atten = math.exp(-0.38 * burst_depth)
                ramp = np.linspace(atten, atten * 0.72, seg_len, dtype=np.float32)
                out[lo:hi] = last_good * ramp
        elif method == "ola_decay":
            if last_good is None or len(last_good) != seg_len:
                out[lo:hi] = 0.0
            else:
                # Time-reversed mirror tail with raised-cosine smoothing & gentle decay
                atten = math.exp(-0.26 * burst_depth)
                mirrored = last_good[::-1]
                blend_n = min(48, seg_len // 3)
                seg = mirrored * atten
                if blend_n > 2:
                    w = np.linspace(0.0, 1.0, blend_n, dtype=np.float32)
                    seg[:blend_n] = last_good[-blend_n:] * (1.0 - w) + seg[:blend_n] * w
                out[lo:hi] = seg
        else:
            raise ValueError(f"Unknown PLC method: {method}")
    return out


def apply_codec_delay_drift(
    degraded: np.ndarray,
    source: np.ndarray,
    window_start_ms: int,
    window_ms: int,
    uncompensated_delay_ms: float = 0.0,
    sample_rate: int = SR,
) -> Tuple[np.ndarray, float]:
    """Splice a 500 ms window with optional codec-delay misalignment (Blueprint page 8).

    Demonstrates why compensating for Opus lookahead delay (typically 6.5 ms)
    and resampling drift is essential before re-decoding!
    """
    ms_scale = sample_rate / 1000.0
    lo = max(0, int(round(window_start_ms * ms_scale)))
    width = int(round(window_ms * ms_scale))
    hi = min(len(degraded), lo + width)
    shift = int(round(uncompensated_delay_ms * ms_scale))

    patched = degraded.copy()
    src_lo = max(0, min(len(source) - 1, lo + shift))
    src_hi = max(src_lo, min(len(source), src_lo + (hi - lo)))
    seg_len = min(hi - lo, src_hi - src_lo)
    if seg_len > 0:
        # 5 ms raised-cosine crossfade seam avoids sharp click artifacts
        fade_n = min(int(5 * ms_scale), seg_len // 4)
        new_seg = source[src_lo : src_lo + seg_len].copy()
        if fade_n > 2:
            ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            new_seg[:fade_n] = patched[lo : lo + fade_n] * (1.0 - ramp) + new_seg[:fade_n] * ramp
            new_seg[-fade_n:] = (
                new_seg[-fade_n:] * (1.0 - ramp)
                + patched[lo + seg_len - fade_n : lo + seg_len] * ramp
            )
        patched[lo : lo + seg_len] = new_seg

    seam_err = float(np.sqrt(np.mean((patched - source) ** 2)))
    return patched, seam_err


def apply_noise_stress(
    signal: np.ndarray,
    snr_db: float = 18.0,
    quant_bits: int = 16,
    seed: int = 42,
) -> np.ndarray:
    """Inject controlled white noise at target SNR and optional bit-depth quantization."""
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(signal * signal))
    if sig_power > 1e-10 and snr_db < 60.0:
        noise_power = sig_power / (10.0 ** (snr_db / 10.0))
        noisy = signal + rng.normal(0.0, math.sqrt(noise_power), size=len(signal)).astype(np.float32)
    else:
        noisy = signal.copy()

    if quant_bits < 16:
        levels = float(2 ** (quant_bits - 1) - 1)
        noisy = np.round(np.clip(noisy, -1.0, 1.0) * levels) / levels
    return noisy.astype(np.float32)


def compute_snr_db(reference: np.ndarray, degraded: np.ndarray) -> float:
    """Compute segment SNR in decibels (capped at 60 dB for identical signals)."""
    err = reference - degraded
    mse = float(np.mean(err * err))
    sig = float(np.mean(reference * reference))
    if mse < 1e-11:
        return 60.0
    if sig < 1e-11:
        return -40.0
    return round(float(10.0 * math.log10(sig / mse)), 2)


def compute_codec_comparison_bundle(
    duration_ms: int = 3400,
    transcript: str = "Send fifteen boxes to gate sixty.",
    p_g2b: float = 0.08,
    p_b2g: float = 0.28,
    splice_start_ms: int = 500,
    splice_window_ms: int = 500,
    delay_ms: float = 0.0,
    snr_db: float = 40.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate comparative waveform envelopes & metrics for Scene 7 Codec Lab."""
    from .audio_synth import compute_waveform_envelope, synthesize_utterance

    orig, word_meta = synthesize_utterance(duration_ms=duration_ms, transcript=transcript, seed=seed)
    n_frames = max(1, duration_ms // 20)
    mask, states = gilbert_elliott_mask(n_frames, p_g2b, p_b2g, seed=seed)
    spans = mask_to_ms_spans(mask, 20)

    noisy_src = apply_noise_stress(orig, snr_db=snr_db, seed=seed)
    deg_zero = apply_plc_proxy(noisy_src, mask, method="zero")
    deg_repeat = apply_plc_proxy(noisy_src, mask, method="fade_repeat")
    deg_ola = apply_plc_proxy(noisy_src, mask, method="ola_decay")
    spliced, _ = apply_codec_delay_drift(
        deg_zero,
        orig,
        window_start_ms=splice_start_ms,
        window_ms=splice_window_ms,
        uncompensated_delay_ms=delay_ms,
    )

    lost_rate = float(mask.mean())
    mean_burst_frames = 0.0
    if spans:
        mean_burst_frames = float(np.mean([(hi - lo) / 20.0 for lo, hi in spans]))

    return {
        "duration_ms": duration_ms,
        "transcript": transcript,
        "word_timestamps": word_meta,
        "loss_spans_ms": spans,
        "loss_rate": round(lost_rate, 4),
        "n_bursts": len(spans),
        "mean_burst_ms": round(mean_burst_frames * 20.0, 1),
        "markov_states": states,
        "envelopes": {
            "original": compute_waveform_envelope(orig, 96),
            "zero": compute_waveform_envelope(deg_zero, 96),
            "fade_repeat": compute_waveform_envelope(deg_repeat, 96),
            "ola_decay": compute_waveform_envelope(deg_ola, 96),
            "spliced": compute_waveform_envelope(spliced, 96),
        },
        "loss_mask_bins": [
            round(float(c.mean()), 3) for c in np.array_split(mask.astype(np.float32), 96)
        ],
        "metrics": {
            "zero_snr_db": compute_snr_db(orig, deg_zero),
            "fade_repeat_snr_db": compute_snr_db(orig, deg_repeat),
            "ola_decay_snr_db": compute_snr_db(orig, deg_ola),
            "spliced_snr_db": compute_snr_db(orig, spliced),
            "delay_penalty_db": round(
                compute_snr_db(
                    orig,
                    apply_codec_delay_drift(deg_zero, orig, splice_start_ms, splice_window_ms, 0.0)[0],
                )
                - compute_snr_db(orig, spliced),
                2,
            ),
        },
        "evidence_level": "SYNTHETIC_AUDIO",
        "note": (
            "Gilbert–Elliott burst loss + PLC proxy simulation. Demonstrates "
            "why codec lookahead delay (e.g., 6.5 ms) must be compensated before splicing."
        ),
    }
