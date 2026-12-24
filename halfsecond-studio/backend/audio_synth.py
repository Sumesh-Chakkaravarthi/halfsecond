"""Pure-NumPy speech-like formant synthesizer and spectrogram analyzer.

Generates deterministic, watermarked SYNTHETIC audio arrays (16 kHz mono PCM16)
so the interactive waveform viewer, packet-loss erasure preview, 500 ms splice
demonstration, and Web Audio playback work completely offline without bundling
any unconsented human speech recordings.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from .config import SETTINGS
from .core_engine import write_wav_pcm16

SR = SETTINGS.natural_audio.sample_rate_hz


# Vowel-like formant triplets (F1, F2, F3 in Hz) for syllable envelope synthesis
_FORMANTS: Tuple[Tuple[float, float, float], ...] = (
    (660.0, 1720.0, 2410.0),  # /ae/
    (530.0, 1840.0, 2480.0),  # /e/
    (390.0, 1990.0, 2550.0),  # /I/
    (270.0, 2290.0, 3010.0),  # /i/
    (570.0, 840.0, 2410.0),   # /o/
    (730.0, 1090.0, 2440.0),  # /a/
    (440.0, 1020.0, 2240.0),  # /U/
)


def _voiced_syllable(n_samples: int, f0_start: float, f0_end: float, fmt: Tuple[float, float, float]) -> np.ndarray:
    """Synthesize a soft harmonic voiced syllable envelope using additive formants."""
    t = np.linspace(0.0, n_samples / float(SR), n_samples, endpoint=False)
    f0 = np.linspace(f0_start, f0_end, n_samples)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(SR)

    sig = np.zeros(n_samples, dtype=np.float32)
    f1, f2, f3 = fmt
    for h in range(1, 14):
        freq = f0_start * h
        if freq > 3800.0:
            break
        # Gaussian spectral weighting around the three formant centers
        gain = (
            1.0 * math.exp(-((freq - f1) / 140.0) ** 2)
            + 0.72 * math.exp(-((freq - f2) / 210.0) ** 2)
            + 0.42 * math.exp(-((freq - f3) / 280.0) ** 2)
        )
        sig += (gain * np.sin(phase * h)).astype(np.float32)

    # Raised-cosine syllable envelope with natural attack/release (clipped to avoid float32 -eps NaN)
    env = np.clip(np.sin(np.pi * np.linspace(0.0, 1.0, n_samples, dtype=np.float32)), 0.0, 1.0) ** 0.75
    return sig * env


def synthesize_utterance(
    duration_ms: int = 3400,
    transcript: str = "Send fifteen boxes to gate sixty.",
    seed: int = 42,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Generate a synthetic word-cadence waveform with word boundary timestamps."""
    rng = np.random.default_rng(seed)
    total = int(round(duration_ms * (SR / 1000.0)))
    wave_out = np.zeros(total, dtype=np.float32)

    words = [w.strip(".,!?") for w in transcript.split() if w.strip(".,!?")]
    if not words:
        words = ["signal"]

    pad_ms = int(duration_ms * 0.06)
    usable_ms = max(400, duration_ms - 2 * pad_ms)
    weights = np.array([max(0.7, len(w) * 0.35 + 0.5) for w in words], dtype=np.float64)
    weights /= weights.sum()

    cursor_ms = float(pad_ms)
    word_meta: List[Dict[str, Any]] = []
    base_pitch = float(rng.uniform(118.0, 168.0))

    for idx, w in enumerate(words):
        dur_w = float(usable_ms * weights[idx])
        gap_ms = min(55.0, dur_w * 0.14)
        speak_ms = max(80.0, dur_w - gap_ms)
        lo = int(round(cursor_ms * (SR / 1000.0)))
        hi = min(total, lo + int(round(speak_ms * (SR / 1000.0))))
        if hi - lo > 16:
            f_start = base_pitch * float(rng.uniform(0.92, 1.12))
            f_end = base_pitch * float(rng.uniform(0.84, 1.08))
            fmt = _FORMANTS[(idx + seed) % len(_FORMANTS)]
            syl = _voiced_syllable(hi - lo, f_start, f_end, fmt)
            # Add subtle consonant fricative burst at onset for realistic spectral texture
            n_fric = min((hi - lo) // 6, 360)
            if w.lower()[0] in ("s", "f", "t", "g", "k", "p", "b") and n_fric > 16:
                fric = rng.normal(0.0, 0.25, size=n_fric).astype(np.float32)
                fric *= np.hanning(n_fric).astype(np.float32)
                syl[:n_fric] += fric * 0.55
            wave_out[lo:hi] += syl

        word_meta.append(
            {
                "word": w,
                "start_ms": int(round(cursor_ms)),
                "end_ms": int(round(cursor_ms + speak_ms)),
            }
        )
        cursor_ms += dur_w

    # Gentle background acoustic floor (keeps waveform visibly alive outside bursts)
    wave_out += rng.normal(0.0, 0.004, size=total).astype(np.float32)
    peak = max(float(np.max(np.abs(wave_out))), 1e-6)
    wave_out = (wave_out / peak) * 0.88
    return wave_out, word_meta


def compute_waveform_envelope(samples: np.ndarray, bins: int = 160) -> List[float]:
    """Downsample audio into normalized peak-amplitude envelope bins."""
    if len(samples) == 0:
        return [0.0] * bins
    chunks = np.array_split(samples, bins)
    return [round(float(np.max(np.abs(c))), 4) if len(c) else 0.0 for c in chunks]


def compute_spectrogram_grid(
    samples: np.ndarray,
    time_bins: int = 64,
    freq_bins: int = 24,
) -> List[List[float]]:
    """Compute log-power STFT spectrogram matrix [time_bins][freq_bins] normalized [0, 1]."""
    win = 512
    if len(samples) < win:
        samples = np.pad(samples, (0, win - len(samples)))
    hop = max(1, (len(samples) - win) // max(1, time_bins - 1))
    window_fn = np.hanning(win).astype(np.float32)
    rows: List[List[float]] = []
    for t in range(time_bins):
        lo = min(t * hop, len(samples) - win)
        seg = samples[lo : lo + win] * window_fn
        mag = np.abs(np.fft.rfft(seg))[: 1 + freq_bins * 4]
        spec = np.log1p(mag[1 : 1 + freq_bins * 4].reshape(freq_bins, 4).mean(axis=1))
        rows.append(spec.tolist())
    arr = np.array(rows, dtype=np.float32)
    hi = max(float(arr.max()), 1e-6)
    return np.round(arr / hi, 4).tolist()


def build_demo_audio_bundle(
    preset: Dict[str, Any],
    include_wav_bytes: bool = False,
) -> Dict[str, Any]:
    """Create waveform, degraded copy, spectrogram, and optional PCM16 WAV bytes."""
    from .natural_probe import erase_spans

    duration_ms = int(preset["duration_ms"])
    transcript = str(preset["transcript"])
    loss_spans = [tuple(pair) for pair in preset.get("default_loss_ms", [])]
    orig, word_meta = synthesize_utterance(duration_ms=duration_ms, transcript=transcript, seed=42)
    degraded, mask = erase_spans(orig, loss_spans)

    bundle: Dict[str, Any] = {
        "id": preset["id"],
        "transcript": transcript,
        "duration_ms": duration_ms,
        "sample_rate_hz": SR,
        "word_timestamps": word_meta,
        "loss_spans_ms": loss_spans,
        "original_envelope": compute_waveform_envelope(orig, 160),
        "degraded_envelope": compute_waveform_envelope(degraded, 160),
        "loss_mask_bins": [
            round(float(c.mean()), 3) for c in np.array_split(mask.astype(np.float32), 160)
        ],
        "spectrogram_original": compute_spectrogram_grid(orig, 56, 20),
        "spectrogram_degraded": compute_spectrogram_grid(degraded, 56, 20),
        "evidence_level": "SYNTHETIC_AUDIO",
        "watermark": "SYNTHETIC DEMO SIGNAL — NOT REAL HUMAN SPEECH",
    }
    if include_wav_bytes:
        bundle["original_wav_bytes"] = write_wav_pcm16(orig, SR)
        bundle["degraded_wav_bytes"] = write_wav_pcm16(degraded, SR)
    return bundle
