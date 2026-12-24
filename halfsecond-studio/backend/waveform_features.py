"""Pure-NumPy acoustic feature extraction and WAV quality-assurance toolkit.

Prepares natural-speech 16 kHz mono recordings (Blueprint page 5, Week 2)
before feeding frozen Wav2Vec2-Base-960h:
  - DC offset removal & peak normalization
  - Clipping ratio & headroom detection
  - Frame-level RMS energy (dBFS) & zero-crossing rate (ZCR)
  - Energy-based Voice Activity Detection (VAD) & leading/trailing silence trim
  - Pure-NumPy Mel filterbank & 40-bin log-Mel spectrogram extractor
  - Approximate syllable-rate estimator for speaking-rate diagnostics
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 40,
    f_min: float = 60.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Construct triangular Mel filterbank matrix [n_mels, n_fft // 2 + 1]."""
    hi_hz = f_max if f_max is not None else float(sample_rate) * 0.5
    mels = np.linspace(float(hz_to_mel(f_min)), float(hz_to_mel(hi_hz)), n_mels + 2)
    hz_pts = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)

    for m in range(1, n_mels + 1):
        left = int(bins[m - 1])
        center = int(bins[m])
        right = int(bins[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(max(0, left), min(n_freqs, center)):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(max(0, center), min(n_freqs, right)):
            fb[m - 1, k] = (right - k) / float(right - center)
    return fb


def compute_log_mel_spectrogram(
    samples: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_samples: int = 160,
    n_mels: int = 40,
) -> np.ndarray:
    """Compute [n_frames, n_mels] log-Mel spectrogram purely in NumPy."""
    sig = np.asarray(samples, dtype=np.float32)
    if len(sig) < n_fft:
        sig = np.pad(sig, (0, n_fft - len(sig)))
    n_frames = 1 + (len(sig) - n_fft) // max(hop_samples, 1)
    win = np.hanning(n_fft).astype(np.float32)
    fb = build_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)

    spec = np.zeros((n_frames, n_mels), dtype=np.float32)
    for i in range(n_frames):
        lo = i * hop_samples
        frame = sig[lo : lo + n_fft] * win
        power = (np.abs(np.fft.rfft(frame, n=n_fft)) ** 2) / float(n_fft)
        mel_e = fb @ power
        spec[i] = np.log(np.maximum(mel_e, 1e-8))
    return spec


def remove_dc_and_normalize(samples: np.ndarray, target_peak: float = 0.92) -> np.ndarray:
    """Remove DC bias and peak-normalize mono audio safely."""
    x = np.asarray(samples, dtype=np.float32)
    if len(x) == 0:
        return x
    x = x - float(np.mean(x))
    peak = max(float(np.max(np.abs(x))), 1e-6)
    return (x / peak) * float(target_peak)


def frame_rms_dbfs(
    samples: np.ndarray,
    frame_samples: int = 320,
    hop_samples: int = 320,
) -> np.ndarray:
    """Compute per-frame RMS energy in dBFS (floored at −90 dBFS)."""
    x = np.asarray(samples, dtype=np.float32)
    if len(x) < frame_samples:
        rms = math.sqrt(float(np.mean(x * x)) + 1e-12)
        return np.array([max(-90.0, 20.0 * math.log10(rms))], dtype=np.float32)
    n_frames = 1 + (len(x) - frame_samples) // max(hop_samples, 1)
    out = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = x[i * hop_samples : i * hop_samples + frame_samples]
        rms = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
        out[i] = max(-90.0, 20.0 * math.log10(rms))
    return out


def frame_zero_crossing_rate(
    samples: np.ndarray,
    frame_samples: int = 320,
    hop_samples: int = 320,
) -> np.ndarray:
    """Compute per-frame zero-crossing rate [0, 1] distinguishing fricatives/silence."""
    x = np.asarray(samples, dtype=np.float32)
    if len(x) < frame_samples:
        return np.array([0.0], dtype=np.float32)
    n_frames = 1 + (len(x) - frame_samples) // max(hop_samples, 1)
    out = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = x[i * hop_samples : i * hop_samples + frame_samples]
        signs = np.signbit(seg)
        out[i] = float(np.mean(signs[1:] != signs[:-1]))
    return out


def energy_vad_segments(
    samples: np.ndarray,
    sample_rate: int = 16000,
    frame_ms: int = 20,
    threshold_db: float = -38.0,
    min_active_frames: int = 3,
) -> List[Tuple[int, int]]:
    """Return active speech segments [(start_ms, end_ms)] using adaptive RMS VAD."""
    frame_n = max(1, int(sample_rate * frame_ms // 1000))
    db = frame_rms_dbfs(samples, frame_n, frame_n)
    active = db >= threshold_db
    segs: List[Tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif (not flag) and start is not None:
            if i - start >= min_active_frames:
                segs.append((start * frame_ms, i * frame_ms))
            start = None
    if start is not None and len(active) - start >= min_active_frames:
        segs.append((start * frame_ms, len(active) * frame_ms))
    return segs


def estimate_syllable_rate_hz(
    samples: np.ndarray,
    sample_rate: int = 16000,
) -> float:
    """Estimate rough speaking rate (syllable peaks per second) from energy envelope."""
    frame_n = max(1, sample_rate // 50)  # 20 ms
    db = frame_rms_dbfs(samples, frame_n, frame_n)
    if len(db) < 6:
        return 0.0
    # Smooth with 3-tap moving average and count local peaks above floor
    smooth = np.convolve(db, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
    thresh = float(np.percentile(smooth, 55)) + 3.0
    peaks = 0
    last_peak = -4
    for i in range(1, len(smooth) - 1):
        if smooth[i] > thresh and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            if i - last_peak >= 4:  # >= 80 ms between syllables
                peaks += 1
                last_peak = i
    dur_sec = max(len(samples) / float(sample_rate), 0.1)
    return round(peaks / dur_sec, 2)


def audit_clip_quality(
    samples: np.ndarray,
    sample_rate: int = 16000,
) -> Dict[str, Any]:
    """Run Week 2 natural-speech ingestion QA checks on a single mono clip."""
    x = np.asarray(samples, dtype=np.float32)
    duration_ms = int(round(len(x) / max(sample_rate / 1000.0, 1.0)))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    dc_offset = float(np.mean(x)) if len(x) else 0.0
    clipped_frac = float(np.mean(np.abs(x) >= 0.99)) if len(x) else 0.0
    rms_db = frame_rms_dbfs(x, max(1, sample_rate // 50), max(1, sample_rate // 50))
    zcr = frame_zero_crossing_rate(x, max(1, sample_rate // 50), max(1, sample_rate // 50))
    vad = energy_vad_segments(x, sample_rate=sample_rate)
    speech_ms = sum(hi - lo for lo, hi in vad)
    speech_ratio = speech_ms / max(float(duration_ms), 1.0)
    syll_rate = estimate_syllable_rate_hz(x, sample_rate=sample_rate)

    warnings: List[str] = []
    if sample_rate != 16000:
        warnings.append(f"Sample rate is {sample_rate} Hz (expected 16,000 Hz for Wav2Vec2).")
    if duration_ms < 500:
        warnings.append("Clip is shorter than the 500 ms replay window budget.")
    if clipped_frac > 0.005:
        warnings.append(f"Clipping detected on {clipped_frac * 100:.2f}% of samples.")
    if abs(dc_offset) > 0.02:
        warnings.append(f"Significant DC offset ({dc_offset:+.4f}); remove before feature caching.")
    if speech_ratio < 0.2:
        warnings.append("Low active speech ratio (<20%) — verify mic capture and silence trimming.")

    return {
        "duration_ms": duration_ms,
        "sample_rate_hz": sample_rate,
        "peak_amplitude": round(peak, 4),
        "dc_offset": round(dc_offset, 5),
        "clipped_fraction": round(clipped_frac, 5),
        "mean_rms_dbfs": round(float(np.mean(rms_db)), 2),
        "noise_floor_dbfs": round(float(np.percentile(rms_db, 10)), 2),
        "mean_zcr": round(float(np.mean(zcr)), 4),
        "vad_segments_ms": vad,
        "speech_ratio": round(speech_ratio, 3),
        "estimated_syllable_rate_hz": syll_rate,
        "passed": len(warnings) == 0,
        "warnings": warnings,
    }
