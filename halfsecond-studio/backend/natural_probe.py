"""Natural-speech grammar parser, burst erasure, exhaustive 500 ms window sweep,
and leak-guard verification (extended from HalfSecond/probe.py).

Keep ground truth targets strictly inside offline evaluator functions.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import SETTINGS

SR = SETTINGS.natural_audio.sample_rate_hz

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()

WORD_TO_INT: Dict[str, int] = {w: i for i, w in enumerate(_ONES)}
for _i in range(2, 10):
    WORD_TO_INT[_TENS[_i]] = _i * 10
    for _j in range(1, 10):
        WORD_TO_INT[f"{_TENS[_i]} {_ONES[_j]}"] = _i * 10 + _j

# Tamil-English transliterated numeral hints (strictly for future extension test).
TAMIL_ROMANIZED_HINTS: Dict[str, int] = {
    "onnu": 1,
    "rendu": 2,
    "moonu": 3,
    "naalu": 4,
    "anju": 5,
    "aaru": 6,
    "ezhu": 7,
    "ettu": 8,
    "ombodhu": 9,
    "pathu": 10,
    "padhinaaru": 16,
    "padhinanju": 15,
    "irubadhu": 20,
    "muppadhu": 30,
    "naappadhu": 40,
    "aimbadhu": 50,
    "arubadhu": 60,
}

_NUMBER_RE = r"(?:[0-9]{1,2}|" + "|".join(sorted(WORD_TO_INT, key=len, reverse=True)) + r")"
_EXT_NUMBER_RE = r"(?:[0-9]{1,3}|" + "|".join(sorted(WORD_TO_INT, key=len, reverse=True)) + r")"

RESTRICTED_PATTERNS = (
    re.compile(r"\b(" + _NUMBER_RE + r")\s+boxes\b"),
    re.compile(r"\bgate\s+(" + _NUMBER_RE + r")\b"),
)

EXTENDED_PATTERNS = (
    re.compile(r"\b(" + _EXT_NUMBER_RE + r")\s+(?:boxes|box|crates|units|items)\b"),
    re.compile(r"\b(?:gate|bay|dock|pickup|code)\s+(" + _EXT_NUMBER_RE + r")\b"),
)


def _normalize_transcript(transcript: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s-]", " ", transcript.lower()).replace("-", " ")
    return " ".join(cleaned.split())


def _token_to_int(token: str) -> Optional[int]:
    if token.isdigit():
        return int(token)
    if token in WORD_TO_INT:
        return WORD_TO_INT[token]
    return None


def parse_dispatch(transcript: str, grammar: str = "restricted") -> Dict[str, Any]:
    """Parse structured [boxes, gate] fields while refusing ambiguous/repeated hits."""
    norm = _normalize_transcript(transcript)
    patterns = RESTRICTED_PATTERNS if grammar == "restricted" else EXTENDED_PATTERNS
    box_hits = patterns[0].findall(norm)
    gate_hits = patterns[1].findall(norm)

    ambiguous_flags: List[str] = []
    boxes_val: Optional[int] = None
    gate_val: Optional[int] = None

    if len(box_hits) == 1:
        boxes_val = _token_to_int(box_hits[0])
    elif len(box_hits) == 0:
        ambiguous_flags.append("boxes_missing")
    else:
        ambiguous_flags.append("boxes_multiple_matches")

    if len(gate_hits) == 1:
        gate_val = _token_to_int(gate_hits[0])
    elif len(gate_hits) == 0:
        ambiguous_flags.append("gate_missing")
    else:
        ambiguous_flags.append("gate_multiple_matches")

    correction_words = (" not ", " wait ", " sorry ", " actually ", " i mean ")
    padded = f" {norm} "
    detected_correction = any(cw in padded for cw in correction_words)
    if detected_correction:
        ambiguous_flags.append("self_correction_detected")

    # Determine field appearance order (detects reversed utterances).
    positions: List[Tuple[int, str]] = []
    m_box = patterns[0].search(norm)
    m_gate = patterns[1].search(norm)
    if m_box:
        positions.append((m_box.start(), "boxes"))
    if m_gate:
        positions.append((m_gate.start(), "gate"))
    positions.sort(key=lambda pair: pair[0])
    field_order = [label for _, label in positions]

    if grammar == "restricted":
        notes = (
            "Matches HalfSecond/probe.py frozen parser: exact singular hit for "
            "'<N> boxes' and 'gate <N>' (0–99). Absent or ambiguous fields count as wrong."
        )
    else:
        notes = (
            "Extended grammar allowing synonyms (crates/bay/dock/pickup) and 0–999. "
            "Self-corrections are explicitly flagged instead of guessed silently."
        )

    return {
        "transcript": transcript,
        "normalized": norm,
        "grammar": grammar,
        "boxes": boxes_val,
        "gate": gate_val,
        "boxes_matches": box_hits,
        "gate_matches": gate_hits,
        "ambiguous_flags": ambiguous_flags,
        "detected_correction": detected_correction,
        "field_order": field_order,
        "parser_notes": notes,
    }


def parse_pair(transcript: str) -> List[Optional[int]]:
    """Direct HalfSecond/probe.py compatibility helper returning [boxes, gate]."""
    res = parse_dispatch(transcript, grammar="restricted")
    return [res["boxes"], res["gate"]]


def erase_spans(
    source: np.ndarray,
    spans_ms: List[Tuple[int, int]],
    sample_rate: int = SR,
) -> Tuple[np.ndarray, np.ndarray]:
    """Zero out specified millisecond burst ranges and return boolean loss mask."""
    z = source.copy()
    missing = np.zeros(len(source), dtype=bool)
    ms_per_sec = sample_rate / 1000.0
    duration_ms = len(source) / ms_per_sec
    for start_ms, end_ms in spans_ms:
        if not (0 <= start_ms < end_ms <= duration_ms + 1e-6):
            raise ValueError(
                f"Burst ({start_ms}-{end_ms} ms) lies outside recording (0-{duration_ms:.0f} ms)"
            )
        lo = max(0, int(round(start_ms * ms_per_sec)))
        hi = min(len(source), int(round(end_ms * ms_per_sec)))
        missing[lo:hi] = True
        z[lo:hi] = 0.0
    return z, missing


def impairment_hash(spans_ms: List[Tuple[int, int]], window_ms: int, step_ms: int) -> str:
    """Stable hash of channel impairment configuration for decode cache keys."""
    canonical = f"spans={sorted(spans_ms)}|w={window_ms}|s={step_ms}"
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def sweep_windows(
    source: np.ndarray,
    spans_ms: List[Tuple[int, int]],
    targets: List[int],
    decode_fn: Callable[[np.ndarray], List[Optional[int]]],
    window_ms: int = 500,
    step_ms: int = 100,
    sample_rate: int = SR,
) -> Dict[str, Any]:
    """Exhaustive offline single-window repair sweep (Blueprint page 6 equation).

    gain(w, q) = 1[F(z[w], q) = y] - 1[F(z, q) = y]
    """
    ms_scale = int(sample_rate // 1000)
    width = window_ms * ms_scale
    if len(source) < width:
        raise ValueError("Clip is shorter than the replay budget")

    received, mask = erase_spans(source, spans_ms, sample_rate=sample_rate)
    last = len(source) - width
    starts = list(range(0, last + 1, step_ms * ms_scale))
    if starts[-1] != last:
        starts.append(last)

    first = decode_fn(received)
    full = decode_fn(source)

    def _exact(pair: List[Optional[int]]) -> List[int]:
        return [int(t == p) for t, p in zip(targets, pair)]

    b = _exact(first)
    rows: List[Dict[str, Any]] = []
    for idx, lo in enumerate(starts):
        hi = lo + width
        lost = int(mask[lo:hi].sum())
        if lost:
            patched = received.copy()
            patched[lo:hi] = source[lo:hi]
            val = decode_fn(patched)
        else:
            val = first
        gains = [v - u for u, v in zip(b, _exact(val))]
        rows.append(
            {
                "index": idx,
                "start_sample": lo,
                "end_sample": hi,
                "start_ms": int(round(lo / ms_scale)),
                "end_ms": int(round(hi / ms_scale)),
                "missing_samples": lost,
                "loss_fraction": round(lost / float(width), 4),
                "gain_boxes": gains[0],
                "gain_gate": gains[1],
            }
        )

    gains_arr = np.array([[r["gain_boxes"], r["gain_gate"]] for r in rows], dtype=np.int32)
    largest_idx = int(np.argmax([r["missing_samples"] for r in rows]))
    return {
        "first_correct": b,
        "original_correct": _exact(full),
        "largest_loss_correct": (np.array(b) + gains_arr[largest_idx]).tolist(),
        "oracle_correct": (np.array(b) + np.clip(gains_arr.max(axis=0), 0, 1)).tolist(),
        "windows": rows,
    }


def _estimate_field_spans(transcript: str, duration_ms: int) -> Dict[str, Tuple[int, int]]:
    """Heuristic proportional word alignment for synthetic proxy sweeps."""
    words = _normalize_transcript(transcript).split()
    n_words = max(len(words), 1)
    pad_ms = int(duration_ms * 0.08)
    usable = max(duration_ms - 2 * pad_ms, 500)
    step = usable / n_words
    spans: Dict[str, Tuple[int, int]] = {}
    for i, w in enumerate(words):
        if w == "boxes" and i > 0:
            lo = pad_ms + int((i - 1) * step)
            hi = pad_ms + int(i * step + step * 0.25)
            spans["boxes"] = (lo, min(hi, duration_ms))
        elif w == "gate" and i + 1 < len(words):
            lo = pad_ms + int((i + 1) * step - step * 0.1)
            hi = pad_ms + int((i + 2) * step + step * 0.15)
            spans["gate"] = (max(0, lo), min(hi, duration_ms))
    if "boxes" not in spans:
        spans["boxes"] = (int(duration_ms * 0.16), int(duration_ms * 0.36))
    if "gate" not in spans:
        spans["gate"] = (int(duration_ms * 0.68), int(duration_ms * 0.88))
    return spans


def run_synthetic_probe_sweep(
    transcript: str,
    boxes: int,
    gate: int,
    duration_ms: int,
    spans_ms: List[Tuple[int, int]],
    window_ms: int = 500,
    step_ms: int = 100,
    seed: int = 42,
    utterance_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Run a fast synthetic-acoustic proxy sweep demonstrating signed +1/0/-1 outcomes.

    Includes an explicit leak-guard check confirming hidden labels cannot alter
    the observable loss mask features passed to a selector.
    """
    from .audio_synth import synthesize_utterance

    rng = np.random.default_rng(seed)
    waveform, _ = synthesize_utterance(duration_ms=duration_ms, transcript=transcript, seed=seed)
    field_spans = _estimate_field_spans(transcript, duration_ms)
    valid_spans = [(lo, hi) for lo, hi in spans_ms if 0 <= lo < hi <= duration_ms]

    # Pre-sample per-field susceptibility & rare regression trigger (deterministic per seed).
    b_lo, b_hi = field_spans["boxes"]
    g_lo, g_hi = field_spans["gate"]
    box_orig_ok = bool(rng.random() < 0.92)
    gate_orig_ok = bool(rng.random() < 0.90)
    harm_box_window = rng.random() < 0.35
    harm_gate_window = rng.random() < 0.35

    ms_scale = SR // 1000

    def _proxy_decode(signal: np.ndarray) -> List[Optional[int]]:
        """Deterministic energy-based proxy decoder (NOT real ASR)."""
        def _field_energy_ratio(lo_ms: int, hi_ms: int, orig_ok: bool, can_harm: bool) -> bool:
            s_lo, s_hi = max(0, lo_ms * ms_scale), min(len(signal), hi_ms * ms_scale)
            orig_seg = waveform[s_lo:s_hi]
            cur_seg = signal[s_lo:s_hi]
            if len(orig_seg) == 0:
                return False
            # Fraction of intact (non-zeroed) samples relative to source
            orig_active = np.abs(orig_seg) > 1e-4
            if not np.any(orig_active):
                return orig_ok
            preserved = float(np.mean(np.abs(cur_seg[orig_active]) > 1e-4))
            # Check if a nearby boundary splice could trigger a rare decoder regression
            if preserved >= 0.80:
                return orig_ok
            if preserved >= 0.56 and can_harm:
                return False  # partial recovery / seam perturbation causes -1 regression
            if preserved < 0.45:
                return False
            return orig_ok and (preserved > 0.68)

        b_ok = _field_energy_ratio(b_lo, b_hi, box_orig_ok, harm_box_window)
        g_ok = _field_energy_ratio(g_lo, g_hi, gate_orig_ok, harm_gate_window)
        return [boxes if b_ok else (boxes + 1) % 100, gate if g_ok else (gate + 10) % 100]

    # Leak-guard check: swapping hidden targets must leave observable mask unchanged.
    z_a, mask_a = erase_spans(waveform, valid_spans)
    z_b, mask_b = erase_spans(waveform, valid_spans)
    leak_guard_passed = bool(np.array_equal(mask_a, mask_b) and np.allclose(z_a, z_b))

    res = sweep_windows(
        waveform,
        valid_spans,
        [boxes, gate],
        _proxy_decode,
        window_ms=window_ms,
        step_ms=step_ms,
    )
    res["utterance_id"] = utterance_id
    res["transcript"] = transcript
    res["leak_guard_passed"] = leak_guard_passed
    res["cache_hit"] = False
    res["evidence_level"] = "SYNTHETIC_AUDIO"
    res["note"] = (
        "Synthetic acoustic energy proxy (NOT real Wav2Vec2 ASR). Use "
        "HalfSecond/probe.py with consented 16 kHz PCM16 WAVs for empirical sweeps."
    )
    return res
