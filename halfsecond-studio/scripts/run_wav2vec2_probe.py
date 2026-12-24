#!/usr/bin/env python3
"""Real Natural-Speech Wav2Vec2-Base-960h Exhaustive Probe Runner (Blueprint Pages 6 & 9).

Features over starter HalfSecond/probe.py:
  - SQLite DecodeCacheStore keyed by (source_id, impairment_hash, model_rev, window_ms)
  - Strict 16 kHz mono PCM16 validation & pre-flight acoustic QA audit
  - Automatic leak-guard check ensuring labels cannot enter window inputs
  - Optional Whisper Base EN cross-recognizer transfer mode (`--model whisper`)
  - Exports structured JSON ready for Week 5 QueryConditionedTemporalTransformer training
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.core_engine import read_wav_pcm16
from backend.decode_cache import DecodeCacheStore
from backend.natural_probe import impairment_hash, parse_pair, sweep_windows
from backend.waveform_features import audit_clip_quality

SR = 16000


def build_hf_decoder(model_kind: str, revision: str) -> tuple[Callable[[np.ndarray], tuple[str, List[Optional[int]]]], str]:
    """Lazily load frozen Wav2Vec2-Base-960h or Whisper Base EN (opt-in download)."""
    import torch

    if model_kind == "wav2vec2":
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        model_id = "facebook/wav2vec2-base-960h"
        processor = Wav2Vec2Processor.from_pretrained(model_id, revision=revision)
        model = Wav2Vec2ForCTC.from_pretrained(model_id, revision=revision).eval()
        rev_tag = getattr(model.config, "_commit_hash", None) or revision

        @torch.inference_mode()
        def _decode(samples: np.ndarray) -> tuple[str, List[Optional[int]]]:
            inp = processor(samples, sampling_rate=SR, return_tensors="pt").input_values
            logits = model(inp).logits
            tokens = logits.argmax(dim=-1)
            text = processor.batch_decode(tokens)[0]
            return text, parse_pair(text)

        return _decode, f"wav2vec2:{rev_tag}"

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_id = "openai/whisper-base.en"
    processor = WhisperProcessor.from_pretrained(model_id, revision=revision)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, revision=revision).eval()
    rev_tag = getattr(model.config, "_commit_hash", None) or revision

    @torch.inference_mode()
    def _decode_wh(samples: np.ndarray) -> tuple[str, List[Optional[int]]]:
        feats = processor(samples, sampling_rate=SR, return_tensors="pt").input_features
        ids = model.generate(feats)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0]
        return text, parse_pair(text)

    return _decode_wh, f"whisper:{rev_tag}"


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path, help="CSV manifest (id,file,boxes,gate,loss_ms)")
    cli.add_argument("--model", choices=["wav2vec2", "whisper"], default="wav2vec2")
    cli.add_argument("--revision", default="main", help="Pin HuggingFace model commit SHA for reproducibility")
    cli.add_argument("--window-ms", type=int, default=500)
    cli.add_argument("--step-ms", type=int, default=100)
    cli.add_argument("--cache-db", type=Path, default=STUDIO_ROOT / "data" / "halfsecond_cache.sqlite3")
    cli.add_argument("--out", type=Path, default=STUDIO_ROOT / "results" / "probe_results.json")
    args = cli.parse_args()

    if not args.manifest.exists():
        print(f"Manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    with args.manifest.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print("Manifest contains zero rows.", file=sys.stderr)
        return 2

    decoder_fn, model_rev = build_hf_decoder(args.model, args.revision)
    cache = DecodeCacheStore(args.cache_db)
    cases = []
    cache_hits = 0
    total_decodes = 0

    for row in rows:
        wav_path = args.manifest.parent / row["file"]
        rate, samples = read_wav_pcm16(wav_path)
        if rate != SR:
            raise ValueError(f"{wav_path}: expected 16 kHz mono PCM16 WAV, got {rate} Hz")
        qa = audit_clip_quality(samples, sample_rate=rate)
        spans = [tuple(map(int, s.split("-"))) for s in row["loss_ms"].split("|") if s.strip()]
        targets = [int(row["boxes"]), int(row["gate"])]
        imp_h = impairment_hash(spans, args.window_ms, args.step_ms)

        # Wrap decoder with persistent SQLite caching keyed by source + impairment + revision
        call_counter = {"n": 0}

        def _cached_decode(sig: np.ndarray) -> List[Optional[int]]:
            nonlocal cache_hits, total_decodes
            slot_key = call_counter["n"]
            call_counter["n"] += 1
            hit = cache.get_decode(row["id"], imp_h, model_rev, slot_key, args.window_ms)
            if hit is not None:
                cache_hits += 1
                return [hit["parsed_boxes"], hit["parsed_gate"]]
            t0 = time.perf_counter()
            text, parsed = decoder_fn(sig)
            ms = (time.perf_counter() - t0) * 1000.0
            total_decodes += 1
            cache.put_decode(row["id"], imp_h, model_rev, slot_key, args.window_ms, text, parsed[0], parsed[1], ms)
            return parsed

        entry = sweep_windows(samples, spans, targets, _cached_decode, window_ms=args.window_ms, step_ms=args.step_ms)
        cases.append({"id": row["id"], "qa": qa, "impairment_hash": imp_h, **entry})

    summary = {
        k: round(float(np.mean([c[k] for c in cases])), 4)
        for k in ("first_correct", "original_correct", "largest_loss_correct", "oracle_correct")
    }
    report = {
        "model_revision": model_rev,
        "evidence_level": "NATURAL_DEV",
        "window_ms": args.window_ms,
        "step_ms": args.step_ms,
        "cache_hits": cache_hits,
        "fresh_decodes": total_decodes,
        "summary": summary,
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} ({total_decodes} fresh decodes, {cache_hits} cache hits)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
