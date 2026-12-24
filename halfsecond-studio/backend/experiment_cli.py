"""Headless Reproducibility CLI for HalfSecond Studio.

Usage:
  python -m backend.experiment_cli summary
  python -m backend.experiment_cli bootstrap --resamples 2000
  python -m backend.experiment_cli fsdd-dryrun
  python -m backend.experiment_cli transfer
  python -m backend.experiment_cli export-model-card --out MODEL_CARD.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from .bilingual_extension import get_bilingual_sample_phrases, parse_tamil_english_dispatch
from .codec_plc import compute_codec_comparison_bundle
from .core_engine import load_starter_snapshot, run_experiment
from .fsdd_pipeline import generate_synthetic_six_speaker_corpus, run_six_fold_rotation
from .neural_selector import get_architecture_spec
from .statistics_lab import run_ablation_suite, run_paired_speaker_bootstrap, summarize_seeds
from .transport_sim import compute_byte_comparison
from .whisper_transfer import run_recognizer_transfer_simulation


def generate_model_card_markdown(meta: Dict[str, Any], arch: Dict[str, Any]) -> str:
    """Produce an honest, commit-ready Model Card draft reflecting Blueprint page 10."""
    return f"""# HalfSecond — Model Card (DRAFT · SIMULATED BASELINE ONLY)

> **Evidence boundary**: All numbers currently populated in this card come from
> **synthetic scores** (`seed={meta['seed']}`, `{meta['total_calls']}` calls × 2 questions).
> Do **not** cite these figures on a résumé as real-speech performance.

## Intended Use
Single-window (500 ms) source-audio acquisition selector for structured voice dispatch
(`boxes` quantity and `gate` identifier). Decides which 500 ms interval to fetch from
an opt-in, TTL-expiring local sender buffer — or skips replay / requests targeted
confirmation when expected gain `P(repair) − P(harm) ≤ τ`.

## Architecture
- **Name**: `{arch['name']}`
- **Frozen backbone**: `{arch['frozen_backbone']}`
- **Trainable parameters**: `{arch['trainable_params']:,}` (MLP control: `{arch['mlp_control_params']:,}`)
- **Transformer**: {arch['num_layers']} layers × {arch['num_heads']} heads, `d_model={arch['d_model']}`, dropout `{arch['dropout']}`
- **Scoring grid**: {arch['window_ms']} ms windows every {arch['stride_ms']} ms
- **Objective**: `{arch['loss_function']}`

## Starter Snapshot Metrics (SIMULATED)
| Policy | Exact Match | Fixed | Broken | Mean Extra ms |
|---|---:|---:|---:|---:|
| No replay | {meta['before'] * 100:.2f}% | 0 | 0 | 0.0 |
| Loss × uncertainty | {meta['forced']['loss_x_uncertainty']['exact_match'] * 100:.2f}% | {meta['forced']['loss_x_uncertainty']['fixed']} | {meta['forced']['loss_x_uncertainty']['broken']} | 500.0 |
| Learned selector (forced) | {meta['forced']['learned']['exact_match'] * 100:.2f}% | {meta['forced']['learned']['fixed']} | {meta['forced']['learned']['broken']} | 500.0 |
| Learned selector (optional) | {meta['optional']['learned']['exact_match'] * 100:.2f}% | {meta['optional']['learned']['fixed']} | {meta['optional']['learned']['broken']} | {meta['optional']['learned']['mean_extra_ms']:.1f} |
| Oracle (upper bound) | {meta['oracle_optional'] * 100:.2f}% | — | — | — |

## Known Limitations & Shortcuts To Remove
1. Starter uses known digit boundaries and fixed field order. Natural speech must randomize order and hide boundaries.
2. Zeroed packet-loss bursts omit Opus PLC concealment and network timing.
3. No real human speaker test has been sealed or evaluated yet.
4. Keep identity keys and unconsented raw audio out of Git.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="HalfSecond Studio reproducibility CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("summary", help="Print loaded snapshot metrics and 10-seed summary")
    p_boot = sub.add_parser("bootstrap", help="Run paired speaker bootstrap")
    p_boot.add_argument("--resamples", type=int, default=2000)
    sub.add_parser("fsdd-dryrun", help="Verify 6-fold speaker-disjoint rotation on synthetic audio")
    sub.add_parser("transfer", help="Run simulated Wav2Vec2 -> Whisper transfer comparison")
    sub.add_parser("ablation", help="Run controlled 7-variant ablation suite")
    sub.add_parser("codec", help="Run Gilbert-Elliott + PLC comparison report")
    sub.add_parser("bytes", help="Print RFC 7587 equal-codec byte accounting")
    sub.add_parser("bilingual", help="Test Tamil-English code-switched phrase parser")
    p_card = sub.add_parser("export-model-card", help="Write draft MODEL_CARD.md")
    p_card.add_argument("--out", type=Path, default=Path("MODEL_CARD_DRAFT.md"))

    args = parser.parse_args()
    meta, arrays, seed_rows, _ = load_starter_snapshot()

    if args.cmd == "summary":
        print(json.dumps({"meta": meta, "seeds": summarize_seeds(seed_rows)}, indent=2))
    elif args.cmd == "bootstrap":
        print(json.dumps(run_paired_speaker_bootstrap(arrays, resamples=args.resamples), indent=2))
    elif args.cmd == "fsdd-dryrun":
        corpus = generate_synthetic_six_speaker_corpus(clips_per_digit=3, seed=42)
        print(json.dumps(run_six_fold_rotation(corpus, calls_per_speaker=30, mode_label="SYNTHETIC NON-SPEECH DRY RUN"), indent=2))
    elif args.cmd == "transfer":
        print(json.dumps(run_recognizer_transfer_simulation(n_calls=240), indent=2))
    elif args.cmd == "ablation":
        print(json.dumps(run_ablation_suite(seed=42, n_calls=180), indent=2))
    elif args.cmd == "codec":
        print(json.dumps(compute_codec_comparison_bundle(), indent=2))
    elif args.cmd == "bytes":
        print(json.dumps(compute_byte_comparison(), indent=2))
    elif args.cmd == "bilingual":
        out = [parse_tamil_english_dispatch(p["transcript"]) for p in get_bilingual_sample_phrases()]
        print(json.dumps(out, indent=2))
    elif args.cmd == "export-model-card":
        text = generate_model_card_markdown(meta, get_architecture_spec())
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
