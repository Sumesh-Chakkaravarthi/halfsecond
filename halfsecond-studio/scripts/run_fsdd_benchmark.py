#!/usr/bin/env python3
"""Run the FSDD 6-Fold Speaker-Disjoint Rotation Benchmark (Blueprint Pages 4–5).

Supports both:
  1. Real Free Spoken Digit Dataset (CC BY-SA 4.0) — external to Git!
     Pass `--recordings path/to/recordings` (or `--download` to clone FSDD outside Git).
  2. Offline pipeline verification `--dry-run` using clearly labeled non-speech fixtures.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.fsdd_pipeline import (
    generate_synthetic_six_speaker_corpus,
    load_fsdd_corpus,
    run_six_fold_rotation,
)


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--recordings", type=Path, help="Path to FSDD recordings/ directory")
    cli.add_argument("--download", action="store_true", help="Clone external FSDD into ../data/fsdd (CC BY-SA 4.0)")
    cli.add_argument("--dry-run", action="store_true", help="Verify all 6 rotations on non-speech synthetic fixtures")
    cli.add_argument("--calls", type=int, default=120, help="Calls per held-out speaker per fold")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--out", type=Path, default=STUDIO_ROOT / "results" / "fsdd_rotations.json")
    args = cli.parse_args()

    fsdd_root = STUDIO_ROOT.parent / "data" / "fsdd"
    git_rev = None

    if args.dry_run:
        corpus = generate_synthetic_six_speaker_corpus(clips_per_digit=4, seed=args.seed)
        res = run_six_fold_rotation(
            corpus,
            calls_per_speaker=min(args.calls, 60),
            seed=args.seed,
            mode_label="SYNTHETIC NON-SPEECH 6-FOLD DRY RUN (pipeline check only)",
        )
        res["evidence_level"] = "SYNTHETIC_NON_SPEECH_DRY_RUN"
    else:
        rec_dir = args.recordings or (fsdd_root / "recordings")
        if args.download and not rec_dir.exists():
            fsdd_root.parent.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(
                ["git", "clone", "--depth", "1", "https://github.com/Jakobovski/free-spoken-digit-dataset.git", str(fsdd_root)]
            )
        if not rec_dir.exists():
            print(f"FSDD recordings directory not found at {rec_dir}. Use --download or --dry-run.", file=sys.stderr)
            return 2
        try:
            git_rev = subprocess.check_output(["git", "-C", str(rec_dir.parent), "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            git_rev = None
        corpus, meta = load_fsdd_corpus(rec_dir)
        res = run_six_fold_rotation(corpus, calls_per_speaker=args.calls, seed=args.seed)
        res["corpus_meta"] = meta
        res["corpus_git_revision"] = git_rev
        res["evidence_level"] = "FSDD_PILOT"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved 6-fold report to {args.out}")
    print(json.dumps(res["unweighted_speaker_means"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
