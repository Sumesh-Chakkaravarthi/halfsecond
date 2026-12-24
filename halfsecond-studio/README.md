# HalfSecond Studio

**Interactive 3D WebGL2 Acoustic Research Platform & Applied ML Backend**

Built around `HalfSecond_Blueprint.pdf` (23 Dec 2026) and the starter benchmark in `../HalfSecond/`.

> **Evidence Boundary**: All bundled starter metrics are **SIMULATED SCORES ONLY**
> (`seed=42`, 600 calls × 2 questions). Do **not** cite simulated numbers on a résumé
> as real-speech evidence. Follow the 8-week roadmap and sealed 24/6/10 consenting
> speaker split before claiming any empirical improvement.

## Quick Launch (One Command)

```bash
cd halfsecond-studio
./start.sh
```

Then open `http://127.0.0.1:8000` in Chrome/Safari/Edge. Zero Node.js or `npm install`
step required — the frontend uses native ES Modules + a custom zero-dependency WebGL2
& GLSL ES 3.00 3D engine with multi-pass HDR bloom and GPU color-ID raycast picking.

## Architecture Overview

- **8 Interactive 3D WebGL2 Scenes**:
  1. **Overview / Hero** — *"Send fifteen boxes to gate sixty"* volumetric waveform ribbons,
     amber packet-loss fracture voids, orbiting 500 ms holographic lens, and live FFT spectrogram.
  2. **Replay Lab 3D** — All 600 × 2 paired calls from `cases.npz`, clickable 3D digit monoliths,
     sender buffer repair beam, signed-gain particle bursts (`+1` mint / `0` / `−1` coral),
     filters (`harm`, `fail`, `differ`, `dual`, `fixed`, `skip`), and custom seed re-runner.
  3. **PyTorch Transformer** — Real `QueryConditionedTemporalTransformer` (2-layer × 4-head,
     128-D) cutaway with live animated 3D cubic-Bezier attention arcs, editable burst-loss
     timeline, frozen `probe.py` grammar parser, ECE reliability curve, and CPU micro-training.
  4. **Evaluation Arena** — 9-policy 3D bar city, floating Oracle ceiling plane, 10-seed ribbon,
     2,000-resample paired speaker bootstrap CI, controlled 7-variant ablation suite, and Pareto curve.
  5. **Dispatch Demo** — Push-to-talk Web Audio client buffer, TTL countdown torus, 1-request-per-turn
     cap, fault injection (`missing`, `late`, `duplicate`, `expired`, `corrupted_original`),
     RFC 7587 equal-codec byte accounting (highlighting the 16,000 B raw PCM16 vs 12,000 B Opus trap),
     and p50/p95/p99 wall-time latency model.
  6. **Roadmap** — Ascending 8-week helix with Week 1 Early-Exit Gate,
     Compute-Before-Spending calculator (`136,800` decodes = `7.6` serial hours), and SHA-256 split hasher.
  7. **Research Constellation** — 17-node 3D citation constellation, prior-art delta cards,
     5 hiring playbooks, and 45-second launch video storyboard.
  8. **Codec Lab** — 4-ribbon Gilbert–Elliott Markov burst loss & PLC proxy chamber,
     codec-delay drift penalty analyzer, local-only real WAV QA & log-Mel spectrogram,
     FSDD 6-fold speaker-disjoint dry-run, Wav2Vec2 → Whisper transfer flip matrix,
     and isolated Tamil–English bilingual parser.

## Running Tests & Static Audit

```bash
/opt/anaconda3/bin/python3 -m pytest tests/test_backend.py -v
/opt/anaconda3/bin/python3 tests/verify_static.py
```

## Headless Reproducibility CLI

```bash
python3 -m backend.experiment_cli summary
python3 -m backend.experiment_cli bootstrap --resamples 2000
python3 -m backend.experiment_cli fsdd-dryrun
python3 -m backend.experiment_cli transfer
python3 -m backend.experiment_cli bytes
python3 -m backend.experiment_cli export-model-card --out MODEL_CARD_DRAFT.md
```
