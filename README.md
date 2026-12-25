<div align="center">

![HalfSecond Banner](docs/images/hero-banner.svg)

# HalfSecond

**A voice app can recover just 500 milliseconds of a broken sentence. Which part should it ask for — and when would another listen make things worse?**

[![CI](https://github.com/Sumesh-Chakkaravarthi/halfsecond/actions/workflows/ci.yml/badge.svg)](https://github.com/Sumesh-Chakkaravarthi/halfsecond/actions/workflows/ci.yml)
[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-38bdf8?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-Temporal%20Transformer-a78bfa?style=flat-square&logo=pytorch&logoColor=white)](halfsecond-studio/backend/neural_selector.py)
[![WebGL2 Zero-Build](https://img.shields.io/badge/WebGL2-GLSL%20ES%203.00%20Zero--Build-8ef4cf?style=flat-square)](halfsecond-studio/frontend/index.html)
[![Evidence](https://img.shields.io/badge/starter%20scores-SIMULATED%20ONLY-f59e0b?style=flat-square)](DATA_CARD.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-4de4ae?style=flat-square)](LICENSE)

[**4K Demo Video**](demo/HalfSecond_Studio_Demo_4K.mp4) ·
[**Project & Interface PDF**](HalfSecond_Studio_Guide.pdf) ·
[**Quickstart**](#-quickstart-one-command) ·
[**Research Protocol**](PROTOCOL.md) ·
[**Architecture**](docs/ARCHITECTURE.md) ·
[**Model Card**](MODEL_CARD.md) ·
[**Data Card**](DATA_CARD.md) ·
[**Interview Guide**](docs/INTERVIEW_GUIDE.md)

</div>

---

> **Evidence Boundary (`SIMULATED SCORES ONLY`)**: Every metric bundled in the starter snapshot (`HalfSecond/example/cases.npz`, `seed=42`, 600 calls × 2 questions) comes from **synthetic scores** generated under matching train/test assumptions. Do **not** cite simulated numbers on a résumé or benchmark claim as real-speech evidence. Follow the locked 24/6/10 consenting-speaker [PROTOCOL.md](PROTOCOL.md) before claiming empirical gains.

---

## The Problem: One Broken Number Breaks the Order

Consider the spoken dispatch utterance: **“Send fifteen boxes to gate sixty.”** Both *“fifteen”* and *“sixty”* suffered packet loss. The receiver can afford **one** 500 ms recovery request from an opt-in local sender buffer:

| Downstream Question | Same Damaged Audio | Optimal 500 ms Request |
|---|---|---|
| **How many boxes?** | Fixed | Request the window spanning **“fifteen”** |
| **Which gate?** | Fixed | Request the window spanning **“sixty”** |

Transcript Word Error Rate (WER) can look acceptable while a single misrecognized quantity or gate ruins the entire transaction. Rather than asking *“which frame is loudest or most uncertain?”*, HalfSecond directly trains a query-conditioned selector on the **signed change** in exact field accuracy for every allowed window:

$$\mathrm{gain}(w, q) = \mathbf{1}[F(z[w], q) = y] - \mathbf{1}[F(z, q) = y] \in \{-1\text{ harm},\ 0\text{ unchanged},\ +1\text{ repair}\}$$

and ranks candidates by $P(\text{repair}) - P(\text{harm})$, skipping replay (or asking targeted confirmation) whenever expected gain falls below a development-tuned threshold $\tau$.

---

## Demo Video (4K UHD) & Project Guide PDF

- **4K Narrated & Captioned Demo Video (`3840×2160` H.264 + neural voiceover)**: [`demo/HalfSecond_Studio_Demo_4K.mp4`](demo/HalfSecond_Studio_Demo_4K.mp4)
  - Sidecar captions: [`demo/HalfSecond_Studio_Demo_4K.srt`](demo/HalfSecond_Studio_Demo_4K.srt) · [`demo/HalfSecond_Studio_Demo_4K.vtt`](demo/HalfSecond_Studio_Demo_4K.vtt)
  - Full walkthrough covering all 8 interactive 3D scenes, Call #20 (`−1` harm), Call #7 (`+1` repair), PyTorch Transformer sweep, 2,000-resample paired bootstrap, Dispatch fault injection, RFC 7587 byte trap, Codec Lab, and quickstart commands.
- **Illustrated Project & Interface Guide (10-page PDF)**: [`HalfSecond_Studio_Guide.pdf`](HalfSecond_Studio_Guide.pdf)
- **Original Research Blueprint (11-page PDF)**: [`HalfSecond_Blueprint.pdf`](HalfSecond_Blueprint.pdf)

> **GitHub Website Link Note**: The repository's **About → Website** link points to `http://127.0.0.1:8000`, the local HalfSecond Studio URL served after running `./halfsecond-studio/start.sh` (or `docker compose up --build`).

---

## Quickstart (One Command)

Zero Node.js or build step required. The frontend uses native ES modules and a custom zero-dependency WebGL2 / GLSL ES 3.00 engine (Cook-Torrance GGX PBR, HDR bloom, GPU color-ID picking, 1,400+ particles).

```bash
# 1. Launch HalfSecond Studio (FastAPI + PyTorch + 3D WebGL2)
./halfsecond-studio/start.sh
# Open http://127.0.0.1:8000

# 2. Or run with Docker
docker compose up --build

# 3. Verify everything (static/GLSL/security audit + adversarial leak guard + 38 pytest tests)
make verify
```

---

## What Is Inside

### 1. **HalfSecond Studio** (`halfsecond-studio/`) — 8 Interactive 3D WebGL2 Scenes
| Key | Scene | Capabilities |
|---:|---|---|
| `1` | **Overview** | Dual volumetric waveforms, amber packet-loss voids, orbiting 500 ms glass lens, live Web Audio FFT spectrogram |
| `2` | **Replay Lab** | All 600 × 2 paired calls (`cases.npz`), GPU-clickable 3D digit monoliths, filters (`−1 harm`, `fail`, `differ`, `dual`, `skip`), root-cause taxonomy drawer |
| `3` | **Transformer** | Real PyTorch `QueryConditionedTemporalTransformer` (2L × 4H, 128-D) cutaway, live 3D Bezier attention arcs, burst-loss timeline editor, frozen `probe.py` parser, **Wk5 Grid** sweep |
| `4` | **Evaluation** | 9-policy 3D bar city, translucent Oracle ceiling, 10-seed landscape ribbon, **2,000-resample paired speaker bootstrap** + exact sign-flip *p*-value, 7-variant ablation suite |
| `5` | **Dispatch Demo** | Opt-in push-to-talk Web Audio buffer, TTL countdown torus, 1-request-per-turn cap, fault injection (`missing`, `late`, `duplicate`, `expired`, `corrupted_original`), RFC 7587 byte accounting |
| `6` | **Roadmap** | Ascending 8-week helix with Week 1 Early-Exit Gate ring, Compute-Before-Spending calculator (`136,800` decodes = `7.6` serial hrs), SHA-256 split hasher, 40-speaker consent studio |
| `7` | **Research** | 17-node 3D citation constellation, prior-art delta cards, 5 hiring playbooks, 45-second launch video storyboard, copy-ready templates |
| `8` | **Codec Lab** | 4-ribbon Gilbert–Elliott Markov loss & PLC proxy chamber, delay-drift SNR penalty, **local-only real WAV QA & log-Mel spectrogram**, FSDD 6-fold dry run, Wav2Vec2 → Whisper transfer matrix, isolated Tamil–English parser |

Press `⌘K` / `/` for the command palette, `G` for live GPU telemetry, `D` for the error taxonomy drawer, `F` for Zen 3D viewport inspection, or `?` for shortcuts.

### 2. **Reproducible ML & Research Scripts** (`halfsecond-studio/scripts/`)
```bash
# Adversarial bit-identity leak audit (swapping y / clean audio must not alter inputs)
python3 halfsecond-studio/scripts/verify_no_leak.py

# FSDD 6-fold speaker-disjoint 2/2/1/1 rotation (dry-run offline OR real CC BY-SA 4.0 corpus)
python3 halfsecond-studio/scripts/run_fsdd_benchmark.py --dry-run
python3 halfsecond-studio/scripts/run_fsdd_benchmark.py --download --calls 120

# Real Wav2Vec2-Base-960h or Whisper Base EN exhaustive 500 ms sweep with SQLite cache
python3 halfsecond-studio/scripts/run_wav2vec2_probe.py HalfSecond/pilot.csv --model wav2vec2

# PyTorch training + early stopping on dev utility + temperature scaling calibration
python3 halfsecond-studio/scripts/train_selector.py --epochs 10

# One-shot sealed test evaluator verifying SHA-256 split lock
python3 halfsecond-studio/scripts/evaluate_sealed.py --resamples 2000

# Export JSON summary, LaTeX tables, and standalone HTML audit dossier
make export
```

### 3. **Original Starter Benchmark** (`HalfSecond/`)
Preserved untouched alongside `HalfSecond_Blueprint.pdf` for complete traceability (`engine.py`, `probe.py`, `repeat.py`, `rotate.py`, `HalfSecond.ipynb`, `example/`).

---

## Starter Snapshot Results (`SIMULATED` · `seed=42` · 1,200 Questions)

> Denominator: **600 simulated calls × 2 questions = 1,200 fields**. Same synthetic assumptions generated train, dev, and test scores.

| Policy (1 × 500 ms mandatory) | Exact Match | Fixed (`+1`) | Harmed (`−1`) | Mean Extra ms |
|---|---:|---:|---:|---:|
| No replay | 38.25% | 0 | 0 | 0.0 |
| Random window | 47.83% | +119 | −4 | 500.0 |
| Least confident | 57.83% | +244 | −9 | 500.0 |
| Uncertain damaged digit | 62.00% | +295 | −10 | 500.0 |
| Largest loss | 64.83% | +325 | −6 | 500.0 |
| Loss × uncertainty | 65.08% | +330 | −8 | 500.0 |
| **Learned selector (forced)** | **65.67%** | **+338** | **−9** | **500.0** |
| Learned selector (optional, skip) | 65.83% | +338 | −7 | 365.4 |
| *Oracle (hindsight, with skip)* | *69.00%* | *—* | *—* | *—* |
| *Full original (3 windows)* | *75.75%* | *—* | *—* | *1,500.0* |

**Key honest takeaway:** Over 10 seeds (`42–51`), the learned selector leads the strongest average rule by only **~0.72 pp** on synthetic scores — making the simple rule a serious competitor and motivating the real-speech study.

### Real-World Failure & Cost Findings Built Right In
- **Inspectable `-1` regressions**: Call `#20` (`401 → 301`) demonstrates a slot replacement breaking an already-correct code.
- **Equal-codec RFC 7587 byte trap**: Raw 500 ms 16 kHz mono PCM16 costs **16,000 payload bytes** — **larger** than an entire 6-second Opus 16 kb/s turn (**12,000 bytes**). Crossover bitrate is **21.3 kb/s**. Always compare equal codecs, headers, and wall-clock latency (p50/p95 RTT + re-decode).

---

## Architecture Overview

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full details and diagrams.

```text
.
├── HalfSecond/                 # Original starter benchmark & notebook (preserved)
├── demo/                       # 4K UHD narrated demo video (.mp4) + captions (.srt, .vtt)
├── HalfSecond_Studio_Guide.pdf # Illustrated 10-page project & 8-scene interface guide
├── HalfSecond_Blueprint.pdf    # Original 11-page research blueprint
├── halfsecond-studio/
│   ├── backend/                # FastAPI, PyTorch Transformer, stats, DSP, transport, SQLite cache
│   ├── frontend/               # Zero-build ES modules + custom WebGL2 / GLSL ES 3.00 3D engine
│   ├── scripts/                # Leak audit, FSDD 6-fold, Wav2Vec2/Whisper probe, train, sealed eval
│   ├── tests/                  # 38 pytest tests + static/GLSL/CSS/security auditor
│   └── results/                # Verified dry-run JSON, LaTeX tables, HTML audit dossier
├── docs/                       # ARCHITECTURE.md, INTERVIEW_GUIDE.md, banner SVG
├── .github/workflows/ci.yml    # Python 3.11 & 3.12 CI (static, leak, pytest, CLI smoke)
├── MODEL_CARD.md               # Honest draft Model Card
├── DATA_CARD.md                # Three-dataset provenance & CC BY-SA 4.0 attribution
├── PROTOCOL.md                 # Pre-registered evaluation protocol
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml · CITATION.cff · LICENSE
```

---

## License & Attribution
- Code & Studio: [MIT License](LICENSE) — © 2026 Sumesh Chakkaravarthi Purushothaman. Third-party attributions: [NOTICE](NOTICE).
- External FSDD dataset (not bundled): [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) by Zohar Jackson & contributors.
- External pretrained models (not bundled): `facebook/wav2vec2-base-960h` (Meta) and `openai/whisper-base.en` (OpenAI).
