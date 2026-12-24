# HalfSecond — Interview & Evidence Walkthrough Guide

Maps the 5 hiring stages in `HalfSecond_Blueprint.pdf` (Page 2) directly to live Studio scenes, CLI commands, and honest evidence boundaries.

| Stage | Signal Emphasized | Where To Show It | What To Say Honestly |
|---|---|---|---|
| **Résumé Review** (`Greenhouse [1]`) | Plain-English method, population, outcome | `MODEL_CARD.md`, `README.md` | Wait for sealed natural-speech speakers before citing accuracy gains on a résumé. |
| **Recruiter Screen** (`NACE 2027 [2]`) | Problem solving, communication, crediting contributors | **01 Overview** (`#hero`) | Open with *"Send fifteen boxes to gate sixty"* — one broken number ruins an order even when WER looks low. Credit speakers and annotators. |
| **ML Interview** (`Quora [3]`) | Fixed-budget eval, experiments, failure analysis, trade-offs | **02 Replay Lab** (`#replay`), `Taxonomy` drawer, **04 Evaluation** (`#evaluation`) | Walk through Call #20 (`401 → 301`, **−1 harm**), show the 2,000-resample paired bootstrap CI, and explain why the ~0.72 pp toy margin motivates the real-speech study. |
| **Software Interview** (`Retell AI [4]`) | Working client buffer, timeout behavior, repeatable local setup | **05 Dispatch Demo** (`#dispatch`) + `./halfsecond-studio/start.sh` | Trigger `missing`, `late`, `duplicate`, `expired`, and `corrupted_original` faults; show the 1-request cap, TTL purge, and RFC 7587 raw PCM16 vs. Opus byte trap. |
| **Technical Depth** (`Aircall [5]`) | Benchmark design, annotation, latency, transfer | **03 Transformer** (`#architecture`), **08 Codec Lab** (`#codec`) | Walk through the frozen Wav2Vec2 → 2L×4H Transformer cutaway, live WAV QA + log-Mel check, Gilbert–Elliott PLC ribbons, and Wav2Vec2 → Whisper transfer matrix. |

## Rapid Live Demo Checklist (90 seconds)
1. `./halfsecond-studio/start.sh` → open `http://127.0.0.1:8000`
2. Press `1` → toggle **How many boxes?** ↔ **Which gate?** (watch 3D lens & beam swing)
3. Press `2` → filter **Model broke a correct code (−1)** → click a glowing 3D monolith (crimson beam + burst)
4. Press `5` → click **Request 500 ms Window**, then inject **Late arrival** or **Expired buffer**
5. Run `make verify` in terminal to prove static, GLSL, leak-guard, and 38+ backend tests pass cleanly.
