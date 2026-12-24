# HalfSecond Studio — Architecture Deep Dive

## End-to-End System Topology

```mermaid
flowchart LR
  subgraph Client["Zero-Build Browser Frontend (WebGL2 + GLSL ES 3.00)"]
    UI["8 Interactive Views + Drawers<br/>Overview · Replay · Transformer · Eval · Dispatch · Plan · Research · Codec"]
    GL["Custom WebGL2 Renderer<br/>PBR · Bloom · GPU Picking · 1,400+ Particles"]
    PTT["Web Audio API Client<br/>Opt-in Float32 Buffer + TTL + Clear"]
    UI <--> GL
    UI <--> PTT
  end

  subgraph API["FastAPI Backend (127.0.0.1:8000)"]
    Core["core_engine.py<br/>Signed-Gain Evaluator & Feature Isolation"]
    ML["neural_selector.py<br/>PyTorch 2L×4H Temporal Transformer + Temp Scaling"]
    Stats["statistics_lab.py<br/>2,000-Resample Bootstrap + Exact Sign-Flip Test"]
    Trans["transport_sim.py<br/>RFC 7587 Bytes · RTT MC · 1-Req Turn Manager"]
    QA["waveform_features.py<br/>In-Memory WAV QA · VAD · Log-Mel"]
    Cache["decode_cache.py<br/>SQLite Cache (source × impairment × rev)"]
    Track["experiment_tracker.py<br/>SHA-256 Grid Ledger"]
  end

  subgraph Offline["Reproducible CLI & Offline Research Pipeline"]
    FSDD["scripts/run_fsdd_benchmark.py<br/>6-Fold Speaker Rotation (CC BY-SA 4.0)"]
    Probe["scripts/run_wav2vec2_probe.py<br/>Wav2Vec2-Base-960h / Whisper Sweeps"]
    Train["scripts/train_selector.py<br/>AdamW + Cosine + T-Scaling"]
    Seal["scripts/evaluate_sealed.py<br/>SHA-256 Locked One-Shot Eval"]
    Leak["scripts/verify_no_leak.py<br/>Adversarial Bit-Identity Audit"]
  end

  UI -->|REST JSON / WAV| API
  Offline --> Cache
  Offline --> Core
  Offline --> ML
```

## Key Engineering Decisions
1. **Strict Observer/Hidden Separation (`Observed` vs `Hidden`)**: Selector functions accept only `Observed(probs, lost, center)`. Ground truth and clean sender predictions live exclusively inside `Hidden(reference, original_pred)` for offline label generation.
2. **Real PyTorch Architecture (`QueryConditionedTemporalTransformer`)**:
   - Frozen `facebook/wav2vec2-base-960h` acoustic features (768-D) + uncertainty/loss flags (6-D) → 774-D frame inputs (compact 24-D synthetic frames for instant CPU inspection).
   - Broadcast 32-D query-type embedding (`boxes` vs `gate`) → Linear projection to 128-D + sinusoidal positional encoding → 2-layer × 4-head Pre-LN Transformer (`dropout=0.1`).
   - Mean-pool over 500 ms candidate windows every 100 ms → 3-class signed-gain head `[P(harm), P(0), P(repair)]` ranked by `P(repair) − P(harm)` with dev-tuned threshold `τ`.
3. **Zero-Build Custom WebGL2 Engine**:
   - 11+ hand-crafted GLSL ES 3.00 shaders (`backdrop`, `pbr` Cook-Torrance GGX, `glassLens`, `waveformRibbon`, `instancedBar`, `particles`, `arcBeam`, `holoLine`, `billboard`, `pick`, `bloomExtract`, `gaussianBlur`, `composite` ACES Filmic).
   - Offscreen GPU color-ID raycast FBO for zero-latency 3D clicking on hero word monoliths and Replay Lab digit pillars.
   - Aspect-aware `CameraRig` auto-framing so scenes stay centered and unclipped from 1000 px laptops through 4K ultrawide displays.
4. **Equal-Codec RFC 7587 Accounting Trap**:
   - Raw 500 ms 16 kHz mono PCM16 costs **16,000 payload bytes** — larger than an entire 6-second Opus 16 kb/s compressed turn (**12,000 bytes**)! Crossover bitrate is **21.3 kb/s**.
   - `transport_sim.py` accounts for RTP (12 B) + UDP (8 B) + IP (20/40 B) + SRTP (10 B) + request/response headers + in-band FEC overhead.
5. **SciPy/NumPy ABI Resilience**:
   - Clean pure-NumPy DSP + stdlib `wave` PCM16 I/O + deterministic pure-NumPy `ExtraTreesRegressor` and `ExtraTreesClassifier` fallbacks prevent ABI crashes across Python 3.11/3.12 + NumPy 1.x/2.x environments while preserving optional `scikit-learn`/`scipy` parity.
