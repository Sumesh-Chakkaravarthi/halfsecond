# HalfSecond — Pre-Registered One-Page Research Protocol

> Commit this protocol with a SHA-256 hash of your speaker-disjoint split manifest
> **before** training any selector on natural speech or touching sealed test speakers.

## 1. Research Question
For a single degraded spoken utterance and two independent structured queries
(`boxes` quantity and `gate` identifier), can a small query-conditioned model
predict the **signed change** in exact field accuracy (`+1` repair, `0` unchanged,
`−1` regression) for each candidate 500 ms source-audio window — and abstain
when another listen would reduce expected accuracy?

## 2. Primary Metric & Fairness Constraints
- **Primary metric**: Exact match of the requested field (including leading zeros).
- **Signed label**: `gain(w, q) = 1[F(z[w], q) = y] − 1[F(z, q) = y]`.
- **Mandatory comparison**: One 500 ms request per question across all policies.
- **Optional comparison**: Equal-byte and equal-coverage policies with skip threshold `τ` tuned strictly on development data (`exact_match − λ · replay_rate`).
- **Identical inputs**: Every competing selector receives the exact same degraded audio, query, timestamps, loss flags, candidate windows, and frozen recognizer.

## 3. Data Splits & Leak Guards
- **FSDD Pilot** (isolated digits, CC BY-SA 4.0): 6-fold 2/2/1/1 speaker rotation. Repeated measurements within a speaker never count as independent people.
- **Natural Speech** (16 kHz mono PCM16): 40 consenting adults × 20 fictional utterances = 800 clips; **24 train / 6 dev / 10 sealed test** speakers assigned *before* recording; distinct phrasing families across splits; second annotator audits ≥ 20% + all disputes.
- **Sealed test rule**: Lock commit hash before running test speakers once.
- **Automated leak test**: Replacing hidden answers (`y`, clean original audio) must produce bit-identical selector inputs.

## 4. Baselines & Ablations
- Reference bounds: `No replay`, `Random`, `Full original (3 windows)`, `Oracle (with skip)`.
- Strongest simple rule: estimated field overlap × loss fraction × token uncertainty (with declared fallback).
- Ablations: `−query embedding`, `−loss mask`, `−temporal context`, `−acoustic confidence`, `shuffled questions`, `localization only`, `PooledMLPControl`.
- Cross-recognizer transfer (Week 7): `Whisper Base EN` separating zero-shot transfer from refitted policy.

## 5. Uncertainty & Success Criteria
- Aggregate within speakers, then across speakers; draw **2,000 paired cluster bootstrap resamples** retaining both questions and every policy variant.
- Report exact match, fixes & regressions per 1,000 questions, replay rate, equal-codec payload + protocol bytes (RFC 7587), p50/p95 added wall time, and whole-transcript WER.
- **Proposed goal**: ≥ +2.0 pp over strongest baseline, 95% CI > 0, no increase in −1 harms at comparable byte cost. If the CI crosses zero, report **inconclusive**.
