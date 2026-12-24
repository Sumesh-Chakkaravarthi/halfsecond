# HalfSecond — Pre-Registered Research Protocol

> Commit this protocol alongside the SHA-256 digest of your speaker-disjoint split
> manifest **before** training any selector on natural speech or touching sealed test speakers.

## 1. Research Question
Given a single degraded utterance and two independent downstream questions (`boxes` quantity and `gate` identifier), can a small query-conditioned model predict the **signed change** in exact field accuracy for every candidate 500 ms source-audio window:

$$\mathrm{gain}(w, q) = \mathbf{1}[F(z[w], q) = y] - \mathbf{1}[F(z, q) = y] \in \{-1, 0, +1\}$$

and recognize when another listen would reduce expected accuracy (abstain / request targeted confirmation)?

## 2. Fairness & Evaluation Contract
- **Primary metric**: Exact match of the requested field (including leading zeros).
- **Mandatory comparison**: Exactly one 500 ms window request per question across all policies.
- **Optional comparison**: Matched average bytes and coverage, threshold $\tau$ tuned strictly on dev (`exact_match − λ · replay_rate`).
- **Identical inputs**: Every competing selector sees the exact same degraded audio, query, timestamps, loss flags, candidate windows, and frozen recognizer.
- **Success goal (proposed)**: $\ge +2.0$ pp over the strongest prespecified baseline, paired 95% CI strictly $> 0$, and no rise in $-1$ harmful regressions at comparable byte cost. If the CI crosses zero, report **inconclusive**.

## 3. Data Splits & Adversarial Leak Guards
- Run `make leak` before every release: swapping hidden answers `y` or clean original audio must yield **bit-identical** selector inputs.
- Lock the 24/6/10 speaker-disjoint split manifest with SHA-256 and run `scripts/evaluate_sealed.py --manifest ... --expected-sha256 ...` once.

## 4. Reference Points & Required Ablations
- Bounds: `No replay`, `Random`, `Full original (3 windows)`, `Oracle (with skip)`.
- Strongest simple rule: `estimated_field_overlap × loss_fraction × recognition_uncertainty` (plus largest loss, minimum confidence, and field-aware tree baseline).
- Ablations: `−query embedding`, `−loss mask`, `−temporal context`, `−acoustic confidence`, `shuffled questions`, `localization only`, `PooledMLPControl`.
- Cross-recognizer transfer: `openai/whisper-base.en` explicitly separating zero-shot transfer vs. refitted policy.

## 5. Cost & Latency Reporting
- Equal-codec RFC 7587 byte accounting (initial stream + RTP/UDP/IP/SRTP headers + request/response bytes + FEC).
- Report p50/p95 added wall time (selector + RTT + retries + full contextual re-decode) separately from the 500 ms audio window duration.
