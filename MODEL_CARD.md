# HalfSecond — Model Card (DRAFT · SIMULATED BASELINE ONLY)

> **Evidence boundary**: All numbers currently populated in this card come from
> **synthetic scores** (`seed=42`, `600` calls × 2 questions).
> Do **not** cite these figures on a résumé as real-speech performance.

## Intended Use
Single-window (500 ms) source-audio acquisition selector for structured voice dispatch
(`boxes` quantity and `gate` identifier). Decides which 500 ms interval to fetch from
an opt-in, TTL-expiring local sender buffer — or skips replay / requests targeted
confirmation when expected gain `P(repair) − P(harm) ≤ τ`.

## Architecture
- **Name**: `QueryConditionedTemporalTransformer`
- **Frozen backbone**: `facebook/wav2vec2-base-960h (94.4M frozen, excluded from trainable count)`
- **Trainable parameters**: `379,204` (MLP control: `50,979`)
- **Transformer**: 2 layers × 4 heads, `d_model=128`, dropout `0.1`
- **Scoring grid**: 500 ms windows every 100 ms
- **Objective**: `CrossEntropyLoss averaged per question over 3 signed-gain classes`

## Starter Snapshot Metrics (SIMULATED)
| Policy | Exact Match | Fixed | Broken | Mean Extra ms |
|---|---:|---:|---:|---:|
| No replay | 38.25% | 0 | 0 | 0.0 |
| Loss × uncertainty | 65.08% | 330 | 8 | 500.0 |
| Learned selector (forced) | 65.67% | 338 | 9 | 500.0 |
| Learned selector (optional) | 65.83% | 338 | 7 | 365.4 |
| Oracle (upper bound) | 69.00% | — | — | — |

## Known Limitations & Shortcuts To Remove
1. Starter uses known digit boundaries and fixed field order. Natural speech must randomize order and hide boundaries.
2. Zeroed packet-loss bursts omit Opus PLC concealment and network timing.
3. No real human speaker test has been sealed or evaluated yet.
4. Keep identity keys and unconsented raw audio out of Git.
