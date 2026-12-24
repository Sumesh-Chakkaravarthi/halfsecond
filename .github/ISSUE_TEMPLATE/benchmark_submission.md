---
name: Benchmark Baseline / Result Submission
about: Share a reproducible selector result under the locked HalfSecond protocol
labels: benchmark
---

## Evidence Level (required)
- [ ] `FSDD_PILOT` (6-fold speaker-disjoint, CC BY-SA 4.0)
- [ ] `NATURAL_DEV` (consented speakers, dev split only)
- [ ] `NATURAL_SEALED` (locked 10 test speakers, run once)
- [ ] `BILINGUAL_EXTENSION` (isolated cohort)

## Locked Provenance
- Split manifest SHA-256:
- Frozen recognizer & commit SHA:
- Selector config SHA-256:
- Equal-codec bytes/turn & p50/p95 added wall time:

## Paired Comparison vs Strongest Baseline
| Policy | Exact Match | 95% Bootstrap CI | Fixed / 1k Q | Harm / 1k Q | Replay Rate |
|---|---:|---|---:|---:|---:|
| Strongest simple rule | | | | | |
| Proposed selector | | | | | |

## Failed Replay Example
Include one anonymized case ID where replay regressed (`-1`) or failed.
