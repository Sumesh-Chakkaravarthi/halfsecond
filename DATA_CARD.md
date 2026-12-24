# HalfSecond — Data Card

HalfSecond separates **three distinct datasets** corresponding to **three distinct claims**. Never pool their metrics together.

| Dataset | Status | Size / Spec | Split Strategy | License / Governance |
|---|---|---|---|---|
| **Starter Synthetic Scores** (`HalfSecond/example/cases.npz`) | Bundled | 600 calls × 2 questions (`seed=42`) + 10 seeds (`42–51`) | Fixed train/dev/test generated from identical toy assumptions | MIT (code & snapshot) |
| **FSDD Controlled Pilot** (`Jakobovski/free-spoken-digit-dataset`) | External (`--download`) | 3,000 recordings · 6 speakers × 10 digits × 50 · 8 kHz mono WAV | 6-fold speaker-disjoint rotation (`2 ASR / 2 policy / 1 dev / 1 test`) | **CC BY-SA 4.0** (attribution + share-alike; external to Git) |
| **Natural-Speech Dispatch** (Planned Weeks 2–7) | Collection template ready | Target: 40 consenting adults × 20 fictional utterances · 16 kHz mono PCM16 | **24 train / 6 dev / 10 sealed test** speakers locked via SHA-256 *before* recording | Separate consent for participation, training, and public redistribution |
| **Tamil–English Extension** (Optional post-English cohort) | Isolated parser ready | Small bilingual cohort | Scored separately with multilingual ASR | No accent-generalization claims from a handful of voices |

## Known Limitations
1. Starter synthetic scores intentionally encode a link between packet loss and recoverability; **do not** cite them as real-speech evidence.
2. In FSDD, multiple sampled calls reuse a speaker's 500 recordings; treat them as repeated measurements, never as independent people.
3. Natural-speech splits must keep phrasing families disjoint and keep every corruption variant of a source waveform inside the same partition.
4. Second-annotator audit covers at least 20% of clips plus all disputed examples; the spoken value wins over misread scripts.
