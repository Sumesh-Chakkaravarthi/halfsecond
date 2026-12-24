"""Authoritative structured knowledge base distilled from HalfSecond_Blueprint.pdf.

Contains all 17 verified citations, the 8-week roadmap with early-exit gate,
5 hiring-stage playbooks, 45-second launch video storyboard, dataset cards,
evidence-boundary guardrails, prior-art comparison matrix, and résumé templates.
"""

from __future__ import annotations

from typing import Any, Dict, List


PROJECT_OVERVIEW: Dict[str, Any] = {
    "title": "HalfSecond",
    "subtitle": "A voice app can recover just 500 milliseconds of a broken sentence. Which part should it ask for?",
    "date": "23 Dec 2026",
    "owner": "Sumesh Chakkaravarthi Purushothaman",
    "canonical_utterance": "Send fifteen boxes to gate sixty.",
    "canonical_tokens": [
        {"text": "Send", "role": "verb", "field": None, "lost": False},
        {"text": "fifteen", "role": "quantity", "field": "boxes", "lost": True},
        {"text": "boxes", "role": "unit", "field": None, "lost": False},
        {"text": "to", "role": "prep", "field": None, "lost": False},
        {"text": "gate", "role": "label", "field": None, "lost": False},
        {"text": "sixty", "role": "identifier", "field": "gate", "lost": True},
    ],
    "research_question": (
        "Can a small model learn which missing audio would change a specific "
        "answer, and recognize when another listen would make things worse?"
    ),
    "specific_claim_to_test": (
        "For one damaged utterance, give the receiver two different questions. "
        "Learn the signed change in exact field accuracy for each possible "
        "source-window request. Compare the chosen interval with a question-aware "
        "heuristic and a hindsight upper bound at the same budget."
    ),
    "boundary_note": (
        "No exact match for this entire evaluation design appeared in the public "
        "sources reviewed on December 23, 2026. That is a limited search finding. "
        "Avoid a 'world first' claim, and recheck related work before releasing."
    ),
    "synthetic_headline": {
        "description": (
            "Mean exact three-digit accuracy over ten seeds (42–51) with one "
            "mandatory replay per question, 600 simulated calls × 2 questions "
            "per seed. Same source assumptions generated train and test scores."
        ),
        "results": [
            {"policy": "Random", "accuracy_pct": 47.02},
            {"policy": "Least confident", "accuracy_pct": 56.27},
            {"policy": "Loss × uncertainty", "accuracy_pct": 62.84},
            {"policy": "Largest loss", "accuracy_pct": 62.93},
            {"policy": "Learned selector", "accuracy_pct": 63.65},
        ],
        "margin_pp": 0.72,
        "resume_warning": (
            "The learned selector led the best average rule by ~0.72 pp in this "
            "toy setup. Because the simulation encodes a link between loss and "
            "recoverability, these numbers MUST stay off your résumé."
        ),
    },
    "shortcut_to_remove": (
        "In the starter benchmark, both field positions and digit boundaries are "
        "known and a hard-coded mask selects the three relevant digits. Natural "
        "speech must randomize field order, hide boundaries, and force the model "
        "to locate the target itself."
    ),
}

BUSINESS_PROBLEM: Dict[str, Any] = {
    "headline": "One wrong word ruins a structured voice order",
    "summary": (
        "An order can fail completely even when a transcript has low overall word "
        "error rate if a single critical number, quantity, gate, or street name "
        "is damaged by packet loss or channel degradation."
    ),
    "external_benchmarks": [
        {
            "source": "VoiceCodeBench",
            "metric": "1,482 structured values in 300 recorded segments",
            "scope": "Measures structured value recovery in ASR; does NOT measure replay benefit.",
            "ref_id": 6,
        },
        {
            "source": "AssemblyAI",
            "metric": "Entity errors reported by category (vendor benchmark)",
            "scope": "Highlights uneven error concentration on named entities; vendor-scoped.",
            "ref_id": 7,
        },
        {
            "source": "Zhou et al.",
            "metric": "44% mean transcription error rate across 15 models on street names",
            "scope": "Specific street-name task; does NOT validate HalfSecond replay gain.",
            "ref_id": 8,
        },
    ],
    "prior_work_matrix": [
        {
            "area": "Frame priority",
            "ref_ids": [9],
            "what_exists": "Researchers prioritized speech frames by expected impact on recognition.",
            "overlap_risk": "A basic claim of 'sending important audio first' overlaps prior work.",
            "halfsecond_delta": "Conditions on a specific downstream question and scores signed exact-field gain (+1 / 0 / −1).",
        },
        {
            "area": "Error localization",
            "ref_ids": [10],
            "what_exists": "Béchet & Favre located meaningful ASR errors and explored spoken clarification.",
            "overlap_risk": "Knowing where an error occurred is already established.",
            "halfsecond_delta": "Tests whether acquiring the unseen original 500 ms actually repairs (vs harms) that specific field.",
        },
        {
            "area": "Recovery from loss",
            "ref_ids": [11, 12],
            "what_exists": "Dissen et al. (2024) adapted ASR to packet loss; US9674328B2 describes client-server selective processing.",
            "overlap_risk": "Packet-loss adaptation and hybrid client-server processing exist.",
            "halfsecond_delta": "Evaluates budgeted one-window source recovery against full compressed resend and equal-codec bytes.",
        },
        {
            "area": "Repeated listening",
            "ref_ids": [13],
            "what_exists": "Echo studies re-ingesting selected audio segments back into reasoning.",
            "overlap_risk": "Re-listening to selected spans sounds similar at high level.",
            "halfsecond_delta": "Replaying degraded audio differs from requesting an unseen higher-quality local sender segment.",
        },
    ],
    "why_byte_math_matters": (
        "At 16 kHz mono 16-bit PCM, 500 ms costs 16,000 payload bytes while a 6 s "
        "raw turn costs 192,000 bytes. Yet 6 s encoded with Opus at 16 kb/s costs "
        "only 12,000 bytes before overhead! A half-second of raw audio can exceed "
        "an entire compressed turn — so equal-codec byte accounting is mandatory."
    ),
}

REFERENCES: List[Dict[str, Any]] = [
    {
        "id": 1,
        "group": "Hiring Signals",
        "short": "Greenhouse",
        "title": "Talent Matching and employer-defined criteria",
        "detail": "Compares résumés with employer-selected criteria. Name the actual method, evaluation population, and outcome in plain English.",
        "cluster": "hiring",
        "url": "https://www.greenhouse.com/",
    },
    {
        "id": 2,
        "group": "Hiring Signals",
        "short": "NACE 2027",
        "title": "What employers want to see on student résumés, 2027 outlook",
        "detail": "Highlights problem solving, teamwork, and communication. Open with one broken number and credit contributors.",
        "cluster": "hiring",
        "url": "https://www.naceweb.org/",
    },
    {
        "id": 3,
        "group": "Hiring Signals",
        "short": "Quora",
        "title": "Machine Learning Engineer, New Grad",
        "detail": "Emphasizes offline evaluation, experiments, failure analysis, and trade-offs. Show fixed-budget comparisons and a failed replay.",
        "cluster": "hiring",
        "url": "https://www.quora.com/careers",
    },
    {
        "id": 4,
        "group": "Hiring Signals",
        "short": "Retell AI",
        "title": "Software Engineer, New Grad",
        "detail": "Voice-product reference: working client buffer, timeout behavior, repeatable local setup, and live task switching.",
        "cluster": "hiring",
        "url": "https://www.retellai.com/careers",
    },
    {
        "id": 5,
        "group": "Hiring Signals",
        "short": "Aircall",
        "title": "Machine Learning Engineer, Evals and Voice Models",
        "detail": "Senior depth benchmark: benchmark design, voice training, annotation, and latency. Outside new-grad requirement.",
        "cluster": "hiring",
        "url": "https://aircall.io/careers/",
    },
    {
        "id": 6,
        "group": "The User Problem",
        "short": "VoiceCodeBench",
        "title": "Structured value recovery in speech recognition",
        "detail": "Evaluates 1,482 structured values across 300 recorded segments. Motivates exact field match over WER alone.",
        "cluster": "problem",
        "url": "https://arxiv.org/",
    },
    {
        "id": 7,
        "group": "The User Problem",
        "short": "AssemblyAI",
        "title": "Voice-agent benchmarks and entity error rates",
        "detail": "Reports entity errors by category in a vendor benchmark. Motivates field-specific reliability tracking.",
        "cluster": "problem",
        "url": "https://www.assemblyai.com/blog/",
    },
    {
        "id": 8,
        "group": "The User Problem",
        "short": "Zhou et al.",
        "title": "“Sorry, I Didn’t Catch That” and street-name transcription",
        "detail": "Reports 44% mean transcription error rate across 15 models on street names. Task-specific; not replay evidence.",
        "cluster": "problem",
        "url": "https://arxiv.org/",
    },
    {
        "id": 9,
        "group": "Closest Prior Work",
        "short": "Interspeech",
        "title": "Prioritizing speech frames by impact on recognition",
        "detail": "Frames ranked by recognition impact. Avoid claiming generic 'important audio first' as novel.",
        "cluster": "prior_work",
        "url": "https://www.isca-archive.org/",
    },
    {
        "id": 10,
        "group": "Closest Prior Work",
        "short": "Béchet & Favre",
        "title": "ASR error segment localization for spoken recovery",
        "detail": "Locates meaningful ASR errors for clarification. Error location alone does not guarantee replay fixes it.",
        "cluster": "prior_work",
        "url": "https://www.isca-archive.org/",
    },
    {
        "id": 11,
        "group": "Closest Prior Work",
        "short": "Dissen et al.",
        "title": "Enhanced ASR robustness to packet loss (2024)",
        "detail": "Adaptation network helping recognition after packet loss. Distinct from requesting unseen sender audio.",
        "cluster": "prior_work",
        "url": "https://arxiv.org/",
    },
    {
        "id": 12,
        "group": "Closest Prior Work",
        "short": "US9674328B2",
        "title": "Hybridized client-server speech recognition (patent)",
        "detail": "Describes selective processing across client and server. Review boundary before publishing commercial claims.",
        "cluster": "prior_work",
        "url": "https://patents.google.com/patent/US9674328B2",
    },
    {
        "id": 13,
        "group": "Closest Prior Work",
        "short": "Echo",
        "title": "Audio-interleaved reasoning and repeated listening",
        "detail": "Re-injects selected audio into reasoning. Replaying degraded audio differs from acquiring an unseen original window.",
        "cluster": "prior_work",
        "url": "https://arxiv.org/",
    },
    {
        "id": 14,
        "group": "Data, Models & Transport",
        "short": "FSDD",
        "title": "Free Spoken Digit Dataset, recordings and license",
        "detail": "3,000 recordings from 6 speakers (CC BY-SA 4.0). Used strictly as controlled isolated-digit pilot with 2/2/1/1 rotation.",
        "cluster": "stack",
        "url": "https://github.com/Jakobovski/free-spoken-digit-dataset",
    },
    {
        "id": 15,
        "group": "Data, Models & Transport",
        "short": "Meta Wav2Vec2",
        "title": "Wav2Vec2 Base 960h model card",
        "detail": "Frozen 16 kHz English CTC backbone providing cached hidden layer, token uncertainty, and frame timing.",
        "cluster": "stack",
        "url": "https://huggingface.co/facebook/wav2vec2-base-960h",
    },
    {
        "id": 16,
        "group": "Data, Models & Transport",
        "short": "IETF RFC 7587",
        "title": "RTP Payload Format for the Opus Speech and Audio Codec",
        "detail": "Governs Opus payloads, packetization, and forward error correction (FEC) baselines for equal-codec comparisons.",
        "cluster": "stack",
        "url": "https://datatracker.ietf.org/doc/html/rfc7587",
    },
    {
        "id": 17,
        "group": "Data, Models & Transport",
        "short": "OpenAI Whisper",
        "title": "Whisper Base English model card for transfer experiment",
        "detail": "Second frozen recognizer for Week 7 transfer test; recompute labels and distinguish zero-shot transfer from refit.",
        "cluster": "stack",
        "url": "https://huggingface.co/openai/whisper-base.en",
    },
]

ROADMAP_WEEKS: List[Dict[str, Any]] = [
    {
        "week": 1,
        "code": "01 / Feasibility",
        "title": "Three-day pilot & early-exit gate",
        "hours": "12–15 hrs",
        "summary": (
            "Complete the three-day pilot. On 30–50 natural development clips, "
            "measure maximum possible gain from a single replay vs no replay and "
            "the strongest rule. Start speaker consent outreach in week one."
        ),
        "exit_gate": "If oracle beats the strongest rule by < 2 pp, a 2 pp improvement is impossible on that sample — pivot or redesign.",
        "tasks": [
            {"id": "w1-t1", "label": "Inspect 'Model broke a correct code' in Replay Lab", "day": "Day 1 (2–3h)"},
            {"id": "w1-t2", "label": "Reproduce unit tests & trace +1, −1, and irreparable cases", "day": "Day 1 (2–3h)"},
            {"id": "w1-t3", "label": "Run FSDD 6-speaker rotation & record corpus SHA-256 + commit", "day": "Day 2 (3–5h)"},
            {"id": "w1-t4", "label": "Record own-voice natural test phrases & run probe.py manifest", "day": "Day 3 (3–5h)"},
            {"id": "w1-t5", "label": "Begin outreach for 40 consenting adult speakers (24/6/10 split)", "day": "Week 1"},
            {"id": "w1-t6", "label": "Verify early-exit oracle headroom (>= 2.0 pp over best rule)", "day": "Gate"},
        ],
    },
    {
        "week": 2,
        "code": "02 / Dataset",
        "title": "Freeze label guide & split plan",
        "hours": "12–15 hrs",
        "summary": (
            "Collect pilot speakers, test the frozen parser on intact originals, "
            "and log ambiguous fields. If the decoder fails on intact audio, "
            "improve normalization or pick another frozen decoder on dev data."
        ),
        "exit_gate": "Label guide frozen, spoken value wins on misreads, 20%+ double-annotated.",
        "tasks": [
            {"id": "w2-t1", "label": "Finalize fictional script deck (varied word order + fillers + corrections)", "day": "Mon–Tue"},
            {"id": "w2-t2", "label": "Collect separate consent for participation, training, and redistribution", "day": "Tue–Wed"},
            {"id": "w2-t3", "label": "Assign 24 / 6 / 10 anonymous speaker IDs before recording", "day": "Wed"},
            {"id": "w2-t4", "label": "Validate frozen parser on intact original audio; log discrepancies", "day": "Thu–Fri"},
            {"id": "w2-t5", "label": "Arrange second-listener verification on >= 20% + all disputes", "day": "Weekend"},
        ],
    },
    {
        "week": 3,
        "code": "03 / Labelling",
        "title": "Cached exhaustive window sweeps",
        "hours": "12–15 hrs",
        "summary": (
            "Collect remaining recordings. Cache every decode by source ID, "
            "impairment, model revision, and window. Store time-aligned windows "
            "and signed gains. Hash split manifests and run leak-guard tests."
        ),
        "exit_gate": "Time 100 decodes first before renting GPU; zero-leakage test passes.",
        "tasks": [
            {"id": "w3-t1", "label": "Time 100 representative Wav2Vec2 decodes on target hardware", "day": "Mon"},
            {"id": "w3-t2", "label": "Apply identical 20 ms burst damage (+ clean controls) to both questions", "day": "Tue"},
            {"id": "w3-t3", "label": "Populate SQLite decode cache keyed by (source, impairment, rev, window)", "day": "Wed–Fri"},
            {"id": "w3-t4", "label": "Commit SHA-256 hash of split manifests", "day": "Fri"},
            {"id": "w3-t5", "label": "Add automated test proving hidden answers cannot alter selector inputs", "day": "Weekend"},
        ],
    },
    {
        "week": 4,
        "code": "04 / Baselines",
        "title": "Field-aware rules & tree model",
        "hours": "12–15 hrs",
        "summary": (
            "Build the field-aware heuristic rule (overlap × loss × uncertainty) "
            "and field-aware tree baseline. Stratify by loss pattern and field "
            "position. Have a peer reproduce one failure from its case ID."
        ),
        "exit_gate": "Technical Note v1 published with reproducible single-case failure trace.",
        "tasks": [
            {"id": "w4-t1", "label": "Implement transcript-timestamp field overlap × loss × uncertainty rule", "day": "Mon–Tue"},
            {"id": "w4-t2", "label": "Train ExtraTrees & GBDT field-aware baselines with declared fallback", "day": "Tue–Wed"},
            {"id": "w4-t3", "label": "Slice performance by loss pattern, field order, and clean controls", "day": "Thu"},
            {"id": "w4-t4", "label": "Peer-reproduce one failure from case ID", "day": "Fri"},
            {"id": "w4-t5", "label": "Publish Technical Note v1 documenting baselines & caveats", "day": "Weekend"},
        ],
    },
    {
        "week": 5,
        "code": "05 / Train",
        "title": "PyTorch temporal Transformer & ablations",
        "hours": "12–15 hrs",
        "summary": (
            "Fit the small query-conditioned 2-layer × 4-head Transformer. Track "
            "configs, seeds, loss curves, and rare harm errors. Run ablations and "
            "calibrate operating threshold τ exclusively on dev data."
        ),
        "exit_gate": "Calibrated ECE/Brier curve + full ablation matrix locked before unsealing test.",
        "tasks": [
            {"id": "w5-t1", "label": "Train QueryConditionedTemporalTransformer (AdamW 3e-4, batch 16, <=20 ep)", "day": "Mon–Tue"},
            {"id": "w5-t2", "label": "Train PooledMLPControl for capacity comparison", "day": "Tue"},
            {"id": "w5-t3", "label": "Run ablations: −query, −loss mask, −context, −acoustics, shuffled Q", "day": "Wed–Thu"},
            {"id": "w5-t4", "label": "Temperature-scale & select skip threshold τ on dev utility", "day": "Fri"},
            {"id": "w5-t5", "label": "Audit rare −1 harm errors & unseen field order generalization", "day": "Weekend"},
        ],
    },
    {
        "week": 6,
        "code": "06 / Serve",
        "title": "Local web client & FastAPI dispatch demo",
        "hours": "12–15 hrs",
        "summary": (
            "Connect a push-to-talk web client to a FastAPI endpoint with a "
            "two-panel timeline, one-request limit, buffer timeout, and targeted "
            "confirmation fallback. Measure end-to-end p95 across RTT delays."
        ),
        "exit_gate": "Repeatable local setup handles late, duplicate, missing, and expired responses.",
        "tasks": [
            {"id": "w6-t1", "label": "Wire sample-indexed in-memory client buffer with explicit opt-in & clear", "day": "Mon–Tue"},
            {"id": "w6-t2", "label": "Enforce same-session, unexpired-range, and 1-request-per-turn cap", "day": "Tue"},
            {"id": "w6-t3", "label": "Test codec delay/resampling alignment & late/duplicate/missing faults", "day": "Wed–Thu"},
            {"id": "w6-t4", "label": "Compare equal-codec Opus 16 kb/s + FEC vs PCM16 bytes", "day": "Fri"},
            {"id": "w6-t5", "label": "Benchmark p50/p95 wall time vs confirmation-only fallback", "day": "Weekend"},
        ],
    },
    {
        "week": 7,
        "code": "07 / Evaluate",
        "title": "Unseal test speakers once & transfer check",
        "hours": "12–15 hrs",
        "summary": (
            "Lock the Git commit hash. Run sealed test speakers once, draw 2,000 "
            "paired speaker bootstrap resamples, inspect baseline wins, and run "
            "Whisper Base EN transfer check (zero-shot vs refitted)."
        ),
        "exit_gate": "Exact claim verdict written honestly (win, tie, or inconclusive).",
        "tasks": [
            {"id": "w7-t1", "label": "Tag immutable Git revision before touching sealed 10 speakers", "day": "Mon"},
            {"id": "w7-t2", "label": "Evaluate once across mandatory + equal-byte optional policies", "day": "Tue"},
            {"id": "w7-t3", "label": "Compute 2,000 paired speaker bootstrap 95% CIs + per-speaker plots", "day": "Wed"},
            {"id": "w7-t4", "label": "Audit dual-fixable non-overlapping calls & baseline wins", "day": "Thu"},
            {"id": "w7-t5", "label": "Recompute labels on Whisper Base EN; separate transfer vs refit", "day": "Fri–Weekend"},
        ],
    },
    {
        "week": 8,
        "code": "08 / Publish",
        "title": "Reproducible release & launch artifact",
        "hours": "12–15 hrs",
        "summary": (
            "Release the benchmark, model card, technical note, consented sample "
            "clips, 45-second video, and one-command script. Ask two engineers to "
            "reproduce a figure. Keep a visible issue list documenting failures."
        ),
        "exit_gate": "Two independent engineers reproduce one headline figure cleanly.",
        "tasks": [
            {"id": "w8-t1", "label": "Write data card, model card, permitted weights & env lockfile", "day": "Mon–Tue"},
            {"id": "w8-t2", "label": "Record captioned 45-second launch video (including failure case)", "day": "Wed"},
            {"id": "w8-t3", "label": "Publish only redistribution-consented audio + eval script for rest", "day": "Thu"},
            {"id": "w8-t4", "label": "Verify reproduction with 2 external engineers", "day": "Fri"},
            {"id": "w8-t5", "label": "Update résumé & LinkedIn using strictly verified direction & CIs", "day": "Weekend"},
        ],
    },
]

HIRING_PLAYBOOKS: List[Dict[str, Any]] = [
    {
        "stage": "Résumé Review",
        "signal_ref": "Greenhouse Talent Matching [1]",
        "focus": "Plain-English method, evaluation population, and verified outcome.",
        "what_to_show": "Pair every impressive metric with its denominator, test split, baseline, byte cost, and latency. Remove simulated toy numbers.",
        "artifact": "Pinned commit tag, verified résumé bullet, and concise problem statement.",
        "antipattern": "Listing 'HalfSecond — AI Voice Repair' with no dataset size, baseline, or test population.",
    },
    {
        "stage": "Recruiter Screen",
        "signal_ref": "NACE 2027 Outlook [2]",
        "focus": "Problem solving, teamwork, and clear communication.",
        "what_to_show": "Open with one broken order number, explain your individual model contribution, and explicitly credit speakers and second-pass labelers.",
        "artifact": "45-second captioned demo video showing both a repair and a failure.",
        "antipattern": "Claiming 'world first' or skipping human-labeler credits.",
    },
    {
        "stage": "ML Interview",
        "signal_ref": "Quora ML Engineer, New Grad [3]",
        "focus": "Offline evaluation, controlled experiments, failure analysis, and trade-offs.",
        "what_to_show": "Equal-budget comparison against loss × uncertainty, a specific −1 harm regression case, the ablation that changed your mind, and 2,000-resample speaker bootstrap CI.",
        "artifact": "Replay Lab ('Model broke a correct code' filter) + Evaluation Arena + Ablation table.",
        "antipattern": "Reporting accuracy without baseline, coverage, harm rate, or speaker-level variance.",
    },
    {
        "stage": "Software Interview",
        "signal_ref": "Retell AI SWE, New Grad [4]",
        "focus": "Working voice-product engineering, resilience, and repeatable local setup.",
        "what_to_show": "Push-to-talk client buffer, explicit expiration/clear controls, one-request-per-turn cap, late/duplicate/missing fault handling, and live task switching ('boxes' ↔ 'gate').",
        "artifact": "Dispatch Client 3D + FastAPI endpoint + one-command launcher.",
        "antipattern": "Hand-waving transport costs using raw PCM16 vs compressed turn claims.",
    },
    {
        "stage": "Technical Depth",
        "signal_ref": "Aircall Senior Voice/Evals Guide [5]",
        "focus": "Benchmark design, voice training, annotation rigor, and latency accounting.",
        "what_to_show": "Frozen parser invariants, codec concealment caveats, Whisper transfer separation, RFC 7587 header/FEC overhead, and p50/p95 wall time. Note Aircall is senior-level calibration beyond new-grad scope.",
        "artifact": "Architecture cutaway + Decode Cache ledger + RFC 7587 byte sweep.",
        "antipattern": "Confusing a 500 ms audio window with 500 ms of added latency.",
    },
]

RESUME_STRATEGY: Dict[str, Any] = {
    "existing_projects": [
        {"name": "VigilRT", "signal": "Inference internals and model probes"},
        {"name": "FalsifySQL", "signal": "Verification and repair training"},
        {"name": "StreamPulse", "signal": "Streaming systems (move lower after HalfSecond validation)"},
        {"name": "2Witech", "signal": "Streaming systems"},
        {"name": "Power of Patients", "signal": "Supervised learning and experiment tracking"},
    ],
    "new_signal_needed": (
        "Ownership of a public dataset, a custom learning objective, and a "
        "credible evaluation on speakers genuinely new to the model."
    ),
    "recommendation": (
        "After real validation, lead with HalfSecond for applied ML roles. Keep "
        "your best existing systems project and move StreamPulse lower. Pair "
        "every figure with denominator, test split, and baseline."
    ),
    "linkedin_template": (
        "If a voice AI could hear just half a second again, which half-second "
        "should it choose? I gave it the same broken recording and asked two "
        "different questions. Here’s where it listened, what that fixed, and "
        "one time it made the answer worse."
    ),
    "resume_template": (
        "Trained a query-conditioned PyTorch model to select 500 ms of source "
        "speech for recovery. On [N] held-out speakers, exact field accuracy "
        "moved from [A]% to [B]% against [baseline] at [C] bytes per turn, "
        "with [D] ms p95 added latency."
    ),
    "tie_guidance": (
        "If the model ties the simple rule, lead with the dataset, the ceiling "
        "you established, and the cost saved by the simpler implementation. "
        "Never imply employer adoption, job guarantees, or viral reach."
    ),
}

LAUNCH_STORYBOARD: List[Dict[str, Any]] = [
    {
        "segment": "00–08 s",
        "start_s": 0,
        "end_s": 8,
        "title": "The Broken Order",
        "visual": "Authorized clip plays with captions (sound-off safe). Show received quantity & gate; highlight one real recognition error.",
        "narration": "A single corrupted syllable turned a valid dispatch order into a wrong shipment.",
        "scene_target": "hero",
    },
    {
        "segment": "08–22 s",
        "start_s": 8,
        "end_s": 22,
        "title": "One Recording, Two Questions",
        "visual": "Pause for viewer guess. Display chosen 500 ms lens, play recovered audio, reveal fixed field. Keep waveform fixed while toggling 'boxes' ↔ 'gate'.",
        "narration": "Same degraded recording, two different targets — the recovery window shifts completely.",
        "scene_target": "replay",
    },
    {
        "segment": "22–34 s",
        "start_s": 22,
        "end_s": 34,
        "title": "Honest Failure & Fallback",
        "visual": "Show a clip where even the original audio is unclear. System skips or flags low reliability and asks targeted confirmation.",
        "narration": "When the source itself is ambiguous, another listen cannot invent certainty — ask the speaker.",
        "scene_target": "dispatch",
    },
    {
        "segment": "34–45 s",
        "start_s": 34,
        "end_s": 45,
        "title": "Evidence & Cost",
        "visual": "Exact match vs strongest simple rule, held-out speaker count, equal-codec byte cost, p95 added time, link to case explorer. Mark simulated damage explicitly.",
        "narration": "Full metrics, uncertainty intervals, and every failure case — tagged at an immutable commit.",
        "scene_target": "evaluation",
    },
]

DATASET_CARDS: List[Dict[str, Any]] = [
    {
        "id": "fsdd_pilot",
        "name": "Controlled Pilot — FSDD",
        "license": "CC BY-SA 4.0 (external, not bundled)",
        "size": "3,000 recordings · 6 speakers · 50/digit/speaker",
        "split": "6 rotations: 2 ASR / 2 selector / 1 dev / 1 test",
        "audio_spec": "8 kHz mono, centered/padded or resampled to 500 ms/digit",
        "limitations": [
            "Known digit boundaries and field order (trivial localization shortcut).",
            "Reused recordings within each speaker split are repeated measurements, NOT independent people.",
            "Contiguous zeroed erasures omit Opus codec concealment and network timing.",
            "Report share of clips shortened during normalization.",
        ],
    },
    {
        "id": "natural_speech",
        "name": "Natural Speech — Paired Dispatch Benchmark",
        "license": "Separate consent flags: participation, training, redistribution",
        "size": "Target: 40 consenting adult speakers × 20 fictional utterances = 800 clips",
        "split": "24 train / 6 dev / 10 sealed test (assigned BEFORE recording)",
        "audio_spec": "16 kHz mono PCM16 continuous phrases; varied word order, fillers, corrections",
        "limitations": [
            "Keep phrasing families distinct across splits; keep all variants of a source together.",
            "Second listener checks >= 20% plus every disputed clip; spoken value beats misread script.",
            "Separate general random 20 ms bursts from hard dual-damaged set.",
            "Keep identity key & raw audio out of Git; publish only authorized audio + eval script.",
        ],
    },
    {
        "id": "tamil_english",
        "name": "Personal Extension — Tamil–English Bilingual Test",
        "license": "Separate bilingual volunteer consent; scored independently",
        "size": "Small diagnostic cohort (avoid accent generalization claims)",
        "split": "Evaluated separately from English cohort with dedicated multilingual ASR",
        "audio_spec": "16 kHz mono; normalization rules co-defined with fluent reviewer",
        "limitations": [
            "Report new model, population, and normalization separately from main English study.",
            "Never claim broad accent robustness from a handful of voices.",
        ],
    },
]

PROTOCOL_CHECKLIST: List[Dict[str, str]] = [
    {"id": "pc-1", "item": "Commit one-page protocol before training", "category": "Governance"},
    {"id": "pc-2", "item": "Hash speaker-disjoint split manifest (SHA-256)", "category": "Splits"},
    {"id": "pc-3", "item": "Freeze decoder checkpoint revision & field parser", "category": "Reproducibility"},
    {"id": "pc-4", "item": "Keep exact match including leading zeros as primary metric", "category": "Metrics"},
    {"id": "pc-5", "item": "Keep sealed 10 test speakers untouched until commit lock", "category": "Splits"},
    {"id": "pc-6", "item": "Give every baseline identical degraded audio, loss flags & candidate windows", "category": "Fairness"},
    {"id": "pc-7", "item": "Report fixes & regressions per 1,000 questions alongside exact match", "category": "Safety"},
    {"id": "pc-8", "item": "Run equal-codec byte accounting including headers, FEC, requests & responses", "category": "Transport"},
    {"id": "pc-9", "item": "Draw 2,000 paired speaker bootstrap resamples for 95% CI", "category": "Uncertainty"},
    {"id": "pc-10", "item": "Document at least one −1 harm case and one baseline win above the fold", "category": "Honesty"},
]

GITHUB_ABOVE_FOLD: List[str] = [
    "One-sentence research question & animated demo clip",
    "Primary results table with 95% speaker bootstrap CIs & denominators",
    "Prominent 'SIMULATED vs REAL SPEECH' evidence badge",
    "One-command runnable reproduction example",
    "Failures & regressions first (including a −1 harm case)",
    "Data card, consent boundaries & SHA-256 split definitions",
    "Permitted model weights & locked environment manifest",
    "Paired outcomes JSON + immutable Git commit tag",
]


def get_full_knowledge_payload() -> Dict[str, Any]:
    """Return the complete knowledge center payload for /api/knowledge."""
    return {
        "overview": PROJECT_OVERVIEW,
        "business_problem": BUSINESS_PROBLEM,
        "references": REFERENCES,
        "roadmap": ROADMAP_WEEKS,
        "hiring_playbooks": HIRING_PLAYBOOKS,
        "resume_strategy": RESUME_STRATEGY,
        "launch_storyboard": LAUNCH_STORYBOARD,
        "dataset_cards": DATASET_CARDS,
        "protocol_checklist": PROTOCOL_CHECKLIST,
        "github_above_fold": GITHUB_ABOVE_FOLD,
    }
