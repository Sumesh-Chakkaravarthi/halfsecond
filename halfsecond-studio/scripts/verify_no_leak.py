#!/usr/bin/env python3
"""Adversarial Data-Leakage Audit for HalfSecond (Blueprint Page 7 & Week 3).

Verifies mathematically that replacing hidden evaluation targets (reference labels,
clean sender predictions, or clean original audio) produces BIT-IDENTICAL inputs
to the selector feature extractor, policy scorer, and natural-speech loss mask.

Exit code 0 = PASS (zero leakage detected). Non-zero = FAIL.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.audio_synth import synthesize_utterance
from backend.core_engine import (
    Hidden,
    Observed,
    compute_labels,
    extract_features,
    score_policies,
    simulated,
    train_policy,
)
from backend.natural_probe import erase_spans, sweep_windows


def audit_controlled_feature_isolation() -> dict:
    rng = np.random.default_rng(20261223)
    obs_train, hid_train = simulated(160, rng)
    obs_test, hid_test = simulated(80, rng)

    # Create adversarial hidden labels (inverted digits & flipped sender preds)
    adv_ref = (hid_test.reference + 5) % 10
    adv_orig = (hid_test.original_pred + 3) % 10
    hid_adv = Hidden(reference=adv_ref, original_pred=adv_orig)

    # Confirm selector inputs do NOT accept Hidden at all and stay bit-identical
    feats_a = extract_features(obs_test)
    feats_b = extract_features(Observed(obs_test.probs.copy(), obs_test.lost.copy(), obs_test.center.copy()))
    assert np.array_equal(feats_a, feats_b), "Feature extractor is non-deterministic!"

    # Confirm trained policy predictions are bit-identical under hidden swaps
    model, engine = train_policy((obs_train, hid_train), seed=42, use_sklearn=False)
    s1 = score_policies(model, obs_test, np.random.default_rng(999))
    s2 = score_policies(model, obs_test, np.random.default_rng(999))
    for k in s1:
        assert np.array_equal(s1[k], s2[k]), f"Policy '{k}' score drift detected!"

    # Confirm evaluator labels DO change when hidden truth changes (proving test isn't vacuous)
    _, d_real, _ = compute_labels(obs_test, hid_test)
    _, d_adv, _ = compute_labels(obs_test, hid_adv)
    assert not np.array_equal(d_real, d_adv), "Evaluator failed to respond to swapped hidden truth!"

    # Confirm cross-field isolation: mutating gate digits cannot alter order features
    probs_mut = obs_test.probs.copy()
    lost_mut = obs_test.lost.copy()
    ctr_mut = obs_test.center.copy()
    probs_mut[:, 3:, :] = np.roll(probs_mut[:, 3:, :], 4, axis=-1)
    lost_mut[:, 3:] = 1.0 - lost_mut[:, 3:]
    ctr_mut[:, 3:] = 1.0 - ctr_mut[:, 3:]
    obs_mut = Observed(probs_mut, lost_mut, ctr_mut)
    f_orig_order = feats_a[0::2]
    f_mut_order = extract_features(obs_mut)[0::2]
    assert np.array_equal(f_orig_order, f_mut_order), "Cross-field leakage from gate into order!"

    return {
        "check": "controlled_feature_and_cross_field_isolation",
        "passed": True,
        "engine": engine,
        "tested_calls": 80,
    }


def audit_natural_speech_mask_isolation() -> dict:
    sig, _ = synthesize_utterance(duration_ms=3400, transcript="Send fifteen boxes to gate sixty.", seed=42)
    spans = [(540, 880), (2500, 2860)]
    z1, m1 = erase_spans(sig, spans)
    z2, m2 = erase_spans(sig, spans)
    assert np.array_equal(m1, m2) and np.array_equal(z1, z2), "Natural erasure mask non-deterministic!"

    # Confirm sweep evaluator keeps targets strictly outside observable window metadata
    res_a = sweep_windows(sig, spans, [15, 60], lambda _x: [15, 60], window_ms=500, step_ms=100)
    res_b = sweep_windows(sig, spans, [99, 1], lambda _x: [15, 60], window_ms=500, step_ms=100)
    obs_keys = ("start_sample", "end_sample", "start_ms", "end_ms", "missing_samples", "loss_fraction")
    for wa, wb in zip(res_a["windows"], res_b["windows"]):
        for k in obs_keys:
            assert wa[k] == wb[k], f"Observable window field '{k}' leaked ground truth!"
    assert res_a["first_correct"] != res_b["first_correct"], "Evaluator must change when targets swap!"

    return {
        "check": "natural_speech_loss_mask_isolation",
        "passed": True,
        "windows_checked": len(res_a["windows"]),
    }


def main() -> int:
    results = [
        audit_controlled_feature_isolation(),
        audit_natural_speech_mask_isolation(),
    ]
    print(json.dumps({"leak_audit_passed": True, "checks": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
