"""Week 7 Cross-Recognizer Transfer Experiment Harness (Blueprint page 9, Ref [17]).

Explicitly distinguishes:
  - Zero-shot policy transfer: selector trained on Wav2Vec2-Base-960h signed gains,
    evaluated unchanged on Whisper Base EN signed gains.
  - Refitted policy: selector retrained on Whisper Base EN signed gains.
Computes 3×3 signed-gain label flip matrices (+1/0/−1) and rank correlation.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from .core_engine import (
    compute_labels,
    evaluate_policy,
    score_policies,
    select_action,
    simulated,
    train_policy,
)


def _spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pure-NumPy Spearman rank correlation coefficient."""
    if len(a) < 3:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt(np.sum(ra * ra) * np.sum(rb * rb)))
    if denom < 1e-12:
        return 0.0
    return round(float(np.sum(ra * rb) / denom), 4)


def run_recognizer_transfer_simulation(
    n_calls: int = 360,
    seed: int = 42,
    label_flip_rate: float = 0.14,
) -> Dict[str, Any]:
    """Simulate Wav2Vec2 -> Whisper Base EN transfer vs refit (clearly marked SIMULATED)."""
    rng = np.random.default_rng(seed)
    tr_w2v = simulated(2 * n_calls, rng)
    te_w2v = simulated(n_calls, rng)

    # Construct second recognizer (Whisper proxy) sharing same degraded audio observations
    # but exhibiting systematic sender-prediction differences & label flips.
    obs_te, hid_w2v = te_w2v
    wh_sender = hid_w2v.original_pred.copy()
    flip_mask = rng.random(wh_sender.shape) < label_flip_rate
    random_digits = rng.integers(0, 10, size=wh_sender.shape)
    wh_sender = np.where(flip_mask, random_digits, wh_sender)

    # Slightly different acoustic margin calibration for Whisper proxy
    wh_probs = obs_te.probs.copy()
    wh_pred_noise = rng.normal(0.0, 0.03, size=wh_probs.shape)
    wh_probs = np.clip(wh_probs + wh_pred_noise, 1e-6, 1.0)
    wh_probs /= wh_probs.sum(axis=-1, keepdims=True)
    obs_wh = type(obs_te)(wh_probs, obs_te.lost.copy(), obs_te.center.copy())
    hid_wh = type(hid_w2v)(hid_w2v.reference.copy(), wh_sender)

    # Same transform on Whisper training split for refitted policy
    obs_tr, hid_tr = tr_w2v
    wh_tr_sender = hid_tr.original_pred.copy()
    fl_tr = rng.random(wh_tr_sender.shape) < label_flip_rate
    wh_tr_sender = np.where(fl_tr, rng.integers(0, 10, size=wh_tr_sender.shape), wh_tr_sender)
    hid_tr_wh = type(hid_tr)(hid_tr.reference.copy(), wh_tr_sender)

    # 1. Source policy (trained on Wav2Vec2)
    src_model, engine_name = train_policy(tr_w2v, seed=seed, use_sklearn=False)
    # 2. Refitted policy (retrained on Whisper labels)
    refit_model, _ = train_policy((obs_tr, hid_tr_wh), seed=seed + 11, use_sklearn=False)

    eval_rng = np.random.default_rng(seed + 77)
    b_w2v, d_w2v, _ = compute_labels(obs_te, hid_w2v)
    b_wh, d_wh, _ = compute_labels(obs_wh, hid_wh)

    # Evaluate zero-shot transfer vs refit vs simple baseline
    sc_src_on_w2v = score_policies(src_model, obs_te, eval_rng)
    sc_src_on_wh = score_policies(src_model, obs_wh, eval_rng)
    sc_refit_on_wh = score_policies(refit_model, obs_wh, eval_rng)

    res_in_domain = evaluate_policy(b_w2v, d_w2v, select_action(sc_src_on_w2v["learned"]))
    res_zero_shot = evaluate_policy(b_wh, d_wh, select_action(sc_src_on_wh["learned"]))
    res_refitted = evaluate_policy(b_wh, d_wh, select_action(sc_refit_on_wh["learned"]))
    res_rule_wh = evaluate_policy(b_wh, d_wh, select_action(sc_src_on_wh["loss_x_uncertainty"]))

    # 3×3 signed-gain label flip matrix (rows: Wav2Vec2 [-1,0,+1], cols: Whisper [-1,0,+1])
    mat = np.zeros((3, 3), dtype=np.int32)
    for w_val, h_val in zip(d_w2v.ravel(), d_wh.ravel()):
        mat[int(w_val) + 1, int(h_val) + 1] += 1

    agree_rate = float(np.mean(d_w2v.ravel() == d_wh.ravel()))
    rho = _spearman_rank_corr(sc_src_on_w2v["learned"].ravel(), sc_src_on_wh["learned"].ravel())

    return {
        "source_asr": "facebook/wav2vec2-base-960h (simulated proxy)",
        "target_asr": "openai/whisper-base.en (simulated proxy)",
        "engine": engine_name,
        "label_agreement_rate": round(agree_rate, 4),
        "score_spearman_rho": rho,
        "comparison": [
            {"regime": "In-domain (Wav2Vec2 → Wav2Vec2)", "exact_match": round(res_in_domain["exact_match"], 4), "fixed": res_in_domain["fixed"], "broken": res_in_domain["broken"]},
            {"regime": "Zero-shot Transfer (Wav2Vec2 → Whisper)", "exact_match": round(res_zero_shot["exact_match"], 4), "fixed": res_zero_shot["fixed"], "broken": res_zero_shot["broken"]},
            {"regime": "Refitted Policy (Whisper → Whisper)", "exact_match": round(res_refitted["exact_match"], 4), "fixed": res_refitted["fixed"], "broken": res_refitted["broken"]},
            {"regime": "Simple Rule (Loss × unc on Whisper)", "exact_match": round(res_rule_wh["exact_match"], 4), "fixed": res_rule_wh["fixed"], "broken": res_rule_wh["broken"]},
        ],
        "flip_matrix_labels": ["−1 (harm)", "0 (neutral)", "+1 (repair)"],
        "flip_matrix": mat.tolist(),
        "transfer_gap_pp": round((res_refitted["exact_match"] - res_zero_shot["exact_match"]) * 100.0, 2),
        "evidence_level": "SIMULATED",
        "caveat": (
            "Simulated cross-recognizer transfer harness demonstrating Blueprint page 9 "
            "evaluation separation. Recompute real Wav2Vec2 & Whisper labels in Week 7."
        ),
    }
