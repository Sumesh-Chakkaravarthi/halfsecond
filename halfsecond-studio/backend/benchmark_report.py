"""Stratified benchmark reporting & cross-policy disagreement matrix.

Implements Blueprint page 7 recommendations:
  - Stratify by loss severity (clean, light, moderate, severe)
  - Stratify by field position (Order code vs Gate code)
  - Report pairwise policy disagreement rate and net win/loss ledger
  - Compute exact-match Wilson 95% binomial confidence bounds for descriptive checks
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from .config import POLICY_LABELS, POLICY_ORDER


def wilson_ci(successes: int, total: int, z: float = 1.95996) -> Dict[str, float]:
    """Wilson score interval for binomial proportion (safe at 0 and 1 boundaries)."""
    if total <= 0:
        return {"p": 0.0, "low": 0.0, "high": 0.0}
    p = successes / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return {
        "p": round(p, 4),
        "low": round(max(0.0, center - half), 4),
        "high": round(min(1.0, center + half), 4),
    }


def compute_stratified_report(
    arrays: Dict[str, np.ndarray],
    mode: str = "forced",
) -> Dict[str, Any]:
    """Slice exact-match performance across loss severity strata and field positions."""
    before = arrays["before"].astype(np.int32)
    delta = arrays["delta"].astype(np.int32)
    max_lost = arrays["lost"].max(axis=1)
    n = len(before)

    strata_defs = [
        ("clean", "Clean (0% missing)", max_lost <= 1e-6),
        ("light", "Light (1–35% max slot)", (max_lost > 1e-6) & (max_lost <= 0.35)),
        ("moderate", "Moderate (35–65% max slot)", (max_lost > 0.35) & (max_lost <= 0.65)),
        ("severe", "Severe (>65% max slot)", max_lost > 0.65),
    ]

    def _summarize_mask(label: str, key: str, mask: np.ndarray) -> Dict[str, Any]:
        idx = np.flatnonzero(mask)
        cnt = int(len(idx))
        if cnt == 0:
            return {"id": key, "label": label, "fields": 0, "before": 0.0, "oracle": 0.0, "policies": {}}
        b = before[idx]
        d = delta[idx]
        oracle_acc = float((b + np.clip(d.max(axis=1), 0, 1)).mean())
        pols: Dict[str, Any] = {}
        for pol in ("learned", "loss_x_uncertainty", "largest_loss", "least_confident"):
            ak = f"{mode}_{pol}"
            if ak not in arrays:
                continue
            ch = arrays[ak][idx]
            chg = np.where(ch < 0, 0, d[np.arange(cnt), np.clip(ch, 0, 2)])
            exact = b + chg
            ci = wilson_ci(int(exact.sum()), cnt)
            pols[pol] = {
                "exact_match": ci["p"],
                "ci_low": ci["low"],
                "ci_high": ci["high"],
                "fixed": int((chg == 1).sum()),
                "broken": int((chg == -1).sum()),
            }
        return {
            "id": key,
            "label": label,
            "fields": cnt,
            "before": round(float(b.mean()), 4),
            "oracle": round(oracle_acc, 4),
            "policies": pols,
        }

    loss_strata = [_summarize_mask(lbl, key, m) for key, lbl, m in strata_defs]
    order_mask = (np.arange(n) % 2) == 0
    gate_mask = ~order_mask
    field_strata = [
        _summarize_mask("Order code (0.0–1.5 s)", "order", order_mask),
        _summarize_mask("Gate code (1.5–3.0 s)", "gate", gate_mask),
    ]

    # Disagreement on active damaged rows only
    damaged_mask = max_lost > 1e-6
    damaged_summary = _summarize_mask("Damaged fields only", "damaged", damaged_mask)

    return {
        "mode": mode,
        "loss_severity": loss_strata,
        "by_field": field_strata,
        "damaged_only": damaged_summary,
        "evidence_level": "SIMULATED",
        "note": (
            "Stratifying by loss severity and field position catches shortcut models "
            "that memorize slot indices or waste replays on clean utterances."
        ),
    }


def compute_policy_disagreement_matrix(
    arrays: Dict[str, np.ndarray],
    mode: str = "forced",
) -> Dict[str, Any]:
    """Build pairwise disagreement % and net win/loss ledger across all policies."""
    delta = arrays["delta"].astype(np.int32)
    n = len(delta)
    available = [p for p in POLICY_ORDER if f"{mode}_{p}" in arrays]
    disagree_pct: List[List[float]] = []
    win_loss: List[Dict[str, Any]] = []

    choices = {p: arrays[f"{mode}_{p}"] for p in available}
    outcomes = {
        p: np.where(choices[p] < 0, 0, delta[np.arange(n), np.clip(choices[p], 0, 2)])
        for p in available
    }

    for pa in available:
        row = []
        for pb in available:
            diff_rate = float(np.mean(choices[pa] != choices[pb])) * 100.0
            row.append(round(diff_rate, 1))
        disagree_pct.append(row)

    # Pairwise learned vs every baseline win/loss/tie on outcomes
    if "learned" in outcomes:
        lo = outcomes["learned"]
        for pb in available:
            if pb == "learned":
                continue
            bo = outcomes[pb]
            wins = int(np.sum(lo > bo))
            losses = int(np.sum(lo < bo))
            ties = int(np.sum(lo == bo))
            diff_choice = int(np.sum(choices["learned"] != choices[pb]))
            win_loss.append(
                {
                    "baseline": pb,
                    "label": POLICY_LABELS.get(pb, pb),
                    "learned_wins": wins,
                    "baseline_wins": losses,
                    "ties": ties,
                    "disagree_fields": diff_choice,
                    "net_pp": round((wins - losses) / max(n, 1) * 100.0, 2),
                }
            )

    return {
        "mode": mode,
        "policies": available,
        "labels": [POLICY_LABELS.get(p, p) for p in available],
        "disagreement_pct_matrix": disagree_pct,
        "learned_vs_baselines": win_loss,
        "evidence_level": "SIMULATED",
    }
