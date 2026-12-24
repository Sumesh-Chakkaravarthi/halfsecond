"""Deep diagnostic error taxonomy & root-cause classifier for HalfSecond runs.

Built directly for the ML interview workflow emphasized in Blueprint pages 2 & 7:
  "Show your fixed-budget comparison, a failed replay and the change that followed."

Classifies every question row into mutually exclusive root-cause buckets,
surfaces representative call IDs for instant inspection inside Replay Lab 3D,
and tracks actionable next-step mitigations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np


@dataclass(frozen=True)
class TaxonomyBucket:
    id: str
    label: str
    severity: str  # "good" | "info" | "warn" | "critical"
    description: str
    mitigation: str


TAXONOMY_BUCKETS: List[TaxonomyBucket] = [
    TaxonomyBucket(
        id="repaired_exact",
        label="Exact Repair (+1)",
        severity="good",
        description="First answer was wrong; model selected a window that flipped the requested field to exact match.",
        mitigation="Preserve recall while checking calibration on dev split.",
    ),
    TaxonomyBucket(
        id="harm_regression_chosen",
        label="Model Broke Correct Code (−1)",
        severity="critical",
        description="First answer was exact, yet replacing the chosen slot introduced a wrong sender prediction.",
        mitigation="Raise optional skip threshold τ, weight −1 harm more heavily in loss, or abstain when P(harm) spikes.",
    ),
    TaxonomyBucket(
        id="missed_repair_wrong_slot",
        label="Missed Available Repair",
        severity="warn",
        description="At least one candidate window would have fixed the field (+1), but the selector chose a suboptimal slot.",
        mitigation="Inspect contextual neighbor features and compare against loss × uncertainty on those call IDs.",
    ),
    TaxonomyBucket(
        id="irreparable_two_errors",
        label="Irreparable (Multiple Wrong Digits)",
        severity="info",
        description="Two or more digits are corrupted simultaneously; a single 500 ms window cannot fix both.",
        mitigation="Detect low post-repair confidence and escalate directly to targeted speaker confirmation.",
    ),
    TaxonomyBucket(
        id="irreparable_bad_original",
        label="Irreparable (Original Also Wrong)",
        severity="warn",
        description="Even the clean sender recording is misrecognized by the frozen ASR decoder.",
        mitigation="Do not blame the selector. Audit speaker clarity or benchmark a stronger frozen recognizer.",
    ),
    TaxonomyBucket(
        id="wasted_correct_neutral",
        label="Unnecessary Neutral Replay (0)",
        severity="info",
        description="First answer was already exact and replay left it unchanged (wasted window & added latency).",
        mitigation="Tune optional skip threshold τ to drop low-utility requests and save bandwidth/wall time.",
    ),
    TaxonomyBucket(
        id="still_wrong_neutral",
        label="Still Wrong After Safe Window (0)",
        severity="info",
        description="First answer was wrong, no harm occurred, and the chosen slot did not yield an exact match.",
        mitigation="Check whether another slot was repairable or whether targeted confirmation is faster.",
    ),
]


def classify_single_row(
    before_ok: bool,
    delta_row: np.ndarray,
    chosen_slot: int,
    received_row: np.ndarray,
    reference_row: np.ndarray,
    sender_row: np.ndarray,
) -> str:
    """Assign one question row to its exact root-cause taxonomy bucket."""
    if chosen_slot >= 0:
        outcome = int(delta_row[chosen_slot])
    else:
        outcome = 0

    if outcome == 1:
        return "repaired_exact"
    if outcome == -1:
        return "harm_regression_chosen"

    # outcome == 0 cases
    has_possible_fix = bool(np.any(delta_row == 1))
    if has_possible_fix:
        return "missed_repair_wrong_slot"

    if before_ok:
        return "wasted_correct_neutral"

    n_wrong_raw = int(np.sum(received_row != reference_row))
    if n_wrong_raw >= 2:
        return "irreparable_two_errors"

    # Single wrong digit where even replacing it failed -> sender original was wrong too
    wrong_idx = np.flatnonzero(received_row != reference_row)
    if len(wrong_idx) == 1 and int(sender_row[wrong_idx[0]]) != int(reference_row[wrong_idx[0]]):
        return "irreparable_bad_original"

    return "still_wrong_neutral"


def build_error_taxonomy(
    arrays: Dict[str, np.ndarray],
    policy: str = "learned",
    mode: str = "forced",
) -> Dict[str, Any]:
    """Compute full root-cause error breakdown and example call IDs."""
    key = f"{mode}_{policy}"
    if key not in arrays:
        raise ValueError(f"Unknown policy key: {key}")

    choice = arrays[key]
    before = arrays["before"]
    delta = arrays["delta"]
    received = arrays["received"]
    reference = arrays["reference"]
    sender = arrays["sender_prediction"]
    n = len(before)

    counts: Dict[str, int] = {b.id: 0 for b in TAXONOMY_BUCKETS}
    examples: Dict[str, List[int]] = {b.id: [] for b in TAXONOMY_BUCKETS}
    row_assignments: List[str] = []

    for r in range(n):
        bucket_id = classify_single_row(
            bool(before[r]),
            delta[r],
            int(choice[r]),
            received[r],
            reference[r],
            sender[r],
        )
        counts[bucket_id] += 1
        row_assignments.append(bucket_id)
        call_id = r // 2
        if len(examples[bucket_id]) < 12 and call_id not in examples[bucket_id]:
            examples[bucket_id].append(call_id)

    bucket_rows = []
    for b in TAXONOMY_BUCKETS:
        cnt = counts[b.id]
        bucket_rows.append(
            {
                "id": b.id,
                "label": b.label,
                "severity": b.severity,
                "count": cnt,
                "share_pct": round((cnt / max(n, 1)) * 100.0, 2),
                "per_1000": round((cnt / max(n, 1)) * 1000.0, 1),
                "description": b.description,
                "mitigation": b.mitigation,
                "example_calls": examples[b.id],
            }
        )

    # Identify top actionable risk
    critical_harm = counts["harm_regression_chosen"]
    missed = counts["missed_repair_wrong_slot"]
    wasted = counts["wasted_correct_neutral"]
    if critical_harm > 0:
        headline = (
            f"{critical_harm} harmful regressions ({critical_harm / n * 1000:.1f}/1k Q) "
            f"and {missed} missed repairs ({missed / n * 1000:.1f}/1k Q). "
            f"Wasted neutral replays on already-correct codes: {wasted}."
        )
    else:
        headline = f"Zero harmful regressions observed; {missed} missed repairs remain."

    # Paired harm-vs-repair balance inside dual-damaged calls
    order_harm = sum(1 for r in range(0, n, 2) if row_assignments[r] == "harm_regression_chosen")
    gate_harm = sum(1 for r in range(1, n, 2) if row_assignments[r] == "harm_regression_chosen")
    order_fix = sum(1 for r in range(0, n, 2) if row_assignments[r] == "repaired_exact")
    gate_fix = sum(1 for r in range(1, n, 2) if row_assignments[r] == "repaired_exact")

    return {
        "policy": policy,
        "mode": mode,
        "total_fields": n,
        "headline": headline,
        "buckets": bucket_rows,
        "field_balance": {
            "order": {"fixed": order_fix, "harmed": order_harm},
            "gate": {"fixed": gate_fix, "harmed": gate_harm},
        },
        "evidence_level": "SIMULATED",
    }


def analyze_harm_case_patterns(arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Summarize statistical properties of −1 regression cases vs +1 repairs."""
    delta = arrays["delta"]
    choice = arrays["forced_learned"]
    lost = arrays["lost"]
    pred_gain = arrays["predicted_gain"]
    n = len(delta)

    harm_loss, fix_loss = [], []
    harm_gain, fix_gain = [], []
    harm_slot_counts = [0, 0, 0]
    fix_slot_counts = [0, 0, 0]

    for r in range(n):
        c = int(choice[r])
        d = int(delta[r, c])
        if d == -1:
            harm_loss.append(float(lost[r, c]))
            harm_gain.append(float(pred_gain[r, c]))
            harm_slot_counts[c] += 1
        elif d == 1:
            fix_loss.append(float(lost[r, c]))
            fix_gain.append(float(pred_gain[r, c]))
            fix_slot_counts[c] += 1

    def _stats(vals: List[float]) -> Dict[str, float]:
        if not vals:
            return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
        arr = np.array(vals, dtype=np.float64)
        return {
            "count": int(len(arr)),
            "mean": round(float(arr.mean()), 4),
            "median": round(float(np.median(arr)), 4),
            "min": round(float(arr.min()), 4),
            "max": round(float(arr.max()), 4),
        }

    return {
        "harm_loss_fraction": _stats(harm_loss),
        "repair_loss_fraction": _stats(fix_loss),
        "harm_predicted_gain": _stats(harm_gain),
        "repair_predicted_gain": _stats(fix_gain),
        "harm_by_slot_index": harm_slot_counts,
        "repair_by_slot_index": fix_slot_counts,
        "insight": (
            "Comparing predicted gain on −1 harms vs +1 repairs reveals whether a "
            "higher optional skip threshold τ filters out dangerous low-margin replays."
        ),
        "evidence_level": "SIMULATED",
    }
