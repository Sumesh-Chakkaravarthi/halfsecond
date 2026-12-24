"""Statistical evaluation, 2,000-resample paired speaker bootstrap, ablations,
multi-seed consistency, and Pareto frontier engine (Blueprint page 7).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from .config import ABLATION_DEFS, POLICY_LABELS, SETTINGS
from .core_engine import run_experiment


def _policy_changes(arrays: Dict[str, np.ndarray], policy: str, mode: str) -> np.ndarray:
    """Return signed outcome vector (+1, 0, -1) for every question row."""
    delta = arrays["delta"]
    n = len(delta)
    if policy == "no_replay":
        return np.zeros(n, dtype=np.int32)
    if policy == "oracle_optional":
        return np.clip(delta.max(axis=1), 0, 1).astype(np.int32)
    key = f"{mode}_{policy}"
    if key not in arrays:
        raise ValueError(f"Unknown policy/mode combination: {key}")
    choice = arrays[key]
    return np.where(choice < 0, 0, delta[np.arange(n), np.clip(choice, 0, 2)]).astype(np.int32)


def run_paired_speaker_bootstrap(
    arrays: Dict[str, np.ndarray],
    policy_a: str = "learned",
    policy_b: str = "loss_x_uncertainty",
    mode: str = "forced",
    resamples: int = 2000,
    alpha: float = 0.05,
    num_pseudo_speakers: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Perform cluster bootstrap over speakers preserving both questions per call.

    In the starter simulation, calls are partitioned into deterministic pseudo-
    speaker clusters to demonstrate the exact Blueprint page 7 estimation recipe.
    """
    before = arrays["before"].astype(np.float64)
    n_calls = len(before) // 2
    chg_a = _policy_changes(arrays, policy_a, mode)
    chg_b = _policy_changes(arrays, policy_b, mode)
    acc_a = before + chg_a
    acc_b = before + chg_b

    k = min(max(num_pseudo_speakers, 4), n_calls)
    groups = np.array_split(np.arange(n_calls), k)

    speaker_rows: List[Dict[str, Any]] = []
    spk_diffs = np.zeros(k, dtype=np.float64)
    spk_harm_diff = np.zeros(k, dtype=np.float64)

    for idx, call_ids in enumerate(groups):
        row_ids = np.empty(len(call_ids) * 2, dtype=np.int64)
        row_ids[0::2] = 2 * call_ids
        row_ids[1::2] = 2 * call_ids + 1
        ma = float(acc_a[row_ids].mean())
        mb = float(acc_b[row_ids].mean())
        ha = int((chg_a[row_ids] == -1).sum())
        hb = int((chg_b[row_ids] == -1).sum())
        spk_diffs[idx] = (ma - mb) * 100.0
        spk_harm_diff[idx] = ((ha - hb) / max(len(row_ids), 1)) * 1000.0
        speaker_rows.append(
            {
                "speaker_id": f"S{idx + 1:02d}",
                "n_calls": int(len(call_ids)),
                "policy_a_acc": round(ma, 4),
                "policy_b_acc": round(mb, 4),
                "diff_pp": round(float(spk_diffs[idx]), 3),
                "policy_a_harm": ha,
                "policy_b_harm": hb,
            }
        )

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, k, size=(resamples, k))
    boot_means = spk_diffs[boot_indices].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    mean_diff = float(spk_diffs.mean())
    harm_diff_1k = float(spk_harm_diff.mean())
    crosses_zero = (lo <= 0.0) and (hi >= 0.0)

    # Paired sign-flip randomization two-sided p-value on speaker-level differences.
    # Exact enumeration over all 2^k sign flips when k <= 12, Monte Carlo otherwise.
    obs_abs = abs(mean_diff)
    if k <= 12:
        n_flips = 1 << k
        signs = (((np.arange(n_flips)[:, None] >> np.arange(k)) & 1) * 2 - 1).astype(np.float64)
        perm_means = (signs @ spk_diffs) / float(k)
        p_two = float(np.mean(np.abs(perm_means) >= obs_abs - 1e-12))
    else:
        perm_signs = rng.choice([-1.0, 1.0], size=(4096, k))
        perm_means = (perm_signs @ spk_diffs) / float(k)
        p_two = float((np.sum(np.abs(perm_means) >= obs_abs - 1e-12) + 1) / 4097.0)

    meets_2pp = mean_diff >= SETTINGS.protocol.target_improvement_pp
    meets_ci = lo > 0.0
    meets_harm = harm_diff_1k <= SETTINGS.protocol.max_harm_delta

    if meets_2pp and meets_ci and meets_harm:
        verdict = "PASSES PROPOSED SUCCESS RULE (verify on real held-out speakers)"
    elif crosses_zero:
        verdict = "INCONCLUSIVE — 95% interval crosses zero"
    elif meets_ci and not meets_2pp:
        verdict = "POSITIVE BUT BELOW 2.0 PP TARGET — treat simple baseline seriously"
    else:
        verdict = "DOES NOT MEET HARM/TARGET CRITERIA — inspect regressions"

    counts, edges = np.histogram(boot_means, bins=28)
    centers = ((edges[:-1] + edges[1:]) * 0.5).tolist()

    label_a = POLICY_LABELS.get(policy_a, policy_a)
    label_b = POLICY_LABELS.get(policy_b, policy_b)
    claim_template = (
        f"SIMULATED ONLY: Across {k} pseudo-speaker clusters ({resamples:,} paired bootstrap resamples), "
        f"{label_a} differed from {label_b} by {mean_diff:+.2f} pp "
        f"(95% CI [{lo:+.2f}, {hi:+.2f}] pp; harm Δ {harm_diff_1k:+.1f} / 1,000 Q). "
        f"Verdict: {verdict}."
    )

    return {
        "policy_a": policy_a,
        "policy_b": policy_b,
        "mode": mode,
        "resamples": int(resamples),
        "alpha": float(alpha),
        "mean_diff_pp": round(mean_diff, 3),
        "ci_low_pp": round(lo, 3),
        "ci_high_pp": round(hi, 3),
        "crosses_zero": crosses_zero,
        "p_value_two_sided": round(p_two, 4),
        "harm_diff_per_1000": round(harm_diff_1k, 2),
        "meets_2pp_goal": meets_2pp,
        "meets_ci_goal": meets_ci,
        "meets_harm_goal": meets_harm,
        "claim_verdict": verdict,
        "claim_template": claim_template,
        "histogram_bins": [round(float(c), 3) for c in centers],
        "histogram_counts": [int(c) for c in counts],
        "speakers": speaker_rows,
        "evidence_level": "SIMULATED",
        "caveat": (
            "Pseudo-speaker clusters are partitioned from simulated calls only. "
            "Replace with real consenting speakers (24/6/10 split) before claiming any result."
        ),
    }


def summarize_seeds(seed_rows: List[Dict[str, float]]) -> Dict[str, Any]:
    """Summarize multi-seed trajectory across seeds 42–51 (Blueprint page 4)."""
    keys = [
        "random",
        "largest_loss",
        "least_confident",
        "loss_x_uncertainty",
        "uncertain_damaged",
        "learned",
    ]
    enriched = []
    diffs = []
    for r in seed_rows:
        best_rule = max(
            r["largest_loss"],
            r["least_confident"],
            r["loss_x_uncertainty"],
            r["uncertain_damaged"],
        )
        diff_pp = (r["learned"] - r["loss_x_uncertainty"]) * 100.0
        diffs.append(diff_pp)
        enriched.append(
            {
                "seed": int(r["seed"]),
                **{k: round(float(r[k]), 5) for k in keys},
                "diff_vs_best_rule_pp": round((r["learned"] - best_rule) * 100.0, 3),
            }
        )

    means = {k: round(float(np.mean([r[k] for r in seed_rows])), 5) for k in keys}
    stds = {k: round(float(np.std([r[k] for r in seed_rows], ddof=1)), 5) for k in keys}
    mins = {k: round(float(np.min([r[k] for r in seed_rows])), 5) for k in keys}
    maxs = {k: round(float(np.max([r[k] for r in seed_rows])), 5) for k in keys}
    positive = int(sum(1 for d in diffs if d > 1e-8))
    mean_vs_rule = float(np.mean(diffs))
    best_avg_rule = max(means["largest_loss"], means["loss_x_uncertainty"])
    lead_pp = (means["learned"] - best_avg_rule) * 100.0

    return {
        "seeds": enriched,
        "means": means,
        "stds": stds,
        "mins": mins,
        "maxs": maxs,
        "positive_vs_loss_x_unc": positive,
        "total_seeds": len(seed_rows),
        "evidence_level": "SIMULATED",
        "interpretation": (
            f"Over {len(seed_rows)} simulated seeds, Learned selector beat Loss × uncertainty "
            f"on {positive}/{len(seed_rows)} seeds (mean +{mean_vs_rule:.2f} pp) and led the "
            f"strongest average rule by {lead_pp:+.2f} pp. Keep simulated numbers off your résumé."
        ),
    }


def run_ablation_suite(
    seed: int = 42,
    n_calls: int = 300,
    cost_per_request: float = 0.025,
) -> Dict[str, Any]:
    """Run controlled feature/conditioning ablations (Blueprint page 7)."""
    t0 = time.perf_counter()
    rows = []
    ref_acc = None
    engine_name = "numpy_extra_trees"

    for spec in ABLATION_DEFS:
        ab_id = spec["id"]
        meta, _, eng = run_experiment(
            seed=seed,
            n_calls=n_calls,
            cost_per_request=cost_per_request,
            use_sklearn=True,
            ablation=ab_id,
        )
        engine_name = eng
        fm = meta["forced"]["learned"]
        om = meta["optional"]["learned"]
        if ref_acc is None:
            ref_acc = fm["exact_match"]
        delta_pp = (fm["exact_match"] - ref_acc) * 100.0
        status = (
            "reference"
            if ab_id == "full_learned"
            else ("drop" if delta_pp < -0.5 else ("flat" if abs(delta_pp) <= 0.5 else "gain"))
        )
        rows.append(
            {
                "id": ab_id,
                "label": spec["label"],
                "description": spec["description"],
                "forced_exact_match": round(fm["exact_match"], 4),
                "optional_exact_match": round(om["exact_match"], 4),
                "delta_vs_full_pp": round(delta_pp, 2),
                "fixed": fm["fixed"],
                "broken": fm["broken"],
                "requests_optional": om["requests"],
                "mean_extra_ms_optional": round(om["mean_extra_ms"], 1),
                "status": status,
            }
        )

    return {
        "seed": seed,
        "n_calls": n_calls,
        "cost_per_request": cost_per_request,
        "rows": rows,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "backend_engine": engine_name,
        "evidence_level": "SIMULATED",
    }


def compute_pareto_curves(
    arrays: Dict[str, np.ndarray],
    cost_per_request: float = 0.025,
) -> Dict[str, Any]:
    """Build threshold-sweep Pareto & risk-coverage curves for key policies."""
    before = arrays["before"].astype(np.int32)
    delta = arrays["delta"].astype(np.int32)
    n = len(before)

    score_sources: Dict[str, np.ndarray] = {}
    used_proxy_baselines = False
    if "predicted_gain" in arrays:
        score_sources["learned"] = arrays["predicted_gain"]
    if "score_loss_x_uncertainty" in arrays:
        score_sources["loss_x_uncertainty"] = arrays["score_loss_x_uncertainty"]
    else:
        # Synthesize monotonic ranking proxy matching starter forced decisions if loading snapshot
        used_proxy_baselines = True
        lost = arrays["lost"]
        f_rule = arrays["forced_loss_x_uncertainty"]
        proxy = lost.astype(np.float64).copy()
        proxy[np.arange(n), f_rule] += 0.25
        score_sources["loss_x_uncertainty"] = proxy
    if "score_largest_loss" in arrays:
        score_sources["largest_loss"] = arrays["score_largest_loss"]
    else:
        score_sources["largest_loss"] = arrays["lost"].astype(np.float64)

    curves: Dict[str, List[Dict[str, Any]]] = {}
    best_thresholds: Dict[str, float] = {}

    for key, score in score_sources.items():
        max_s = score.max(axis=1)
        argmax_s = score.argmax(axis=1)
        thresholds = np.unique(np.quantile(max_s, np.linspace(0.0, 1.0, 25)))
        pts = []
        best_util = -1e9
        best_thr = -1.0
        for thr in [-1.0, *thresholds.tolist()]:
            act = np.where(max_s > thr, argmax_s, -1)
            chg = np.where(act < 0, 0, delta[np.arange(n), np.clip(act, 0, 2)])
            exact = before + chg
            acc = float(exact.mean())
            req = int((act >= 0).sum())
            rate = req / float(max(n, 1))
            util = acc - cost_per_request * rate
            if util > best_util:
                best_util = util
                best_thr = float(thr)
            # Selective accuracy / coverage (abstain = skip when max_s <= thr)
            if req > 0:
                sel_err = float(1.0 - exact[act >= 0].mean())
            else:
                sel_err = 0.0
            pts.append(
                {
                    "threshold": round(float(thr), 4),
                    "replay_rate": round(rate, 4),
                    "mean_extra_ms": round(500.0 * rate, 1),
                    "exact_match": round(acc, 4),
                    "utility": round(util, 4),
                    "fixed": int((chg == 1).sum()),
                    "broken": int((chg == -1).sum()),
                    "coverage": round(rate, 4),
                    "selective_error_rate": round(sel_err, 4),
                }
            )
        curves[key] = pts
        best_thresholds[key] = round(best_thr, 4)

    return {
        "cost_per_request": cost_per_request,
        "curves": curves,
        "best_thresholds": best_thresholds,
        "exact_baseline_scores": not used_proxy_baselines,
        "note": (
            "Exact ranking scores from live simulation."
            if not used_proxy_baselines
            else "Starter snapshot omits raw token probs; Loss×Unc curve uses a monotonic ranking proxy matching forced choices."
        ),
        "evidence_level": "SIMULATED",
    }
