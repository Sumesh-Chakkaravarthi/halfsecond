"""Complete FSDD 6-speaker rotation pipeline with pure-NumPy ExtraTreesClassifier.

Implements Blueprint pages 4–5 and HalfSecond/rotate.py without requiring SciPy
or scikit-learn, plus a non-speech synthetic 6-speaker verification fixture so
all six 2/2/1/1 speaker-disjoint rotations can be validated end-to-end on CPU.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import POLICY_ORDER, SETTINGS
from .core_engine import (
    Hidden,
    Observed,
    channel_erase,
    compute_labels,
    evaluate_policy,
    extract_features,
    read_digit,
    score_policies,
    select_action,
    spectra,
    split_roles,
    stable_softmax,
    train_policy,
)


class _ExtraClassifierNode:
    """Compact tree node storing class probability distribution at leaves."""

    __slots__ = ("feature", "threshold", "left", "right", "probs")

    def __init__(
        self,
        feature: int = -1,
        threshold: float = 0.0,
        left: Optional["_ExtraClassifierNode"] = None,
        right: Optional["_ExtraClassifierNode"] = None,
        probs: Optional[np.ndarray] = None,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.probs = probs


class NumpyExtraTreesClassifier:
    """Deterministic pure-NumPy extremely randomized forest classifier (10 digits)."""

    def __init__(
        self,
        n_estimators: int = 32,
        n_classes: int = 10,
        min_samples_leaf: int = 4,
        max_depth: int = 12,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.n_classes = n_classes
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.seed = seed
        self.trees: List[_ExtraClassifierNode] = []

    def _leaf_probs(self, y: np.ndarray) -> np.ndarray:
        counts = np.bincount(y, minlength=self.n_classes).astype(np.float64)
        total = counts.sum()
        if total <= 0:
            return np.full(self.n_classes, 1.0 / self.n_classes, dtype=np.float64)
        return counts / total

    def _gini_from_counts(self, counts: np.ndarray, total: int) -> float:
        if total <= 0:
            return 0.0
        p = counts / float(total)
        return 1.0 - float(np.sum(p * p))

    def _build_tree(
        self,
        x: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator,
        depth: int,
        k_features: int,
    ) -> _ExtraClassifierNode:
        n = len(y)
        if n < 2 * self.min_samples_leaf or depth >= self.max_depth:
            return _ExtraClassifierNode(probs=self._leaf_probs(y))
        if np.all(y == y[0]):
            return _ExtraClassifierNode(probs=self._leaf_probs(y))

        feat_ids = rng.choice(x.shape[1], size=k_features, replace=False)
        parent_counts = np.bincount(y, minlength=self.n_classes)
        parent_gini = self._gini_from_counts(parent_counts, n)
        best_gain = 1e-7
        best_feat = -1
        best_thr = 0.0

        for feat in feat_ids:
            col = x[:, feat]
            lo, hi = float(np.min(col)), float(np.max(col))
            if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi - lo <= 1e-9):
                continue
            thr = float(rng.uniform(lo, hi))
            left_mask = col <= thr
            nl = int(left_mask.sum())
            nr = n - nl
            if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                continue
            lc = np.bincount(y[left_mask], minlength=self.n_classes)
            rc = parent_counts - lc
            weighted = (nl / n) * self._gini_from_counts(lc, nl) + (nr / n) * self._gini_from_counts(rc, nr)
            gain = parent_gini - weighted
            if gain > best_gain:
                best_gain = gain
                best_feat = int(feat)
                best_thr = thr

        if best_feat < 0:
            return _ExtraClassifierNode(probs=self._leaf_probs(y))

        mask = x[:, best_feat] <= best_thr
        left = self._build_tree(x[mask], y[mask], rng, depth + 1, k_features)
        right = self._build_tree(x[~mask], y[~mask], rng, depth + 1, k_features)
        return _ExtraClassifierNode(feature=best_feat, threshold=best_thr, left=left, right=right)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NumpyExtraTreesClassifier":
        rng = np.random.default_rng(self.seed)
        k_features = max(4, int(np.sqrt(x.shape[1])))
        self.trees = [self._build_tree(x, y, rng, 0, k_features) for _ in range(self.n_estimators)]
        return self

    def _predict_tree(self, node: _ExtraClassifierNode, x: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if node.feature < 0:
            out[idx] += node.probs  # type: ignore[operator]
            return
        vals = x[idx, node.feature]
        lm = vals <= node.threshold
        if np.any(lm):
            self._predict_tree(node.left, x, idx[lm], out)  # type: ignore[arg-type]
        if np.any(~lm):
            self._predict_tree(node.right, x, idx[~lm], out)  # type: ignore[arg-type]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), self.n_classes), dtype=np.float64)
        idx = np.arange(len(x), dtype=np.int64)
        for tree in self.trees:
            self._predict_tree(tree, x, idx, out)
        out /= float(max(len(self.trees), 1))
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


def generate_synthetic_six_speaker_corpus(
    clips_per_digit: int = 4,
    seed: int = 42,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Generate a compact non-speech 6-speaker spectral fixture for pipeline dry runs.

    Every digit (0–9) receives a distinct harmonic frequency signature with
    per-speaker pitch offset so speaker-disjoint rotations test real DSP logic.
    Clearly non-speech: verifies code integrity only.
    """
    rng = np.random.default_rng(seed)
    sr = SETTINGS.controlled_audio.sample_rate_hz
    size = SETTINGS.controlled_audio.slot_samples
    t = np.linspace(0.0, size / float(sr), size, endpoint=False, dtype=np.float32)

    speaker_names = ["george", "jackson", "lucas", "nicolas", "theo", "yweweler"]
    corpus: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for s_idx, name in enumerate(speaker_names):
        pitch_shift = 0.88 + s_idx * 0.055
        waves = []
        labels = []
        for digit in range(10):
            base_f = (220.0 + digit * 135.0) * pitch_shift
            for _ in range(clips_per_digit):
                f_jit = base_f * float(rng.uniform(0.96, 1.04))
                env = np.clip(np.sin(np.pi * np.linspace(0, 1, size, dtype=np.float32)), 0.0, 1.0) ** 0.8
                sig = (
                    0.7 * np.sin(2 * np.pi * f_jit * t)
                    + 0.35 * np.sin(2 * np.pi * (f_jit * 1.9 + 80 * (digit % 3)) * t)
                    + rng.normal(0.0, 0.16, size=size)
                ).astype(np.float32) * env
                sig /= max(float(np.max(np.abs(sig))), 1e-6)
                waves.append(sig)
                labels.append(digit)
        corpus[name] = (np.stack(waves), np.array(labels, dtype=np.int64))
    return corpus


def load_fsdd_corpus(directory: Path) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Load external FSDD recordings grouped by speaker before any split or corruption."""
    groups: Dict[str, List[Tuple[np.ndarray, int]]] = {}
    digest = hashlib.sha256()
    squeezed = 0
    for p in sorted(Path(directory).glob("*.wav")):
        parts = p.stem.split("_")
        if len(parts) != 3:
            raise ValueError(f"Unexpected FSDD filename: {p.name}")
        digit, speaker, ix = parts
        if not (len(digit) == 1 and digit.isdigit() and ix.isdigit()):
            raise ValueError(f"Malformed FSDD label: {p.name}")
        x, short = read_digit(p)
        groups.setdefault(speaker, []).append((x, int(digit)))
        squeezed += short
        digest.update(p.name.encode("utf-8"))
        digest.update(p.read_bytes())

    if len(groups) != 6 or any(len(g) != 500 for g in groups.values()):
        raise ValueError("Expected exactly 6 speakers × 500 WAV files in recordings/.")

    data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for key, items in groups.items():
        xx, yy = zip(*items)
        if not np.array_equal(np.bincount(yy, minlength=10), np.full(10, 50)):
            raise ValueError(f"Speaker {key} does not have 50 examples per digit.")
        data[key] = (np.stack(xx), np.array(yy, dtype=np.int64))

    meta = {
        "corpus_sha256": digest.hexdigest(),
        "compressed_to_fit": squeezed,
        "compressed_fraction": round(squeezed / 3000.0, 4),
    }
    return data, meta


def _train_digit_recognizer(
    data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    names: List[str],
    rng: np.random.Generator,
    seed: int,
    n_estimators: int = 24,
) -> NumpyExtraTreesClassifier:
    x = np.concatenate([data[k][0] for k in names], axis=0)
    y = np.concatenate([data[k][1] for k in names], axis=0)
    augmented = [x, channel_erase(x, rng)[0]]
    feats = np.vstack([spectra(a) for a in augmented])
    labels = np.tile(y, len(augmented))
    return NumpyExtraTreesClassifier(n_estimators=n_estimators, seed=seed).fit(feats, labels)


def _sample_calls_from_speakers(
    data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    names: List[str],
    decoder: NumpyExtraTreesClassifier,
    calls_per_speaker: int,
    rng: np.random.Generator,
) -> Tuple[Observed, Hidden]:
    probs_list, loss_list, center_list, y_list, pred_list = [], [], [], [], []
    for name in names:
        x, y = data[name]
        orig_pred = decoder.predict(spectra(x))
        pick = rng.integers(len(x), size=(calls_per_speaker, 6))
        flat = pick.ravel()
        damaged, loss, center = channel_erase(x[flat], rng)
        p = decoder.predict_proba(spectra(damaged))
        # Ensure valid calibrated nonzero probabilities
        p = np.clip(p, 1e-6, 1.0)
        p /= p.sum(axis=-1, keepdims=True)
        probs_list.append(p.reshape(calls_per_speaker, 6, 10))
        loss_list.append(loss.reshape(calls_per_speaker, 6))
        center_list.append(center.reshape(calls_per_speaker, 6))
        y_list.append(y[pick])
        pred_list.append(orig_pred[pick])

    return (
        Observed(
            np.concatenate(probs_list, axis=0),
            np.concatenate(loss_list, axis=0),
            np.concatenate(center_list, axis=0),
        ),
        Hidden(np.concatenate(y_list, axis=0), np.concatenate(pred_list, axis=0)),
    )


def run_six_fold_rotation(
    corpus: Dict[str, Tuple[np.ndarray, np.ndarray]],
    calls_per_speaker: int = 80,
    seed: int = 42,
    cost_per_request: float = 0.025,
    mode_label: str = "FSDD isolated digits, synthetic alignment and erasures",
) -> Dict[str, Any]:
    """Execute all 6 speaker-disjoint 2/2/1/1 rotations and compute unweighted speaker mean."""
    folds = []
    for fold in range(6):
        rng = np.random.default_rng(seed + fold * 13)
        roles = split_roles(list(corpus.keys()), fold)
        decoder = _train_digit_recognizer(corpus, roles["asr"], rng, seed + fold)
        train_pair = _sample_calls_from_speakers(corpus, roles["policy"], decoder, calls_per_speaker, rng)
        dev_pair = _sample_calls_from_speakers(corpus, roles["dev"], decoder, calls_per_speaker, rng)
        test_pair = _sample_calls_from_speakers(corpus, roles["test"], decoder, calls_per_speaker, rng)

        policy_model, _ = train_policy(train_pair, seed=seed + fold, use_sklearn=False)
        dev_scores = score_policies(policy_model, dev_pair[0], rng)
        dev_b, dev_d, _ = compute_labels(*dev_pair)

        thresholds: Dict[str, float] = {}
        for k, sc in dev_scores.items():
            grid = np.unique(np.quantile(sc.max(axis=1), np.linspace(0.0, 1.0, 21)))
            thresholds[k] = float(
                max(
                    [-2.0, *grid],
                    key=lambda t: (
                        evaluate_policy(dev_b, dev_d, select_action(sc, t))["exact_match"]
                        - cost_per_request * evaluate_policy(dev_b, dev_d, select_action(sc, t))["requests"] / len(dev_b)
                    ),
                )
            )

        test_scores = score_policies(policy_model, test_pair[0], rng)
        test_b, test_d, full_orig = compute_labels(*test_pair)
        forced_res = {k: evaluate_policy(test_b, test_d, select_action(v)) for k, v in test_scores.items()}
        opt_res = {k: evaluate_policy(test_b, test_d, select_action(v, thresholds[k])) for k, v in test_scores.items()}

        folds.append(
            {
                "fold": fold,
                "roles": roles,
                "test_speaker": roles["test"][0],
                "before": round(float(test_b.mean()), 4),
                "all_three_original": round(float(full_orig.mean()), 4),
                "oracle_optional": round(float((test_b + np.clip(test_d.max(axis=1), 0, 1)).mean()), 4),
                "forced": {k: round(float(forced_res[k]["exact_match"]), 4) for k in POLICY_ORDER},
                "optional": {k: round(float(opt_res[k]["exact_match"]), 4) for k in POLICY_ORDER},
                "learned_fixed": int(forced_res["learned"]["fixed"]),
                "learned_broken": int(forced_res["learned"]["broken"]),
                "optional_replay_rate": float(opt_res["learned"]["replay_rate"]),
            }
        )

    means = {
        "before": round(float(np.mean([f["before"] for f in folds])), 4),
        "oracle_optional": round(float(np.mean([f["oracle_optional"] for f in folds])), 4),
        "all_three_original": round(float(np.mean([f["all_three_original"] for f in folds])), 4),
        **{k: round(float(np.mean([f["forced"][k] for f in folds])), 4) for k in POLICY_ORDER},
    }
    return {
        "mode": mode_label,
        "folds": folds,
        "unweighted_speaker_means": means,
        "note": (
            "Repeated calls within each speaker reuse the same digit recordings and "
            "are repeated measurements, NEVER independent human speakers."
        ),
    }
