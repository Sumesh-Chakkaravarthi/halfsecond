"""Core HalfSecond simulation, audio DSP, feature extraction, and policy engine.

Designed with zero mandatory SciPy dependency so it executes cleanly under both
Python environments (NumPy 2.3 + SciPy/sklearn AND NumPy 2.5 + PyTorch/FastAPI).
When scikit-learn is importable and compatible, ExtraTreesRegressor is used;
otherwise a deterministic pure-NumPy randomized-split forest regressor provides
fast, leak-free predictions with the identical interface.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import wave

import numpy as np

from .config import (
    ENGINE_FEATURE_NAMES,
    POLICY_COLORS,
    POLICY_LABELS,
    POLICY_ORDER,
    SETTINGS,
    STARTER_EXAMPLE_DIR,
)

# Detect optional sklearn compatibility safely (avoids NumPy 1.x/2.x ABI crash & noisy stderr).
SKLEARN_AVAILABLE = False
SCIPY_AVAILABLE = False


def _probe_optional_scipy_sklearn() -> Tuple[bool, bool]:
    """Check SciPy/sklearn C-extension compatibility without polluting stderr."""
    import contextlib
    import io
    import warnings

    scipy_ok = False
    sklearn_ok = False
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        try:
            import numpy as _np
            import scipy as _sp  # type: ignore

            # Known ABI break: NumPy >= 2.3 with older SciPy (< 1.15) prints C-API errors.
            np_major = int(_np.__version__.split(".")[0])
            sp_parts = _sp.__version__.split(".")
            sp_major, sp_minor = int(sp_parts[0]), int(sp_parts[1])
            if np_major >= 2 and (sp_major, sp_minor) < (1, 14):
                return False, False
            import scipy.io.wavfile  # noqa: F401
            scipy_ok = True
        except Exception:
            return False, False
        try:
            from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor  # noqa: F401  # type: ignore
            sklearn_ok = True
        except Exception:
            sklearn_ok = False
    return scipy_ok, sklearn_ok


SCIPY_AVAILABLE, SKLEARN_AVAILABLE = _probe_optional_scipy_sklearn()
if SKLEARN_AVAILABLE:
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor  # type: ignore

SR = SETTINGS.controlled_audio.sample_rate_hz
SIZE = SETTINGS.controlled_audio.slot_samples


def stable_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax implemented purely in NumPy."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def resample_linear(x: np.ndarray, target_len: int) -> np.ndarray:
    """Pure-NumPy linear resampler preserving start and end phonemes."""
    if len(x) == target_len:
        return x.astype(np.float32, copy=False)
    src_idx = np.linspace(0.0, float(len(x) - 1), num=target_len, dtype=np.float64)
    return np.interp(src_idx, np.arange(len(x), dtype=np.float64), x).astype(np.float32)


def read_wav_pcm16(source: Path | bytes) -> Tuple[int, np.ndarray]:
    """Read mono/stereo PCM16 WAV via stdlib wave module (zero SciPy required)."""
    if isinstance(source, (bytes, bytearray)):
        stream = io.BytesIO(source)
        ctx = wave.open(stream, "rb")
    else:
        ctx = wave.open(str(source), "rb")
    with ctx as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return rate, data


def write_wav_pcm16(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode a float32 [-1, 1] mono array into PCM16 WAV bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@dataclass
class Observed:
    """Receiver-visible inputs ONLY. No ground truth or original audio allowed."""

    probs: np.ndarray   # [calls, 6, 10]
    lost: np.ndarray    # [calls, 6]
    center: np.ndarray  # [calls, 6]


@dataclass
class Hidden:
    """Offline evaluator-only ground truth and sender original predictions."""

    reference: np.ndarray      # [calls, 6]
    original_pred: np.ndarray  # [calls, 6]


def simulated(
    n: int,
    rng: np.random.Generator,
    burst_prob: float = 0.48,
    hard_source_std: float = 1.45,
    corruption_noise_scale: float = 2.6,
) -> Tuple[Observed, Hidden]:
    """Generate simulated recognition scores matching HalfSecond/engine.py.

    IMPORTANT: Scores are purely synthetic and encode a relationship between
    erasure fraction and recoverability. Never present as real-speech evidence.
    """
    y = rng.integers(10, size=(n, 6))
    margin = rng.normal(3.95, hard_source_std, size=(n, 6, 1))
    z = rng.normal(size=(n, 6, 10)) + np.eye(10)[y] * margin
    lost = rng.uniform(0.08, 0.86, (n, 6)) * (rng.random((n, 6)) < burst_prob)
    center = np.minimum(lost * rng.uniform(0.3, 2.0, lost.shape), 1.0)
    rate = (0.56 * lost + 0.44 * center)[..., None]
    degraded = (1.0 - rate) * z + rate * rng.normal(0.0, corruption_noise_scale, z.shape)
    return Observed(stable_softmax(degraded, axis=-1), lost, center), Hidden(y, z.argmax(-1))


def read_digit(path: Path) -> Tuple[np.ndarray, int]:
    """Normalize an 8 kHz mono digit clip into a fixed 500 ms (4,000 sample) slot."""
    rate, x = read_wav_pcm16(path)
    if rate != SR or x.ndim != 1 or not len(x):
        raise ValueError(f"Expected nonempty 8 kHz mono WAV: {path}")
    x = x.astype(np.float32)
    x -= x.mean()
    compressed = len(x) > SIZE
    if compressed:
        x = resample_linear(x, SIZE)
    x /= max(float(np.abs(x).max()), 1e-6)
    pad = SIZE - len(x)
    return np.pad(x, (pad // 2, pad - pad // 2)), int(compressed)


def load_fsdd_metadata_only(directory: Path) -> Dict[str, Any]:
    """Inspect external FSDD recordings folder without bundling audio files."""
    if not directory.exists():
        return {
            "present": False,
            "path": str(directory),
            "wav_count": 0,
            "speakers": [],
            "instructions": (
                "git clone --depth 1 "
                "https://github.com/Jakobovski/free-spoken-digit-dataset.git data/fsdd"
            ),
        }
    wavs = sorted(directory.glob("*.wav"))
    speakers = sorted({p.stem.split("_")[1] for p in wavs if len(p.stem.split("_")) == 3})
    return {
        "present": len(wavs) == 3000 and len(speakers) == 6,
        "path": str(directory),
        "wav_count": len(wavs),
        "speakers": speakers,
        "expected": "6 speakers × 500 WAV files (3,000 total)",
    }


def split_roles(keys: List[str], fold: int) -> Dict[str, List[str]]:
    """Deterministic 2/2/1/1 speaker-disjoint role rotation (Blueprint page 5)."""
    if len(keys) != 6 or not 0 <= fold < 6:
        raise ValueError("Choose fold 0 through 5 for a six-speaker corpus")
    ordered = sorted(keys)
    rotated = ordered[fold:] + ordered[:fold]
    return {
        "asr": rotated[:2],
        "policy": rotated[2:4],
        "dev": rotated[4:5],
        "test": rotated[5:],
    }


def compute_split_hash(train: List[str], dev: List[str], test: List[str], seed: int) -> str:
    """Compute immutable SHA-256 manifest hash for speaker-disjoint splits."""
    payload = json.dumps(
        {"train": sorted(train), "dev": sorted(dev), "test": sorted(test), "seed": int(seed)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def spectra(x: np.ndarray) -> np.ndarray:
    """Log-power spectral bands across five temporal slices (engine.py parity)."""
    frames = np.lib.stride_tricks.sliding_window_view(x, 240, axis=-1)[:, ::100]
    windowed = frames * np.hanning(240).astype(np.float32)
    power = np.abs(np.fft.rfft(windowed, axis=-1)[..., 1:]) ** 2
    bands = np.log1p(power.reshape(len(x), len(frames[0]), 24, 5).mean(-1))
    slices = [a.mean(1) for a in np.array_split(bands, 5, axis=1)]
    return np.hstack(slices + [bands.std(1), bands.max(1)]).astype(np.float32)


def channel_erase(x: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply one contiguous 20 ms-aligned zeroed burst per affected 500 ms slot."""
    n = len(x)
    length = rng.integers(2, 19, size=n) * (rng.random(n) < 0.48)
    start = rng.integers(0, 26 - length)
    frame = np.arange(25)
    mask = (frame >= start[:, None]) & (frame < (start + length)[:, None])
    damaged = np.where(np.repeat(mask, 160, axis=1), 0.0, x)
    return damaged, mask.mean(1), mask[:, 7:17].mean(1)


def fields(a: np.ndarray) -> np.ndarray:
    """Reshape [calls, 6, ...] into [calls * 2, 3, ...] (adjacent rows share a call)."""
    return a.reshape((-1, 3) + a.shape[2:])


def extract_features(view: Observed, ablation: str = "full_learned") -> np.ndarray:
    """Build 18-D receiver-only feature matrix with clean ablation toggles.

    Features per candidate digit slot:
      [0] conf, [1] gap, [2] entropy, [3] lost, [4] center, [5] (1-conf)*lost
      [6..11] min over the two neighboring slots in the same field
      [12..17] max over the two neighboring slots in the same field
    """
    p = np.sort(fields(view.probs), axis=-1)
    conf = p[:, :, -1]
    gap = conf - p[:, :, -2]
    entropy = -(p * np.log(np.clip(p, 1e-9, 1.0))).sum(-1)
    lost, center = fields(view.lost), fields(view.center)
    local = np.stack([conf, gap, entropy, lost, center, (1.0 - conf) * lost], axis=-1)
    left, right = np.roll(local, 1, axis=1), np.roll(local, 2, axis=1)
    full = np.concatenate([local, np.minimum(left, right), np.maximum(left, right)], axis=-1)

    if ablation == "no_loss_mask":
        # Remove lost, center, and unc*loss across self + neighbors
        mask_idx = [3, 4, 5, 9, 10, 11, 15, 16, 17]
        full[..., mask_idx] = 0.0
    elif ablation == "no_context":
        # Remove neighboring slot summaries
        full[..., 6:] = 0.0
    elif ablation == "no_acoustics":
        # Remove confidence, margin, entropy, and unc*loss across self + neighbors
        mask_idx = [0, 1, 2, 5, 6, 7, 8, 11, 12, 13, 14, 17]
        full[..., mask_idx] = 0.0
    return full.astype(np.float64)


def compute_labels(view: Observed, truth: Hidden) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed gain delta(w, q) = 1[F(z[w], q) = y] - 1[F(z, q) = y]."""
    raw = fields(view.probs.argmax(-1))
    ref = fields(truth.reference)
    sender = fields(truth.original_pred)
    before = np.all(raw == ref, axis=1)
    deltas = []
    for slot in range(3):
        patched = raw.copy()
        patched[:, slot] = sender[:, slot]
        deltas.append(np.all(patched == ref, axis=1).astype(np.int8) - before.astype(np.int8))
    return before, np.stack(deltas, axis=1), np.all(sender == ref, axis=1)


class _FastExtraTreeNode:
    """Lightweight randomized regression tree node for pure-NumPy ExtraTrees fallback."""

    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(
        self,
        feature: int = -1,
        threshold: float = 0.0,
        left: Optional["_FastExtraTreeNode"] = None,
        right: Optional["_FastExtraTreeNode"] = None,
        value: float = 0.0,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


class NumpyExtraTreesRegressor:
    """Deterministic pure-NumPy extremely randomized forest regressor.

    Provides leak-free nonlinear regression matching ExtraTreesRegressor's
    inductive bias when scikit-learn is unavailable or ABI-incompatible.
    """

    def __init__(
        self,
        n_estimators: int = 48,
        min_samples_leaf: int = 24,
        max_depth: int = 9,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.seed = seed
        self.trees: List[_FastExtraTreeNode] = []

    def _build_tree(
        self,
        x: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator,
        depth: int,
        k_features: int,
    ) -> _FastExtraTreeNode:
        n = len(y)
        mean_val = float(y.mean()) if n else 0.0
        if n < 2 * self.min_samples_leaf or depth >= self.max_depth:
            return _FastExtraTreeNode(value=mean_val)
        total_var = float(np.var(y))
        if total_var < 1e-8:
            return _FastExtraTreeNode(value=mean_val)

        feat_candidates = rng.choice(x.shape[1], size=k_features, replace=False)
        best_score = -1.0
        best_feat = -1
        best_thr = 0.0
        total_sum = float(y.sum())

        for feat in feat_candidates:
            col = x[:, feat]
            lo = float(col.min())
            hi = float(col.max())
            if hi - lo <= 1e-9:
                continue
            thr = float(rng.uniform(lo, hi))
            left_mask = col <= thr
            n_left = int(left_mask.sum())
            n_right = n - n_left
            if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                continue
            sum_left = float(y[left_mask].sum())
            sum_right = total_sum - sum_left
            # Variance reduction criterion (equivalent to maximizing between-group SS)
            score = (sum_left * sum_left) / n_left + (sum_right * sum_right) / n_right
            if score > best_score:
                best_score = score
                best_feat = int(feat)
                best_thr = thr

        if best_feat < 0:
            return _FastExtraTreeNode(value=mean_val)

        mask = x[:, best_feat] <= best_thr
        left = self._build_tree(x[mask], y[mask], rng, depth + 1, k_features)
        right = self._build_tree(x[~mask], y[~mask], rng, depth + 1, k_features)
        return _FastExtraTreeNode(feature=best_feat, threshold=best_thr, left=left, right=right)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NumpyExtraTreesRegressor":
        rng = np.random.default_rng(self.seed)
        k_features = max(2, int(np.sqrt(x.shape[1])))
        self.trees = [
            self._build_tree(x, y, rng, 0, k_features) for _ in range(self.n_estimators)
        ]
        return self

    def _predict_tree(self, node: _FastExtraTreeNode, x: np.ndarray, idx: np.ndarray, out: np.ndarray) -> None:
        if node.feature < 0:
            out[idx] += node.value
            return
        vals = x[idx, node.feature]
        left_mask = vals <= node.threshold
        if np.any(left_mask):
            self._predict_tree(node.left, x, idx[left_mask], out)  # type: ignore[arg-type]
        if np.any(~left_mask):
            self._predict_tree(node.right, x, idx[~left_mask], out)  # type: ignore[arg-type]

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros(len(x), dtype=np.float64)
        idx = np.arange(len(x), dtype=np.int64)
        for tree in self.trees:
            self._predict_tree(tree, x, idx, out)
        return out / float(max(len(self.trees), 1))


def train_policy(
    pair: Tuple[Observed, Hidden],
    seed: int,
    use_sklearn: bool = True,
    ablation: str = "full_learned",
) -> Tuple[Any, str]:
    """Fit a signed-gain selector on observed features only."""
    obs, truth = pair
    x = extract_features(obs, ablation=ablation)
    _, delta, _ = compute_labels(obs, truth)
    y = delta.ravel().astype(np.float64)

    if ablation == "shuffled_questions":
        rng = np.random.default_rng(seed + 777)
        perm = rng.permutation(len(delta))
        y = delta[perm].ravel().astype(np.float64)
    elif ablation == "no_query_conditioning":
        # Remove field-level specificity by averaging paired question targets within each call
        paired = delta.reshape(-1, 2, 3)
        pooled = paired.mean(axis=1, keepdims=True)
        y = np.repeat(pooled, 2, axis=1).ravel().astype(np.float64)
    elif ablation == "localization_only":
        # Binary proxy target: was this slot simply wrong in the degraded view?
        raw = fields(obs.probs.argmax(-1))
        ref = fields(truth.reference)
        y = (raw != ref).ravel().astype(np.float64)

    flat_x = x.reshape(-1, x.shape[-1])
    if use_sklearn and SKLEARN_AVAILABLE:
        model = ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=28,
            random_state=seed,
            n_jobs=1,
        ).fit(flat_x, y)
        return model, "sklearn_extra_trees"

    model = NumpyExtraTreesRegressor(
        n_estimators=48,
        min_samples_leaf=28,
        max_depth=9,
        seed=seed,
    ).fit(flat_x, y)
    return model, "numpy_extra_trees"


def score_policies(
    model: Any,
    obs: Observed,
    rng: np.random.Generator,
    ablation: str = "full_learned",
) -> Dict[str, np.ndarray]:
    """Produce candidate scores [fields, 3] for every policy using degraded view only."""
    x = extract_features(obs, ablation=ablation)
    pred = model.predict(x.reshape(-1, x.shape[-1])).reshape(-1, 3)
    full_x = extract_features(obs, ablation="full_learned")
    lost = full_x[..., 3]
    conf = full_x[..., 0]
    unc_x_loss = full_x[..., 5]

    if ablation == "no_loss_mask":
        # Without loss flags, selector cannot zero out intact digits
        learned_scores = pred
    else:
        learned_scores = np.where(lost > 0.0, pred, 0.0)

    return {
        "random": rng.random(lost.shape),
        "largest_loss": lost,
        "least_confident": 1.0 - conf,
        "loss_x_uncertainty": unc_x_loss,
        "uncertain_damaged": np.where(lost > 0.0, 1.0 - conf, -1.0),
        "learned": learned_scores,
    }


def select_action(score_matrix: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
    """Pick argmax candidate window, or -1 (skip) if max score <= threshold."""
    best = score_matrix.argmax(axis=1)
    if threshold is None:
        return best
    return np.where(score_matrix.max(axis=1) > threshold, best, -1)


def evaluate_policy(before: np.ndarray, delta: np.ndarray, choice: np.ndarray) -> Dict[str, Any]:
    """Evaluate exact match, fixes, regressions, replay rate, and per-1,000 rates."""
    n = len(before)
    change = np.where(choice < 0, 0, delta[np.arange(n), np.clip(choice, 0, 2)])
    fixed = int((change == 1).sum())
    broken = int((change == -1).sum())
    requests = int((choice >= 0).sum())
    scale = 1000.0 / max(float(n), 1.0)
    return {
        "exact_match": float((before + change).mean()),
        "fixed": fixed,
        "broken": broken,
        "requests": requests,
        "fields": int(n),
        "mean_extra_ms": float(500.0 * requests / max(float(n), 1.0)),
        "fixes_per_1000": round(fixed * scale, 2),
        "broken_per_1000": round(broken * scale, 2),
        "replay_rate": round(requests / max(float(n), 1.0), 4),
        "net_gain_per_1000": round((fixed - broken) * scale, 2),
    }


def run_experiment(
    seed: int = 42,
    n_calls: int = 600,
    cost_per_request: float = 0.025,
    burst_prob: float = 0.48,
    hard_source_std: float = 1.45,
    corruption_noise_scale: float = 2.6,
    use_sklearn: bool = True,
    ablation: str = "full_learned",
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray], str]:
    """Execute one full train/dev/test simulated experiment with locked dev thresholds."""
    rng = np.random.default_rng(seed)
    train = simulated(2 * n_calls, rng, burst_prob, hard_source_std, corruption_noise_scale)
    dev = simulated(n_calls, rng, burst_prob, hard_source_std, corruption_noise_scale)
    test = simulated(n_calls, rng, burst_prob, hard_source_std, corruption_noise_scale)

    model, backend_engine = train_policy(train, seed, use_sklearn=use_sklearn, ablation=ablation)
    eval_rng = np.random.default_rng(seed + 101)
    dev_scores = score_policies(model, dev[0], eval_rng, ablation=ablation)
    dev_before, dev_delta, _ = compute_labels(*dev)

    thresholds: Dict[str, float] = {}
    for key, score in dev_scores.items():
        grid = np.unique(np.quantile(score.max(axis=1), np.linspace(0.0, 1.0, 41)))

        def _utility(thr: float) -> Tuple[float, float]:
            m = evaluate_policy(dev_before, dev_delta, select_action(score, thr))
            return m["exact_match"] - cost_per_request * m["requests"] / len(dev_before), thr

        thresholds[key] = float(max([-2.0, *grid], key=_utility))

    test_scores = score_policies(model, test[0], eval_rng, ablation=ablation)
    forced = {k: select_action(v) for k, v in test_scores.items()}
    optional = {k: select_action(v, thresholds[k]) for k, v in test_scores.items()}

    before, delta, full = compute_labels(*test)
    forced_metrics = {k: evaluate_policy(before, delta, v) for k, v in forced.items()}
    optional_metrics = {k: evaluate_policy(before, delta, v) for k, v in optional.items()}

    arrays: Dict[str, np.ndarray] = {
        "before": before,
        "delta": delta,
        "original": full,
        "received": fields(test[0].probs.argmax(-1)),
        "lost": fields(test[0].lost),
        "center": fields(test[0].center),
        "sender_prediction": fields(test[1].original_pred),
        "reference": fields(test[1].reference),
        "predicted_gain": test_scores["learned"],
        "score_loss_x_uncertainty": test_scores["loss_x_uncertainty"],
        "score_largest_loss": test_scores["largest_loss"],
        "score_least_confident": test_scores["least_confident"],
    }
    for k, v in forced.items():
        arrays[f"forced_{k}"] = v
    for k, v in optional.items():
        arrays[f"optional_{k}"] = v

    meta = build_experiment_meta(
        seed=seed,
        cost_per_request=cost_per_request,
        before=float(before.mean()),
        all_three_original=float(full.mean()),
        oracle_optional=float((before + np.maximum(0, delta.max(axis=1))).mean()),
        thresholds=thresholds,
        forced=forced_metrics,
        optional=optional_metrics,
        arrays=arrays,
        mode="SIMULATED SCORES ONLY. No speech or real ASR evidence.",
    )
    return meta, arrays, backend_engine


def compute_dual_stats(arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Compute paired dual-fixable metrics (Blueprint page 7)."""
    delta = arrays["delta"]
    n_calls = len(delta) // 2
    learned = arrays["forced_learned"]
    rule = arrays["forced_loss_x_uncertainty"]
    eligible = 0
    learned_both = 0
    rule_both = 0
    for i in range(n_calls):
        d0, d1 = delta[2 * i], delta[2 * i + 1]
        if (d0.max() == 1) and (d1.max() == 1):
            eligible += 1
            if d0[learned[2 * i]] == 1 and d1[learned[2 * i + 1]] == 1:
                learned_both += 1
            if d0[rule[2 * i]] == 1 and d1[rule[2 * i + 1]] == 1:
                rule_both += 1
    return {
        "dual_eligible_calls": eligible,
        "dual_learned_both_fixed": learned_both,
        "dual_rule_both_fixed": rule_both,
        "dual_learned_rate": round(learned_both / max(eligible, 1), 4),
        "dual_rule_rate": round(rule_both / max(eligible, 1), 4),
    }


def enrich_policy_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure every PolicyMetrics object includes per-1,000 rates and replay_rate."""
    out: Dict[str, Any] = {}
    for key, val in metrics.items():
        fields_n = max(int(val.get("fields", 1)), 1)
        scale = 1000.0 / float(fields_n)
        fixed = int(val["fixed"])
        broken = int(val["broken"])
        requests = int(val["requests"])
        out[key] = {
            "exact_match": float(val["exact_match"]),
            "fixed": fixed,
            "broken": broken,
            "requests": requests,
            "fields": fields_n,
            "mean_extra_ms": float(val["mean_extra_ms"]),
            "fixes_per_1000": round(fixed * scale, 2),
            "broken_per_1000": round(broken * scale, 2),
            "replay_rate": round(requests / float(fields_n), 4),
            "net_gain_per_1000": round((fixed - broken) * scale, 2),
        }
    return out


def build_experiment_meta(
    seed: int,
    cost_per_request: float,
    before: float,
    all_three_original: float,
    oracle_optional: float,
    thresholds: Dict[str, float],
    forced: Dict[str, Any],
    optional: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    mode: str,
    evidence_level: str = "SIMULATED",
) -> Dict[str, Any]:
    """Package normalized experiment metadata for API responses."""
    total_fields = int(len(arrays["before"]))
    dual = compute_dual_stats(arrays)
    return {
        "seed": int(seed),
        "cost_per_request": float(cost_per_request),
        "before": float(before),
        "all_three_original": float(all_three_original),
        "oracle_optional": float(oracle_optional),
        "mode": mode,
        "evidence_level": evidence_level,
        "thresholds": {k: float(v) for k, v in thresholds.items()},
        "forced": enrich_policy_metrics(forced),
        "optional": enrich_policy_metrics(optional),
        "total_calls": total_fields // 2,
        "total_fields": total_fields,
        **dual,
        "feature_names": list(ENGINE_FEATURE_NAMES),
        "policy_order": list(POLICY_ORDER),
        "policy_labels": dict(POLICY_LABELS),
        "policy_colors": dict(POLICY_COLORS),
    }


def load_starter_snapshot() -> Tuple[Dict[str, Any], Dict[str, np.ndarray], List[Dict[str, float]], bool]:
    """Load the authentic HalfSecond/example/ snapshot generated by the starter package."""
    metrics_path = STARTER_EXAMPLE_DIR / "metrics.json"
    cases_path = STARTER_EXAMPLE_DIR / "cases.npz"
    seeds_path = STARTER_EXAMPLE_DIR / "simulated_seeds.json"

    if metrics_path.exists() and cases_path.exists():
        raw_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        with np.load(cases_path, allow_pickle=False) as npz:
            arrays = {k: np.array(npz[k]) for k in npz.files}
        seeds_data: List[Dict[str, float]] = []
        if seeds_path.exists():
            seeds_data = json.loads(seeds_path.read_text(encoding="utf-8"))
        meta = build_experiment_meta(
            seed=int(raw_metrics["seed"]),
            cost_per_request=float(raw_metrics["cost_per_request"]),
            before=float(raw_metrics["before"]),
            all_three_original=float(raw_metrics["all_three_original"]),
            oracle_optional=float(raw_metrics["oracle_optional"]),
            thresholds=raw_metrics["thresholds"],
            forced=raw_metrics["forced"],
            optional=raw_metrics["optional"],
            arrays=arrays,
            mode=str(raw_metrics.get("mode", "SIMULATED SCORES ONLY.")),
            evidence_level="SIMULATED",
        )
        return meta, arrays, seeds_data, True

    # Fallback: regenerate deterministically if starter snapshot is absent.
    meta, arrays, _ = run_experiment(seed=42, n_calls=600, use_sklearn=False)
    seeds_data = []
    for s in range(42, 52):
        m, _, _ = run_experiment(seed=s, n_calls=600, use_sklearn=False)
        seeds_data.append(
            {k: float(v["exact_match"]) for k, v in m["forced"].items()} | {"seed": s}
        )
    return meta, arrays, seeds_data, False


def format_question_case(arrays: Dict[str, np.ndarray], row: int) -> Dict[str, Any]:
    """Serialize one question row (order or gate) with diagnostic flags."""
    call_idx = row // 2
    field_idx = row % 2
    delta = arrays["delta"][row].astype(int).tolist()
    learned_idx = int(arrays["forced_learned"][row])
    rule_idx = int(arrays["forced_loss_x_uncertainty"][row])
    opt_idx = int(arrays["optional_learned"][row])
    oracle_gain = max(0, max(delta))
    oracle_choice = int(np.argmax(delta)) if max(delta) > 0 else -1
    before_ok = bool(arrays["before"][row])
    learned_out = int(delta[learned_idx])
    rule_out = int(delta[rule_idx])

    flags: List[str] = []
    if learned_idx != rule_idx:
        flags.append("differ")
    if learned_out < 1 and (1 in delta):
        flags.append("fail")
    if learned_out == -1:
        flags.append("harm")
    if learned_out == 1:
        flags.append("fixed")
    if opt_idx == -1:
        flags.append("skip")
    if (not before_ok) and max(delta) <= 0:
        flags.append("irreparable")

    center_arr = arrays.get("center")
    return {
        "row_index": int(row),
        "call_index": int(call_idx),
        "field_index": int(field_idx),
        "field_name": "order" if field_idx == 0 else "gate",
        "time_range_label": "0.0 – 1.5 s" if field_idx == 0 else "1.5 – 3.0 s",
        "received": arrays["received"][row].astype(int).tolist(),
        "reference": arrays["reference"][row].astype(int).tolist(),
        "sender_prediction": arrays["sender_prediction"][row].astype(int).tolist(),
        "lost": [round(float(v), 4) for v in arrays["lost"][row]],
        "center": [round(float(v), 4) for v in center_arr[row]] if center_arr is not None else None,
        "predicted_gain": [round(float(v), 4) for v in arrays["predicted_gain"][row]],
        "delta": delta,
        "before_correct": before_ok,
        "original_all_correct": bool(arrays["original"][row]),
        "forced_learned": learned_idx,
        "optional_learned": opt_idx,
        "forced_loss_x_uncertainty": rule_idx,
        "forced_largest_loss": int(arrays["forced_largest_loss"][row]) if "forced_largest_loss" in arrays else None,
        "forced_least_confident": int(arrays["forced_least_confident"][row]) if "forced_least_confident" in arrays else None,
        "forced_random": int(arrays["forced_random"][row]) if "forced_random" in arrays else None,
        "oracle_choice": oracle_choice,
        "oracle_gain": int(oracle_gain),
        "learned_outcome": learned_out,
        "rule_outcome": rule_out,
        "flags": flags,
    }


def query_paired_calls(
    arrays: Dict[str, np.ndarray],
    filter_mode: str = "all",
    offset: int = 0,
    limit: int = 40,
) -> Dict[str, Any]:
    """Filter paired calls identically to HalfSecond/template.html plus extended filters."""
    n_calls = len(arrays["before"]) // 2
    counts: Dict[str, int] = {k: 0 for k in ("all", "differ", "fail", "harm", "dual", "fixed", "skip")}
    matched: List[int] = []

    delta = arrays["delta"]
    learned = arrays["forced_learned"]
    rule = arrays["forced_loss_x_uncertainty"]
    opt = arrays["optional_learned"]

    for i in range(n_calls):
        r0, r1 = 2 * i, 2 * i + 1
        differ = (learned[r0] != rule[r0]) or (learned[r1] != rule[r1])
        fail = (delta[r0, learned[r0]] < 1 and 1 in delta[r0]) or (
            delta[r1, learned[r1]] < 1 and 1 in delta[r1]
        )
        harm = (delta[r0, learned[r0]] == -1) or (delta[r1, learned[r1]] == -1)
        dual = (1 in delta[r0]) and (1 in delta[r1])
        fixed = (delta[r0, learned[r0]] == 1) or (delta[r1, learned[r1]] == 1)
        skip = (opt[r0] == -1) or (opt[r1] == -1)

        counts["all"] += 1
        if differ:
            counts["differ"] += 1
        if fail:
            counts["fail"] += 1
        if harm:
            counts["harm"] += 1
        if dual:
            counts["dual"] += 1
        if fixed:
            counts["fixed"] += 1
        if skip:
            counts["skip"] += 1

        include = (
            filter_mode == "all"
            or (filter_mode == "differ" and differ)
            or (filter_mode == "fail" and fail)
            or (filter_mode == "harm" and harm)
            or (filter_mode == "dual" and dual)
            or (filter_mode == "fixed" and fixed)
            or (filter_mode == "skip" and skip)
        )
        if include:
            matched.append(i)

    slice_ids = matched[offset : offset + limit]
    items = []
    for i in slice_ids:
        order = format_question_case(arrays, 2 * i)
        gate = format_question_case(arrays, 2 * i + 1)
        d0, d1 = order["delta"], gate["delta"]
        dual_fixable = (1 in d0) and (1 in d1)
        items.append(
            {
                "call_index": i,
                "order": order,
                "gate": gate,
                "dual_fixable": dual_fixable,
                "disjoint_repair_required": dual_fixable,
                "any_harm_by_learned": (order["learned_outcome"] == -1) or (gate["learned_outcome"] == -1),
                "any_miss_by_learned": ("fail" in order["flags"]) or ("fail" in gate["flags"]),
                "any_disagree": ("differ" in order["flags"]) or ("differ" in gate["flags"]),
                "evidence_level": "SIMULATED",
            }
        )

    return {
        "filter_mode": filter_mode,
        "total_calls": n_calls,
        "matched_calls": len(matched),
        "offset": offset,
        "limit": limit,
        "call_indices": matched[:200],
        "items": items,
        "counts_by_filter": counts,
        "evidence_level": "SIMULATED",
    }
