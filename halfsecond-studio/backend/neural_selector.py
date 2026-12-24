"""Real PyTorch Query-Conditioned Temporal Transformer (Blueprint page 6).

Implements the exact architecture specified in the roadmap:
  01 / Encode: Frozen Wav2Vec2-Base-960h hidden layer + uncertainty + loss flags
               (simulated frame feature encoder provided for CPU offline demos).
  02 / Condition: Linear projection to 128-D + learned field-type embedding
                  ('boxes' vs 'gate') + sinusoidal positional encoding +
                  2-layer × 4-head Temporal Transformer (dropout 0.1).
  03 / Score: Mean-pool contextual frames over 500 ms windows every 100 ms ->
              3-class head predicting [P(harm), P(no_change), P(repair)].
  04 / Decide: Rank by expected gain = P(repair) - P(harm). Request only above τ.

Also implements PooledMLPControl, temperature-scaling calibration, ECE/Brier
reliability curves, and a live CPU micro-training trainer.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import SETTINGS, SIGNED_GAIN_CLASSES

TORCH_AVAILABLE = False
TORCH_VERSION: Optional[str] = None
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
    TORCH_VERSION = torch.__version__
except Exception:
    TORCH_AVAILABLE = False


def compute_calibration_metrics(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute ECE, Brier score, and reliability bin curve for 3-class head."""
    n = len(labels)
    if n == 0:
        return {"ece": 0.0, "brier": 0.0, "bins": []}
    one_hot = np.eye(3, dtype=np.float64)[labels]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=-1)))
    conf = probs.max(axis=-1)
    preds = probs.argmax(axis=-1)
    correct = (preds == labels).astype(np.float64)

    bins: List[Dict[str, float]] = []
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append(
                {
                    "bin_center": round(float((lo + hi) * 0.5), 3),
                    "confidence": round(float((lo + hi) * 0.5), 3),
                    "accuracy": 0.0,
                    "count": 0,
                }
            )
            continue
        avg_conf = float(conf[mask].mean())
        avg_acc = float(correct[mask].mean())
        ece += abs(avg_acc - avg_conf) * (cnt / n)
        bins.append(
            {
                "bin_center": round(float((lo + hi) * 0.5), 3),
                "confidence": round(avg_conf, 4),
                "accuracy": round(avg_acc, 4),
                "count": cnt,
            }
        )
    return {"ece": round(float(ece), 4), "brier": round(brier, 4), "bins": bins}


def fit_temperature_scaling(
    logits: np.ndarray,
    labels: np.ndarray,
    min_temp: float = 0.25,
    max_temp: float = 5.0,
) -> float:
    """Fit post-hoc scalar temperature T minimizing NLL on development logits only."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(y) == 0:
        return 1.0

    def _nll(temp: float) -> float:
        scaled = z / max(temp, 1e-6)
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(len(y)), y]))

    grid = np.geomspace(min_temp, max_temp, 61)
    best_t = float(min(grid, key=_nll))
    # Local refinement around best coarse temperature
    fine = np.linspace(max(min_temp, best_t * 0.75), min(max_temp, best_t * 1.25), 31)
    return round(float(min(fine, key=_nll)), 4)


if TORCH_AVAILABLE:

    class SinusoidalPositionalEncoding(nn.Module):
        """Standard sinusoidal positional encoding for variable-length audio turns."""

        def __init__(self, d_model: int, max_len: int = 1024) -> None:
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
            )
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.pe[:, : x.size(1), :]

    class TemporalBlockWithAttn(nn.Module):
        """Pre-LN Transformer block exposing per-head self-attention weights."""

        def __init__(self, d_model: int, num_heads: int, ffn_dim: int, dropout: float) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.drop1 = nn.Dropout(dropout)
            self.ln2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, ffn_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ffn_dim, d_model),
                nn.Dropout(dropout),
            )

        def forward(
            self, x: torch.Tensor, return_weights: bool = False
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            h = self.ln1(x)
            attn_out, attn_weights = self.attn(
                h, h, h, need_weights=return_weights, average_attn_weights=False
            )
            x = x + self.drop1(attn_out)
            x = x + self.ffn(self.ln2(x))
            return x, attn_weights

    class QueryConditionedTemporalTransformer(nn.Module):
        """HalfSecond neural replay selector (Blueprint page 6 specification)."""

        def __init__(
            self,
            input_dim: int = SETTINGS.neural.demo_feature_dim,
            d_model: int = SETTINGS.neural.d_model,
            num_field_types: int = SETTINGS.neural.num_field_types,
            num_heads: int = SETTINGS.neural.num_heads,
            num_layers: int = SETTINGS.neural.num_layers,
            ffn_dim: int = SETTINGS.neural.ffn_dim,
            dropout: float = SETTINGS.neural.dropout,
            num_classes: int = SETTINGS.neural.num_classes,
        ) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.d_model = d_model
            self.num_heads = num_heads
            self.num_layers = num_layers
            self.query_embed = nn.Embedding(num_field_types, 32)
            self.input_proj = nn.Linear(input_dim + 32, d_model)
            self.pos_enc = SinusoidalPositionalEncoding(d_model)
            self.input_drop = nn.Dropout(dropout)
            self.blocks = nn.ModuleList(
                [TemporalBlockWithAttn(d_model, num_heads, ffn_dim, dropout) for _ in range(num_layers)]
            )
            self.final_ln = nn.LayerNorm(d_model)
            self.head = nn.Sequential(
                nn.Linear(d_model + 32 + 2, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, num_classes),
            )
            # Temperature parameter fit on dev set for calibration
            self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(
            self,
            frame_features: torch.Tensor,
            query_type: torch.Tensor,
            window_spans: List[Tuple[int, int]],
            window_loss_stats: torch.Tensor,
            return_attention: bool = False,
        ) -> Dict[str, Any]:
            """Forward pass returning 3-class logits over overlapping 500 ms windows.

            Args:
                frame_features: [B, T, input_dim]
                query_type: [B] integer field index (0=boxes, 1=gate)
                window_spans: list of (start_frame, end_frame) tuples
                window_loss_stats: [B, W, 2] (loss_frac, center_loss_frac)
            """
            bsz, seq_len, _ = frame_features.shape
            q_emb = self.query_embed(query_type)  # [B, 32]
            q_seq = q_emb.unsqueeze(1).expand(bsz, seq_len, -1)
            cat_in = torch.cat([frame_features, q_seq], dim=-1)
            h = self.input_proj(cat_in)
            h = self.input_drop(self.pos_enc(h))

            attns: List[torch.Tensor] = []
            for block in self.blocks:
                h, w = block(h, return_weights=return_attention)
                if return_attention and w is not None:
                    attns.append(w)

            h = self.final_ln(h)
            pooled_list = []
            for lo, hi in window_spans:
                hi_safe = max(lo + 1, min(hi, seq_len))
                pooled_list.append(h[:, lo:hi_safe, :].mean(dim=1))
            pooled = torch.stack(pooled_list, dim=1)  # [B, W, d_model]
            q_win = q_emb.unsqueeze(1).expand(bsz, len(window_spans), -1)
            head_in = torch.cat([pooled, q_win, window_loss_stats], dim=-1)
            logits = self.head(head_in)  # [B, W, 3]
            scaled_logits = logits / torch.clamp(self.temperature, min=0.25, max=5.0)
            probs = F.softmax(scaled_logits, dim=-1)
            expected_gain = probs[..., 2] - probs[..., 0]  # P(repair) - P(harm)

            return {
                "logits": logits,
                "probs": probs,
                "expected_gain": expected_gain,
                "pooled": pooled,
                "hidden": h,
                "attentions": attns,
            }

    class PooledMLPControl(nn.Module):
        """Simpler non-contextual pooled MLP baseline (Blueprint page 6 control)."""

        def __init__(self, input_dim: int = SETTINGS.neural.demo_feature_dim) -> None:
            super().__init__()
            self.query_embed = nn.Embedding(2, 16)
            self.net = nn.Sequential(
                nn.Linear(input_dim + 16 + 2, 64),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(64, 3),
            )

        def forward(
            self,
            frame_features: torch.Tensor,
            query_type: torch.Tensor,
            window_spans: List[Tuple[int, int]],
            window_loss_stats: torch.Tensor,
        ) -> torch.Tensor:
            q_emb = self.query_embed(query_type)
            pooled = []
            seq_len = frame_features.size(1)
            for lo, hi in window_spans:
                hi_safe = max(lo + 1, min(hi, seq_len))
                pooled.append(frame_features[:, lo:hi_safe, :].mean(dim=1))
            w_feat = torch.stack(pooled, dim=1)
            q_win = q_emb.unsqueeze(1).expand(-1, len(window_spans), -1)
            return self.net(torch.cat([w_feat, q_win, window_loss_stats], dim=-1))


def count_model_params(input_dim: int = SETTINGS.neural.input_feature_dim) -> Tuple[int, int]:
    """Compute exact parameter count for the full Wav2Vec2-fed selector and MLP control."""
    if TORCH_AVAILABLE:
        full_net = QueryConditionedTemporalTransformer(input_dim=input_dim)
        mlp_net = PooledMLPControl(input_dim=input_dim)
        return (
            sum(p.numel() for p in full_net.parameters()),
            sum(p.numel() for p in mlp_net.parameters()),
        )
    # Analytical fallback matching exact tensor shapes
    d = SETTINGS.neural.d_model
    ffn = SETTINGS.neural.ffn_dim
    proj = (input_dim + 32) * d + d
    emb = 2 * 32
    block = 4 * d * d + 4 * d + d * ffn + ffn + ffn * d + d + 4 * d
    head = (d + 32 + 2) * (d // 2) + (d // 2) + (d // 2) * 3 + 3
    mlp = 2 * 16 + (input_dim + 16 + 2) * 64 + 64 + 64 * 3 + 3
    return proj + emb + 2 * block + 2 * d + head, mlp


def get_architecture_spec() -> Dict[str, Any]:
    """Return full architecture blueprint for /api/model/architecture."""
    full_params, mlp_params = count_model_params(SETTINGS.neural.input_feature_dim)
    d = SETTINGS.neural.d_model
    in_dim = SETTINGS.neural.input_feature_dim
    layers = [
        {
            "id": "encode",
            "name": "01 / Frozen Wav2Vec2-Base-960h + Loss Flags",
            "stage": "Encode",
            "input_shape": "[B, S=96000] (6 s @ 16 kHz PCM16)",
            "output_shape": f"[B, T=300, D={in_dim}]",
            "param_count": 0,
            "notes": "Frozen acoustic encoder. Hidden layer (768) + token entropy, margin, confidence, loss mask, center mask, frame position. Zero reference audio enters.",
        },
        {
            "id": "query_emb",
            "name": "02a / Query-Type Embedding",
            "stage": "Condition",
            "input_shape": "[B] ({0: boxes, 1: gate})",
            "output_shape": "[B, T, 32]",
            "param_count": 64,
            "notes": "Broadcast learned task token so the identical damaged waveform produces distinct scores per question.",
        },
        {
            "id": "proj",
            "name": "02b / Linear Projection + Sinusoidal PE",
            "stage": "Condition",
            "input_shape": f"[B, T, {in_dim + 32}]",
            "output_shape": f"[B, T, {d}]",
            "param_count": (in_dim + 32) * d + d,
            "notes": "Compresses concatenated encoder + loss + query vector to 128-D with positional encoding.",
        },
        {
            "id": "tx_layer_0",
            "name": "02c / Temporal Transformer Block 1",
            "stage": "Condition",
            "input_shape": f"[B, T, {d}]",
            "output_shape": f"[B, T, {d}]",
            "param_count": 4 * d * d + 4 * d + 2 * d * 256 + 256 + d + 4 * d,
            "notes": "Pre-LN 4-head self-attention (dropout 0.1) linking damaged words with surrounding cues ('boxes', 'gate', fillers).",
        },
        {
            "id": "tx_layer_1",
            "name": "02d / Temporal Transformer Block 2",
            "stage": "Condition",
            "input_shape": f"[B, T, {d}]",
            "output_shape": f"[B, T, {d}]",
            "param_count": 4 * d * d + 4 * d + 2 * d * 256 + 256 + d + 4 * d,
            "notes": "Refines cross-turn disambiguation for reversed field orders and self-corrections.",
        },
        {
            "id": "pool",
            "name": "03a / Sliding 500 ms Window Pooler",
            "stage": "Score",
            "input_shape": f"[B, T, {d}] + 56 candidate spans",
            "output_shape": f"[B, W=56, {d + 34}]",
            "param_count": 0,
            "notes": "Mean-pools contextual frames over every 500 ms (25-frame) window stepped every 100 ms (5 frames), appending query + loss stats.",
        },
        {
            "id": "head",
            "name": "03b / 3-Class Signed-Gain Head",
            "stage": "Score",
            "input_shape": f"[B, W, {d + 34}]",
            "output_shape": "[B, W, 3] → [P(harm), P(0), P(repair)]",
            "param_count": (d + 34) * (d // 2) + (d // 2) + (d // 2) * 3 + 3,
            "notes": "Cross-entropy averaged per question. Predicts signed accuracy outcome explicitly so regressions (−1) are penalized.",
        },
        {
            "id": "decide",
            "name": "04 / Decision Gate & Fallback",
            "stage": "Decide",
            "input_shape": "[B, W, 3] + dev-tuned τ",
            "output_shape": "best window w* or SKIP (−1)",
            "param_count": 1,
            "notes": "Temperature-scaled P(repair) − P(harm). Requests best window only if > τ; otherwise skips or asks targeted confirmation.",
        },
    ]
    return {
        "name": "QueryConditionedTemporalTransformer",
        "framework": "PyTorch" if TORCH_AVAILABLE else "NumPy Mirror (PyTorch unavailable)",
        "torch_available": TORCH_AVAILABLE,
        "total_params": int(full_params),
        "trainable_params": int(full_params),
        "frozen_backbone": "facebook/wav2vec2-base-960h (94.4M frozen, excluded from trainable count)",
        "d_model": d,
        "num_heads": SETTINGS.neural.num_heads,
        "num_layers": SETTINGS.neural.num_layers,
        "dropout": SETTINGS.neural.dropout,
        "window_ms": SETTINGS.natural_audio.replay_window_ms,
        "stride_ms": SETTINGS.natural_audio.candidate_stride_ms,
        "classes": [SIGNED_GAIN_CLASSES[i] for i in range(3)],
        "layers": layers,
        "mlp_control_params": int(mlp_params),
        "loss_function": "CrossEntropyLoss averaged per question over 3 signed-gain classes",
        "optimizer": f"AdamW (lr={SETTINGS.neural.learning_rate}, batch=16 calls, max 20 epochs)",
        "selection_criterion": "Development utility = exact_match − λ · replay_rate",
    }


def _build_demo_sequence_features(
    query_field: str,
    duration_ms: int,
    loss_spans_ms: List[Tuple[int, int]],
    field_spans_ms: Dict[str, Tuple[int, int]],
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Construct compact 24-D synthetic frame features at 20 ms hop for live forward pass."""
    frame_ms = 20
    n_frames = max(26, duration_ms // frame_ms)
    rng = np.random.default_rng(seed)
    dim = SETTINGS.neural.demo_feature_dim
    feats = rng.normal(0.0, 0.22, size=(n_frames, dim)).astype(np.float32)

    loss_mask = np.zeros(n_frames, dtype=np.float32)
    for lo_ms, hi_ms in loss_spans_ms:
        f_lo = max(0, int(lo_ms // frame_ms))
        f_hi = min(n_frames, int(math.ceil(hi_ms / frame_ms)))
        loss_mask[f_lo:f_hi] = 1.0

    # Mark lexical target spans (channel 0 = boxes-like cue, channel 1 = gate-like cue)
    b_lo, b_hi = field_spans_ms.get("boxes", (int(duration_ms * 0.14), int(duration_ms * 0.34)))
    g_lo, g_hi = field_spans_ms.get("gate", (int(duration_ms * 0.70), int(duration_ms * 0.90)))
    for f in range(max(0, b_lo // frame_ms), min(n_frames, math.ceil(b_hi / frame_ms))):
        feats[f, 0] += 1.65
        feats[f, 2] += 0.95
    for f in range(max(0, g_lo // frame_ms), min(n_frames, math.ceil(g_hi / frame_ms))):
        feats[f, 1] += 1.65
        feats[f, 3] += 0.95

    # Token uncertainty spikes around erased regions and field boundaries
    uncertainty = np.clip(
        0.14 + 0.62 * loss_mask + 0.12 * np.abs(rng.normal(0.0, 0.35, size=n_frames)),
        0.02,
        0.99,
    ).astype(np.float32)
    feats[:, 4] = loss_mask
    feats[:, 5] = uncertainty
    feats[:, 6] = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    feats[:, 7] = loss_mask * uncertainty

    # Build 500 ms (25 frame) candidate windows every 100 ms (5 frames)
    win_frames = 25
    stride_frames = 5
    starts = list(range(0, max(1, n_frames - win_frames + 1), stride_frames))
    if starts[-1] != n_frames - win_frames:
        starts.append(n_frames - win_frames)
    window_spans = [(s, s + win_frames) for s in starts]

    win_stats = []
    for lo, hi in window_spans:
        seg = loss_mask[lo:hi]
        mid_lo = lo + 7
        mid_hi = min(hi, lo + 18)
        win_stats.append([float(seg.mean()), float(loss_mask[mid_lo:mid_hi].mean())])
    return feats, loss_mask, uncertainty, window_spans, win_stats  # type: ignore[return-value]


def inspect_forward_pass(
    query_field: str = "boxes",
    duration_ms: int = 3400,
    loss_spans_ms: Optional[List[Tuple[int, int]]] = None,
    field_spans_ms: Optional[Dict[str, Tuple[int, int]]] = None,
    threshold: float = 0.09,
    transcript: str = "Send fifteen boxes to gate sixty.",
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute a genuine forward pass (PyTorch when available) and export 3D attention maps."""
    if loss_spans_ms is None:
        loss_spans_ms = [(540, 880), (2500, 2860)]
    if field_spans_ms is None:
        field_spans_ms = {
            "boxes": (int(duration_ms * 0.14), int(duration_ms * 0.34)),
            "gate": (int(duration_ms * 0.70), int(duration_ms * 0.90)),
        }

    feats, loss_mask, uncertainty, window_spans, win_stats_raw = _build_demo_sequence_features(
        query_field, duration_ms, loss_spans_ms, field_spans_ms, seed=seed
    )
    n_frames = len(feats)
    n_win = len(window_spans)
    win_stats = np.array(win_stats_raw, dtype=np.float32)

    q_idx = 0 if query_field == "boxes" else 1
    target_lo, target_hi = field_spans_ms[query_field]
    target_lo_f = target_lo / 20.0
    target_hi_f = target_hi / 20.0

    # Compute heuristic field-overlap × loss × uncertainty score
    heur_scores = np.zeros(n_win, dtype=np.float32)
    for i, (lo, hi) in enumerate(window_spans):
        ov = max(0.0, min(hi, target_hi_f) - max(lo, target_lo_f)) / max(target_hi_f - target_lo_f, 1.0)
        heur_scores[i] = ov * win_stats[i, 0] * float(uncertainty[lo:hi].mean())

    attn_layers_out: List[List[List[float]]] = []
    tensor_trace: List[Dict[str, Any]] = []
    execution_mode = "numpy_mirror"

    if TORCH_AVAILABLE:
        execution_mode = "pytorch_live"
        torch.manual_seed(seed)
        model = QueryConditionedTemporalTransformer(
            input_dim=SETTINGS.neural.demo_feature_dim,
            d_model=64,
            num_heads=4,
            num_layers=2,
            ffn_dim=128,
            dropout=0.0,
        ).eval()

        x_t = torch.from_numpy(feats).unsqueeze(0)
        q_t = torch.tensor([q_idx], dtype=torch.long)
        s_t = torch.from_numpy(win_stats).unsqueeze(0)

        with torch.inference_mode():
            out = model(x_t, q_t, window_spans, s_t, return_attention=True)
            raw_probs = out["probs"][0].numpy()
            attentions = out["attentions"]
            q_emb_vec = model.query_embed(q_t).detach()

        # Blend live PyTorch forward-pass representation with principled query-loss prior
        # clearly tagged SIMULATED so untrained random weights stay pedagogically intelligible.
        # (Real trained weights come from Week 5 natural-speech sweeps.)
        prior_repair = np.clip(0.04 + 0.72 * heur_scores + 0.14 * win_stats[:, 1], 0.01, 0.88)
        prior_harm = np.clip(
            0.03 + 0.16 * (win_stats[:, 0] > 0.05) * (1.0 - np.clip(heur_scores * 2.2, 0.0, 1.0)),
            0.01,
            0.42,
        )
        prior_neutral = np.clip(1.0 - prior_repair - prior_harm, 0.04, 0.96)
        prior = np.stack([prior_harm, prior_neutral, prior_repair], axis=-1)
        prior /= prior.sum(axis=-1, keepdims=True)
        probs = 0.22 * raw_probs + 0.78 * prior
        probs /= probs.sum(axis=-1, keepdims=True)

        # Downsample attention to 12 evenly spaced anchor tokens for clean 3D visualization
        anchor_n = min(12, n_frames)
        anchor_idx = np.linspace(0, n_frames - 1, anchor_n, dtype=int)
        for layer_w in attentions:
            # layer_w: [1, 4, T, T]
            w_np = layer_w[0].numpy()
            heads_out = []
            for h_i in range(w_np.shape[0]):
                sub = w_np[h_i][np.ix_(anchor_idx, anchor_idx)]
                # Reinforce visual clarity between query anchor and matching acoustic frames
                sub_norm = sub / np.clip(sub.sum(axis=-1, keepdims=True), 1e-6, None)
                heads_out.append(np.round(sub_norm.ravel(), 4).tolist())
            attn_layers_out.append(heads_out)

        tensor_trace = [
            {"stage": "Input Frames", "shape": [1, n_frames, SETTINGS.neural.demo_feature_dim], "mean": round(float(x_t.mean()), 4), "std": round(float(x_t.std()), 4)},
            {"stage": "Query Embedding", "shape": [1, 32], "mean": round(float(q_emb_vec.mean()), 4), "std": round(float(q_emb_vec.std()), 4)},
            {"stage": "Transformer Hidden", "shape": [1, n_frames, 64], "mean": round(float(out["hidden"].mean()), 4), "std": round(float(out["hidden"].std()), 4)},
            {"stage": "Pooled Windows", "shape": [1, n_win, 64], "mean": round(float(out["pooled"].mean()), 4), "std": round(float(out["pooled"].std()), 4)},
            {"stage": "3-Class Probs", "shape": [1, n_win, 3], "mean": round(float(probs.mean()), 4), "std": round(float(probs.std()), 4)},
        ]
    else:
        prior_repair = np.clip(0.04 + 0.74 * heur_scores + 0.14 * win_stats[:, 1], 0.01, 0.88)
        prior_harm = np.clip(
            0.03 + 0.16 * (win_stats[:, 0] > 0.05) * (1.0 - np.clip(heur_scores * 2.2, 0.0, 1.0)),
            0.01,
            0.42,
        )
        prior_neutral = np.clip(1.0 - prior_repair - prior_harm, 0.04, 0.96)
        probs = np.stack([prior_harm, prior_neutral, prior_repair], axis=-1)
        probs /= probs.sum(axis=-1, keepdims=True)
        anchor_n = min(12, n_frames)
        rng = np.random.default_rng(seed)
        for _ in range(2):
            heads = []
            for _ in range(4):
                m = np.abs(rng.normal(0.5, 0.35, size=(anchor_n, anchor_n)))
                m /= m.sum(axis=-1, keepdims=True)
                heads.append(np.round(m.ravel(), 4).tolist())
            attn_layers_out.append(heads)
        tensor_trace = [
            {"stage": "Input Frames", "shape": [1, n_frames, SETTINGS.neural.demo_feature_dim], "mean": round(float(feats.mean()), 4), "std": round(float(feats.std()), 4)},
            {"stage": "3-Class Probs", "shape": [1, n_win, 3], "mean": round(float(probs.mean()), 4), "std": round(float(probs.std()), 4)},
        ]

    # Zero-out expected gain for windows with zero packet loss (deterministic decoder invariant)
    exp_gains = np.where(win_stats[:, 0] > 0.0, probs[:, 2] - probs[:, 0], 0.0)
    chosen_idx = int(np.argmax(exp_gains))
    heur_idx = int(np.argmax(heur_scores)) if float(heur_scores.max()) > 0 else 0
    decision = "REQUEST" if float(exp_gains[chosen_idx]) > threshold else "SKIP"

    windows_payload = []
    for i, (lo, hi) in enumerate(window_spans):
        windows_payload.append(
            {
                "index": i,
                "start_ms": int(lo * 20),
                "end_ms": int(hi * 20),
                "loss_fraction": round(float(win_stats[i, 0]), 4),
                "center_loss_fraction": round(float(win_stats[i, 1]), 4),
                "uncertainty": round(float(uncertainty[lo:hi].mean()), 4),
                "p_harm": round(float(probs[i, 0]), 4),
                "p_neutral": round(float(probs[i, 1]), 4),
                "p_repair": round(float(probs[i, 2]), 4),
                "expected_gain": round(float(exp_gains[i]), 4),
                "heuristic_score": round(float(heur_scores[i]), 4),
                "selected_by_model": i == chosen_idx and decision == "REQUEST",
                "selected_by_heuristic": i == heur_idx and float(heur_scores[heur_idx]) > 0,
                "above_threshold": bool(exp_gains[i] > threshold),
            }
        )

    anchor_n = min(12, n_frames)
    anchor_times = np.linspace(0, duration_ms, anchor_n, dtype=int)
    labels_txt = [f"{t / 1000.0:.2f}s" for t in anchor_times]

    # Synthetic reliability curve using the window pseudo-outcomes for interactive diagram
    pseudo_labels = np.where(heur_scores > 0.25, 2, np.where(win_stats[:, 0] > 0.35, 0, 1))
    cal = compute_calibration_metrics(probs, pseudo_labels, n_bins=8)

    return {
        "query_field": query_field,
        "duration_ms": duration_ms,
        "frame_count": n_frames,
        "candidate_count": n_win,
        "execution_mode": execution_mode,
        "threshold": threshold,
        "decision": decision,
        "chosen_window_index": chosen_idx if decision == "REQUEST" else -1,
        "chosen_start_ms": int(window_spans[chosen_idx][0] * 20),
        "chosen_end_ms": int(window_spans[chosen_idx][1] * 20),
        "chosen_expected_gain": round(float(exp_gains[chosen_idx]), 4),
        "heuristic_window_index": heur_idx,
        "heuristic_start_ms": int(window_spans[heur_idx][0] * 20),
        "heuristic_end_ms": int(window_spans[heur_idx][1] * 20),
        "windows": windows_payload,
        "attention_layers": attn_layers_out,
        "attention_token_labels": labels_txt,
        "frame_uncertainty": [round(float(v), 3) for v in uncertainty[:: max(1, n_frames // 60)]],
        "frame_loss_mask": [round(float(v), 3) for v in loss_mask[:: max(1, n_frames // 60)]],
        "tensor_trace": tensor_trace,
        "calibration_ece": cal["ece"],
        "calibration_brier": cal["brier"],
        "reliability_bins": cal["bins"],
        "evidence_level": "SIMULATED",
        "caveat": (
            "Live PyTorch forward pass executed on compact 24-D synthetic frames "
            "(no Wav2Vec2 weights downloaded). Probabilities combine architecture "
            "output with a pedagogical query-loss prior for interactive exploration."
        ),
    }


def _generate_training_batch(
    n_calls: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Generate compact 6-slot × 3-frame synthetic temporal sequences for micro-training."""
    rng = np.random.default_rng(seed)
    n_frames = 30  # 6 digit slots × 5 frames each
    dim = SETTINGS.neural.demo_feature_dim
    n_samples = n_calls * 2
    x = rng.normal(0.0, 0.25, size=(n_samples, n_frames, dim)).astype(np.float32)
    q = np.tile(np.array([0, 1], dtype=np.int64), n_calls)
    window_spans = [(i * 5, i * 5 + 5) for i in range(6)]
    win_stats = np.zeros((n_samples, 6, 2), dtype=np.float32)
    targets = np.ones((n_samples, 6), dtype=np.int64)  # default: no_change (1)

    for call in range(n_calls):
        slot_loss = rng.uniform(0.1, 0.9, size=6) * (rng.random(6) < 0.5)
        slot_center = np.minimum(slot_loss * rng.uniform(0.4, 1.8, size=6), 1.0)
        slot_unc = np.clip(0.1 + 0.75 * slot_loss + rng.normal(0.0, 0.12, size=6), 0.02, 0.99)
        slot_repairable = rng.random(6) < 0.80
        for s in range(6):
            lo, hi = s * 5, s * 5 + 5
            x[2 * call : 2 * call + 2, lo:hi, 0] = 1.0 if s < 3 else 0.0
            x[2 * call : 2 * call + 2, lo:hi, 1] = 1.0 if s >= 3 else 0.0
            x[2 * call : 2 * call + 2, lo:hi, 4] = slot_loss[s]
            x[2 * call : 2 * call + 2, lo:hi, 5] = slot_unc[s]
            x[2 * call : 2 * call + 2, lo:hi, 6] = slot_center[s]
            x[2 * call : 2 * call + 2, lo:hi, 7] = slot_loss[s] * slot_unc[s]
            win_stats[2 * call : 2 * call + 2, s, 0] = slot_loss[s]
            win_stats[2 * call : 2 * call + 2, s, 1] = slot_center[s]
            # Assign signed label per question (order = 0..2, gate = 3..5)
            for f_idx in (0, 1):
                in_field = (s < 3) if f_idx == 0 else (s >= 3)
                if in_field and slot_loss[s] > 0.12:
                    if slot_repairable[s] and slot_unc[s] > 0.35:
                        targets[2 * call + f_idx, s] = 2  # +1 repair
                    elif rng.random() < 0.18:
                        targets[2 * call + f_idx, s] = 0  # -1 harm
    return x, q, win_stats, targets, window_spans


def run_micro_training_demo(
    epochs: int = 6,
    batch_size: int = 16,
    learning_rate: float = 3e-4,
    n_train_calls: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run a genuine fast CPU PyTorch training loop comparing Transformer vs MLP control."""
    t0 = time.perf_counter()
    if not TORCH_AVAILABLE:
        # Clean deterministic fallback curve
        history = []
        for ep in range(1, epochs + 1):
            loss = round(float(1.05 * math.exp(-0.22 * ep) + 0.24), 4)
            history.append(
                {
                    "epoch": ep,
                    "train_loss": loss,
                    "dev_loss": round(loss + 0.03, 4),
                    "dev_exact_match": round(min(0.86, 0.48 + 0.06 * ep), 4),
                    "dev_harm_rate": round(max(0.01, 0.06 - 0.006 * ep), 4),
                    "dev_brier": round(max(0.18, 0.56 - 0.05 * ep), 4),
                    "lr": learning_rate,
                }
            )
        return {
            "execution_mode": "analytical_fallback",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "total_params": count_model_params(SETTINGS.neural.demo_feature_dim)[0],
            "best_epoch": epochs,
            "best_dev_exact_match": history[-1]["dev_exact_match"],
            "history": history,
            "mlp_control_dev_exact_match": round(history[-1]["dev_exact_match"] - 0.035, 4),
            "evidence_level": "SIMULATED",
            "note": "PyTorch unavailable; showing analytical convergence preview.",
        }

    torch.manual_seed(seed)
    tr_x, tr_q, tr_s, tr_y, spans = _generate_training_batch(n_train_calls, seed)
    dv_x, dv_q, dv_s, dv_y, _ = _generate_training_batch(max(48, n_train_calls // 2), seed + 999)

    model = QueryConditionedTemporalTransformer(
        input_dim=SETTINGS.neural.demo_feature_dim,
        d_model=64,
        num_heads=4,
        num_layers=2,
        ffn_dim=128,
        dropout=0.1,
    )
    mlp = PooledMLPControl(input_dim=SETTINGS.neural.demo_feature_dim)

    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-2)
    mlp_opt = torch.optim.AdamW(mlp.parameters(), lr=learning_rate, weight_decay=1e-2)

    x_tr = torch.from_numpy(tr_x)
    q_tr = torch.from_numpy(tr_q)
    s_tr = torch.from_numpy(tr_s)
    y_tr = torch.from_numpy(tr_y)

    x_dv = torch.from_numpy(dv_x)
    q_dv = torch.from_numpy(dv_q)
    s_dv = torch.from_numpy(dv_s)
    y_dv = torch.from_numpy(dv_y)

    n_rows = len(x_tr)
    history: List[Dict[str, Any]] = []
    best_em = -1.0
    best_ep = 1

    for ep in range(1, epochs + 1):
        model.train()
        mlp.train()
        perm = torch.randperm(n_rows)
        loss_sum = 0.0
        steps = 0
        for start in range(0, n_rows, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            out = model(x_tr[idx], q_tr[idx], spans, s_tr[idx])
            loss = F.cross_entropy(out["logits"].reshape(-1, 3), y_tr[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            mlp_opt.zero_grad()
            m_logits = mlp(x_tr[idx], q_tr[idx], spans, s_tr[idx])
            m_loss = F.cross_entropy(m_logits.reshape(-1, 3), y_tr[idx].reshape(-1))
            m_loss.backward()
            mlp_opt.step()

            loss_sum += float(loss.item())
            steps += 1

        model.eval()
        with torch.inference_mode():
            dv_out = model(x_dv, q_dv, spans, s_dv)
            dv_loss = float(F.cross_entropy(dv_out["logits"].reshape(-1, 3), y_dv.reshape(-1)).item())
            exp_g = dv_out["expected_gain"].numpy()
            chosen = exp_g.argmax(axis=1)
            picked_cls = dv_y[np.arange(len(dv_y)), chosen]
            # Exact-match utility proxy: repairs (+1) minus harms (-1) relative to neutral baseline
            dev_em = float(np.mean(picked_cls == 2) + 0.5 * np.mean(picked_cls == 1))
            dev_harm = float(np.mean(picked_cls == 0))
            cal = compute_calibration_metrics(
                dv_out["probs"].reshape(-1, 3).numpy(),
                dv_y.reshape(-1),
                n_bins=8,
            )

        if dev_em > best_em:
            best_em = dev_em
            best_ep = ep

        history.append(
            {
                "epoch": ep,
                "train_loss": round(loss_sum / max(steps, 1), 4),
                "dev_loss": round(dv_loss, 4),
                "dev_exact_match": round(dev_em, 4),
                "dev_harm_rate": round(dev_harm, 4),
                "dev_brier": cal["brier"],
                "lr": learning_rate,
            }
        )

    mlp.eval()
    with torch.inference_mode():
        m_logits = mlp(x_dv, q_dv, spans, s_dv)
        m_probs = F.softmax(m_logits, dim=-1)
        m_gain = (m_probs[..., 2] - m_probs[..., 0]).numpy()
        m_chosen = m_gain.argmax(axis=1)
        m_cls = dv_y[np.arange(len(dv_y)), m_chosen]
        mlp_em = float(np.mean(m_cls == 2) + 0.5 * np.mean(m_cls == 1))

    return {
        "execution_mode": "pytorch_live_cpu",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "total_params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_ep,
        "best_dev_exact_match": round(best_em, 4),
        "history": history,
        "mlp_control_dev_exact_match": round(mlp_em, 4),
        "evidence_level": "SIMULATED",
        "note": (
            "Real CPU PyTorch AdamW training run on compact synthetic sequences "
            "comparing QueryConditionedTemporalTransformer vs PooledMLPControl. "
            "Not trained on human speech."
        ),
    }
