#!/usr/bin/env python3
"""PyTorch Selector Training, Temperature Calibration & Benchmark Script (Week 5).

Trains `QueryConditionedTemporalTransformer` alongside `PooledMLPControl` with:
  - AdamW (lr=3e-4, weight_decay=1e-2) & cosine LR decay
  - Early checkpoint selection strictly on development utility (exact_match - lambda * replay_rate)
  - Post-hoc scalar temperature scaling on dev logits -> ECE / Brier reliability report
  - Immutable config SHA-256 digest & JSON report saved to results/
  - Explicit provenance tag (`SIMULATED` when using synthetic sequences)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend.experiment_tracker import SelectorRunConfig
from backend.neural_selector import (
    TORCH_AVAILABLE,
    TORCH_VERSION,
    _generate_training_batch,
    compute_calibration_metrics,
    fit_temperature_scaling,
)


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--batch-size", type=int, default=16)
    cli.add_argument("--lr", type=float, default=3e-4)
    cli.add_argument("--d-model", type=int, default=64)
    cli.add_argument("--n-train-calls", type=int, default=160)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--out", type=Path, default=STUDIO_ROOT / "results" / "selector_train_smoke.json")
    args = cli.parse_args()

    cfg = SelectorRunConfig(
        model_family="temporal_transformer",
        d_model=args.d_model,
        num_layers=2,
        num_heads=4,
        dropout=0.1,
        learning_rate=args.lr,
        batch_size_calls=args.batch_size,
        max_epochs=args.epochs,
        seed=args.seed,
    )

    if not TORCH_AVAILABLE:
        print("PyTorch is required for train_selector.py", file=sys.stderr)
        return 2

    import torch
    import torch.nn.functional as F
    from backend.neural_selector import PooledMLPControl, QueryConditionedTemporalTransformer

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    tr_x, tr_q, tr_s, tr_y, spans = _generate_training_batch(args.n_train_calls, args.seed)
    dv_x, dv_q, dv_s, dv_y, _ = _generate_training_batch(max(64, args.n_train_calls // 2), args.seed + 1001)

    model = QueryConditionedTemporalTransformer(d_model=args.d_model, ffn_dim=args.d_model * 2, dropout=0.1)
    mlp = PooledMLPControl()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    mlp_opt = torch.optim.AdamW(mlp.parameters(), lr=args.lr, weight_decay=1e-2)

    x_tr, q_tr, s_tr, y_tr = map(torch.from_numpy, (tr_x, tr_q, tr_s, tr_y))
    x_dv, q_dv, s_dv, y_dv = map(torch.from_numpy, (dv_x, dv_q, dv_s, dv_y))

    history = []
    best_util = -1e9
    best_state = None
    best_ep = 1
    for ep in range(1, args.epochs + 1):
        model.train()
        mlp.train()
        perm = torch.randperm(len(x_tr))
        loss_acc, steps = 0.0, 0
        for lo in range(0, len(x_tr), args.batch_size):
            idx = perm[lo : lo + args.batch_size]
            opt.zero_grad()
            out = model(x_tr[idx], q_tr[idx], spans, s_tr[idx])
            loss = F.cross_entropy(out["logits"].reshape(-1, 3), y_tr[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            mlp_opt.zero_grad()
            ml = mlp(x_tr[idx], q_tr[idx], spans, s_tr[idx])
            F.cross_entropy(ml.reshape(-1, 3), y_tr[idx].reshape(-1)).backward()
            mlp_opt.step()
            loss_acc += float(loss.item())
            steps += 1
        sched.step()

        model.eval()
        with torch.inference_mode():
            dv_out = model(x_dv, q_dv, spans, s_dv)
            dv_logits = dv_out["logits"].reshape(-1, 3).numpy()
            dv_probs = dv_out["probs"].reshape(-1, 3).numpy()
            dv_y_flat = y_dv.reshape(-1).numpy()
            exp_g = dv_out["expected_gain"].numpy()
            pick = exp_g.argmax(axis=1)
            cls_picked = dv_y[np.arange(len(dv_y)), pick]
            dev_util = float(np.mean(cls_picked == 2) - np.mean(cls_picked == 0))
            cal_raw = compute_calibration_metrics(dv_probs, dv_y_flat, n_bins=8)
            if dev_util > best_util:
                best_util = dev_util
                best_ep = ep
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(loss_acc / max(steps, 1), 4),
                    "dev_utility": round(dev_util, 4),
                    "dev_ece": cal_raw["ece"],
                    "dev_brier": cal_raw["brier"],
                    "lr": round(float(sched.get_last_lr()[0]), 6),
                }
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        dv_out = model(x_dv, q_dv, spans, s_dv)
        raw_logits = dv_out["logits"].reshape(-1, 3).numpy()
        y_flat = y_dv.reshape(-1).numpy()
        raw_probs = dv_out["probs"].reshape(-1, 3).numpy()
        cal_before = compute_calibration_metrics(raw_probs, y_flat, n_bins=8)
        temp = fit_temperature_scaling(raw_logits, y_flat)
        scaled = raw_logits / temp
        scaled -= scaled.max(axis=-1, keepdims=True)
        cal_probs = np.exp(scaled) / np.exp(scaled).sum(axis=-1, keepdims=True)
        cal_after = compute_calibration_metrics(cal_probs, y_flat, n_bins=8)

        mlp.eval()
        m_logits = mlp(x_dv, q_dv, spans, s_dv)
        m_probs = F.softmax(m_logits, dim=-1)
        m_pick = (m_probs[..., 2] - m_probs[..., 0]).numpy().argmax(axis=1)
        m_cls = dv_y[np.arange(len(dv_y)), m_pick]
        mlp_util = float(np.mean(m_cls == 2) - np.mean(m_cls == 0))

    report = {
        "evidence_level": "SIMULATED",
        "config_hash": cfg.digest(),
        "torch_version": TORCH_VERSION,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "best_epoch": best_ep,
        "best_dev_utility": round(best_util, 4),
        "mlp_control_dev_utility": round(mlp_util, 4),
        "temperature_scaling_T": temp,
        "calibration_before": {"ece": cal_before["ece"], "brier": cal_before["brier"]},
        "calibration_after": {"ece": cal_after["ece"], "brier": cal_after["brier"]},
        "trainable_params": sum(p.numel() for p in model.parameters()),
        "mlp_params": sum(p.numel() for p in mlp.parameters()),
        "history": history,
        "note": "Synthetic CPU smoke run validating training, early stopping & temperature scaling. Train on real Wav2Vec2 sweeps in Week 5.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (T={temp}, ECE {cal_before['ece']} -> {cal_after['ece']}, best_ep={best_ep})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
