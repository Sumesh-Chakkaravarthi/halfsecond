"""Reproducible hyperparameter grid ledger & run-comparison helper (Week 5).

Tracks PyTorch / ExtraTrees configurations, computes deterministic config SHA-256
digests, ranks checkpoints strictly by development utility (exact_match − λ · replay_rate),
and formats side-by-side experiment diffs without touching sealed test speakers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Dict, List


@dataclass(frozen=True)
class SelectorRunConfig:
    model_family: str = "temporal_transformer"
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    batch_size_calls: int = 16
    max_epochs: int = 20
    cost_per_request: float = 0.025
    window_ms: int = 500
    stride_ms: int = 100
    seed: int = 42
    ablation: str = "full_learned"

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]


@dataclass
class RunResultRecord:
    config: SelectorRunConfig
    dev_exact_match: float
    dev_replay_rate: float
    dev_harm_per_1000: float
    dev_brier: float
    dev_ece: float
    best_epoch: int
    notes: str = ""

    @property
    def dev_utility(self) -> float:
        return self.dev_exact_match - self.config.cost_per_request * self.dev_replay_rate

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_hash": self.config.digest(),
            "config": asdict(self.config),
            "dev_exact_match": round(self.dev_exact_match, 4),
            "dev_replay_rate": round(self.dev_replay_rate, 4),
            "dev_utility": round(self.dev_utility, 4),
            "dev_harm_per_1000": round(self.dev_harm_per_1000, 2),
            "dev_brier": round(self.dev_brier, 4),
            "dev_ece": round(self.dev_ece, 4),
            "best_epoch": self.best_epoch,
            "notes": self.notes,
        }


def rank_dev_checkpoints(records: List[RunResultRecord]) -> List[Dict[str, Any]]:
    """Sort candidate runs strictly by dev utility (never test metrics!)."""
    ordered = sorted(
        records,
        key=lambda r: (r.dev_utility, -r.dev_harm_per_1000, -r.dev_brier),
        reverse=True,
    )
    out = []
    for idx, rec in enumerate(ordered, start=1):
        row = rec.to_dict()
        row["rank"] = idx
        out.append(row)
    return out


def diff_run_configs(a: SelectorRunConfig, b: SelectorRunConfig) -> Dict[str, Dict[str, Any]]:
    """Return every hyperparameter field differing between two experiment configs."""
    da = asdict(a)
    db = asdict(b)
    return {
        key: {"run_a": da[key], "run_b": db[key]}
        for key in sorted(da.keys())
        if da[key] != db[key]
    }


def build_default_week5_sweep_grid(seed: int = 42) -> List[SelectorRunConfig]:
    """Return a clean, budget-aware CPU/GPU Week 5 hyperparameter grid."""
    return [
        SelectorRunConfig(model_family="pooled_mlp", d_model=64, num_layers=0, num_heads=0, learning_rate=3e-4, seed=seed),
        SelectorRunConfig(model_family="temporal_transformer", d_model=64, num_layers=2, num_heads=4, dropout=0.1, learning_rate=3e-4, seed=seed),
        SelectorRunConfig(model_family="temporal_transformer", d_model=128, num_layers=2, num_heads=4, dropout=0.1, learning_rate=3e-4, seed=seed),
        SelectorRunConfig(model_family="temporal_transformer", d_model=128, num_layers=2, num_heads=4, dropout=0.2, learning_rate=3e-4, seed=seed),
        SelectorRunConfig(model_family="temporal_transformer", d_model=128, num_layers=2, num_heads=4, dropout=0.1, learning_rate=1e-4, seed=seed),
    ]


def format_sweep_markdown(records: List[RunResultRecord]) -> str:
    """Render ranked dev sweep results as a clean GitHub-ready Markdown table."""
    ranked = rank_dev_checkpoints(records)
    lines = [
        "| Rank | Config Hash | Family | d_model | Drop | Dev Exact | Replay % | Utility | Harm/1k | ECE |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ranked:
        cfg = r["config"]
        lines.append(
            f"| {r['rank']} | `{r['config_hash']}` | {cfg['model_family']} | {cfg['d_model']} | "
            f"{cfg['dropout']:.2f} | {r['dev_exact_match'] * 100:.2f}% | "
            f"{r['dev_replay_rate'] * 100:.1f}% | {r['dev_utility']:.4f} | "
            f"{r['dev_harm_per_1000']:.1f} | {r['dev_ece']:.3f} |"
        )
    return "\n".join(lines) + "\n"
