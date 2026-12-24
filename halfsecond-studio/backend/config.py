"""Centralized configuration, constants, and scientific invariants for HalfSecond Studio.

Every timing, sample-rate, byte-accounting, hyperparameter, and split constant
here traces directly to HalfSecond_Blueprint.pdf (23 Dec 2026) and the starter
benchmark in HalfSecond/engine.py and HalfSecond/probe.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import os
from pathlib import Path
from typing import Dict, List, Tuple


STUDIO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = STUDIO_ROOT.parent
STARTER_ROOT = WORKSPACE_ROOT / "HalfSecond"
STARTER_EXAMPLE_DIR = STARTER_ROOT / "example"
FRONTEND_DIR = STUDIO_ROOT / "frontend"
DATA_DIR = STUDIO_ROOT / "data"
CACHE_DB_PATH = DATA_DIR / "halfsecond_cache.sqlite3"
RUNS_DIR = DATA_DIR / "runs"


class EvidenceLevel(str, Enum):
    """Strict provenance tags displayed across every API payload and UI panel."""

    SIMULATED = "SIMULATED"
    SYNTHETIC_AUDIO = "SYNTHETIC_AUDIO"
    FSDD_PILOT = "FSDD_PILOT"
    NATURAL_DEV = "NATURAL_DEV"
    NATURAL_SEALED = "NATURAL_SEALED"
    BILINGUAL_EXTENSION = "BILINGUAL_EXTENSION"


class PolicyName(str, Enum):
    """Canonical ordering of replay acquisition policies."""

    RANDOM = "random"
    LARGEST_LOSS = "largest_loss"
    LEAST_CONFIDENT = "least_confident"
    LOSS_X_UNCERTAINTY = "loss_x_uncertainty"
    UNCERTAIN_DAMAGED = "uncertain_damaged"
    LEARNED = "learned"


POLICY_ORDER: Tuple[str, ...] = (
    PolicyName.RANDOM.value,
    PolicyName.LARGEST_LOSS.value,
    PolicyName.LEAST_CONFIDENT.value,
    PolicyName.LOSS_X_UNCERTAINTY.value,
    PolicyName.UNCERTAIN_DAMAGED.value,
    PolicyName.LEARNED.value,
)

POLICY_LABELS: Dict[str, str] = {
    "no_replay": "No replay",
    "random": "Random window",
    "largest_loss": "Largest loss",
    "least_confident": "Least confident",
    "loss_x_uncertainty": "Loss × uncertainty",
    "uncertain_damaged": "Uncertain damaged digit",
    "learned": "Learned selector",
    "oracle_optional": "Oracle (with skip)",
    "all_three_original": "Full original (3 windows)",
}

POLICY_COLORS: Dict[str, str] = {
    "no_replay": "#64748b",
    "random": "#7c8d94",
    "largest_loss": "#38bdf8",
    "least_confident": "#a78bfa",
    "loss_x_uncertainty": "#f59e0b",
    "uncertain_damaged": "#2dd4bf",
    "learned": "#8ef4cf",
    "oracle_optional": "#e2e8f0",
    "all_three_original": "#fb7185",
}


@dataclass(frozen=True)
class ControlledAudioSpec:
    """FSDD and toy benchmark constants (HalfSecond/engine.py)."""

    sample_rate_hz: int = 8000
    slot_duration_ms: int = 500
    slot_samples: int = 4000
    frame_duration_ms: int = 20
    frame_samples: int = 160
    frames_per_slot: int = 25
    slots_per_call: int = 6
    slots_per_field: int = 3
    fft_window_samples: int = 240
    fft_hop_samples: int = 100
    spectral_buckets: int = 24
    temporal_splits: int = 5
    center_frame_start: int = 7
    center_frame_end: int = 17
    digit_classes: int = 10
    fsdd_speakers: int = 6
    fsdd_examples_per_digit_per_speaker: int = 50
    fsdd_total_clips: int = 3000
    burst_prob: float = 0.48
    min_burst_frames: int = 2
    max_burst_frames: int = 19  # exclusive upper bound in rng.integers


@dataclass(frozen=True)
class NaturalAudioSpec:
    """Natural-speech continuous utterance constants (Blueprint pages 6-8)."""

    sample_rate_hz: int = 16000
    sample_width_bytes: int = 2  # mono 16-bit PCM
    replay_window_ms: int = 500
    replay_window_samples: int = 8000
    candidate_stride_ms: int = 100
    candidate_stride_samples: int = 1600
    frame_ms: int = 20
    frame_samples: int = 320
    typical_clip_duration_ms: int = 6000
    typical_clip_samples: int = 96000
    typical_candidate_windows: int = 56  # (6000 - 500) / 100 + 1
    wav2vec2_model_id: str = "facebook/wav2vec2-base-960h"
    wav2vec2_hidden_dim: int = 768
    wav2vec2_stride_ms: int = 20
    whisper_transfer_model_id: str = "openai/whisper-base.en"
    field_types: Tuple[str, ...] = ("boxes", "gate")
    max_value: int = 99
    extended_max_value: int = 999
    min_clip_ms: int = 500


@dataclass(frozen=True)
class NeuralSelectorSpec:
    """PyTorch QueryConditionedTemporalTransformer defaults (Blueprint page 6)."""

    input_feature_dim: int = 768 + 6  # hidden + uncertainty/entropy/margin/loss/pos
    demo_feature_dim: int = 24  # compact local CPU demo representation
    d_model: int = 128
    query_embed_dim: int = 32
    num_field_types: int = 2
    num_heads: int = 4
    num_layers: int = 2
    ffn_dim: int = 256
    dropout: float = 0.1
    num_classes: int = 3  # [harm (-1), no_change (0), repair (+1)]
    learning_rate: float = 3e-4
    weight_decay: float = 1e-2
    batch_size_calls: int = 16
    max_epochs: int = 20
    window_frames: int = 25  # 500 ms at 20 ms Wav2Vec2 frame rate
    window_stride_frames: int = 5  # 100 ms stride
    default_cost_per_request: float = 0.025


@dataclass(frozen=True)
class EvaluationProtocolSpec:
    """Pre-registered statistical evaluation constants (Blueprint pages 5 & 7)."""

    natural_target_speakers: int = 40
    utterances_per_speaker: int = 20
    train_speakers: int = 24
    dev_speakers: int = 6
    test_speakers: int = 10
    second_annotator_min_fraction: float = 0.20
    bootstrap_resamples: int = 2000
    bootstrap_alpha: float = 0.05
    target_improvement_pp: float = 2.0
    max_harm_delta: float = 0.0
    default_seed: int = 42
    default_seed_range: Tuple[int, int] = (42, 52)
    default_calls_per_seed: int = 600
    default_cost_per_request: float = 0.025
    threshold_grid_points: int = 41
    early_exit_min_natural_clips: int = 30
    early_exit_max_natural_clips: int = 50
    compute_estimate_clips: int = 800
    compute_estimate_variants: int = 3
    compute_estimate_decode_sec: float = 0.2


@dataclass(frozen=True)
class TransportSpec:
    """RFC 7587 Opus / WebRTC / PCM16 byte accounting defaults (Blueprint page 8)."""

    pcm16_sample_rate_hz: int = 16000
    pcm16_bytes_per_sample: int = 2
    pcm16_500ms_bytes: int = 16000
    pcm16_6s_bytes: int = 192000
    opus_low_bitrate_bps: int = 16000
    opus_6s_16kbps_payload_bytes: int = 12000
    opus_frame_ms: int = 20
    rtp_header_bytes: int = 12
    udp_header_bytes: int = 8
    ip_header_bytes: int = 20
    ip_v6_header_bytes: int = 40
    srtp_auth_tag_bytes: int = 10
    request_json_overhead_bytes: int = 168
    response_header_overhead_bytes: int = 142
    buffer_ttl_ms: int = 12000
    max_requests_per_turn: int = 1
    default_rtt_ms: int = 120


@dataclass(frozen=True)
class PaletteTokens:
    """Visual identity tokens shared with the WebGL2 3D shaders and CSS."""

    bg_obsidian: str = "#061118"
    bg_deep: str = "#0b1c26"
    surface: str = "#122e3d"
    surface_glass: str = "rgba(14, 34, 46, 0.72)"
    ink_primary: str = "#f2f5f3"
    ink_muted: str = "#93b0b8"
    mint_repair: str = "#8ef4cf"
    teal_accent: str = "#00a88f"
    amber_loss: str = "#f59e0b"
    coral_harm: str = "#ff5a67"
    cyan_signal: str = "#38bdf8"
    violet_attn: str = "#a78bfa"


@dataclass
class StudioSettings:
    """Runtime configuration populated from environment variables."""

    host: str = field(default_factory=lambda: os.getenv("HS_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("HS_PORT", "8000")))
    debug: bool = field(default_factory=lambda: os.getenv("HS_DEBUG", "0") == "1")
    enable_cors_all: bool = field(
        default_factory=lambda: os.getenv("HS_CORS_ALL", "1") == "1"
    )
    max_upload_bytes: int = 2 * 1024 * 1024  # 2 MiB WAV upload safety cap
    max_simulation_calls: int = 2000
    min_simulation_calls: int = 50
    max_bootstrap_resamples: int = 5000
    cache_enabled: bool = True
    controlled_audio: ControlledAudioSpec = field(default_factory=ControlledAudioSpec)
    natural_audio: NaturalAudioSpec = field(default_factory=NaturalAudioSpec)
    neural: NeuralSelectorSpec = field(default_factory=NeuralSelectorSpec)
    protocol: EvaluationProtocolSpec = field(default_factory=EvaluationProtocolSpec)
    transport: TransportSpec = field(default_factory=TransportSpec)
    palette: PaletteTokens = field(default_factory=PaletteTokens)
    fsdd_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("HS_FSDD_DIR", str(WORKSPACE_ROOT / "data" / "fsdd" / "recordings"))
        )
    )

    def ensure_dirs(self) -> None:
        """Create local runtime directories for SQLite cache and run artifacts."""
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        RUNS_DIR.mkdir(parents=True, exist_ok=True)


SETTINGS = StudioSettings()

# Deterministic label metadata used in signed-gain classification heads.
SIGNED_GAIN_CLASSES: Dict[int, Dict[str, object]] = {
    0: {
        "name": "harm",
        "delta": -1,
        "label": "Regression (−1)",
        "color": "#ff5a67",
        "description": "Replacing the window breaks a previously exact field match.",
    },
    1: {
        "name": "no_change",
        "delta": 0,
        "label": "No change (0)",
        "color": "#93b0b8",
        "description": "Field correctness stays identical after selective replacement.",
    },
    2: {
        "name": "repair",
        "delta": 1,
        "label": "Repair (+1)",
        "color": "#8ef4cf",
        "description": "Replacing the window flips a wrong field to an exact match.",
    },
}

ABLATION_DEFS: List[Dict[str, str]] = [
    {
        "id": "full_learned",
        "label": "Full model (reference)",
        "description": "All degraded features, loss mask, neighbor context, and query conditioning.",
    },
    {
        "id": "no_query_conditioning",
        "label": "− Query embedding",
        "description": "Scores windows identically regardless of whether boxes or gate is requested.",
    },
    {
        "id": "no_loss_mask",
        "label": "− Loss mask",
        "description": "Removes lost/center missing-frame fractions from the selector input.",
    },
    {
        "id": "no_context",
        "label": "− Temporal context",
        "description": "Drops neighboring slot min/max features; treats each window in isolation.",
    },
    {
        "id": "no_acoustics",
        "label": "− Acoustic / confidence",
        "description": "Drops recognizer confidence, margin, and entropy; uses loss flags only.",
    },
    {
        "id": "shuffled_questions",
        "label": "Shuffled questions",
        "description": "Diagnostic control permuting question labels to detect hidden shortcuts.",
    },
    {
        "id": "localization_only",
        "label": "Localization only",
        "description": "Ranks purely by estimated field overlap instead of expected repair gain.",
    },
]

# Predefined dispatch demo utterances (explicitly synthetic / fictional codes).
DEMO_UTTERANCES: List[Dict[str, object]] = [
    {
        "id": "demo-dispatch-01",
        "transcript": "Send fifteen boxes to gate sixty.",
        "boxes": 15,
        "gate": 60,
        "duration_ms": 3400,
        "field_spans_ms": {"boxes": [480, 1120], "gate": [2380, 3040]},
        "default_loss_ms": [[540, 880], [2500, 2860]],
        "description": "Canonical blueprint pair: both 'fifteen' and 'sixty' suffer burst loss.",
        "hard_pair": True,
    },
    {
        "id": "demo-dispatch-02",
        "transcript": "Gate twenty two needs fifty seven boxes.",
        "boxes": 57,
        "gate": 22,
        "duration_ms": 3800,
        "field_spans_ms": {"gate": [320, 1280], "boxes": [2240, 3260]},
        "default_loss_ms": [[620, 960], [2580, 2940]],
        "description": "Reversed field order test defeating any fixed-position shortcut.",
        "hard_pair": True,
    },
    {
        "id": "demo-dispatch-03",
        "transcript": "Fifteen boxes please at gate sixteen.",
        "boxes": 15,
        "gate": 16,
        "duration_ms": 3600,
        "field_spans_ms": {"boxes": [140, 780], "gate": [2440, 3160]},
        "default_loss_ms": [[240, 560], [2620, 2980]],
        "description": "Same-sounding teen/ty stress pair ('fifteen' vs 'sixteen') with filler.",
        "hard_pair": True,
    },
    {
        "id": "demo-dispatch-04",
        "transcript": "Send forty boxes to gate fourteen not forty.",
        "boxes": 40,
        "gate": 14,
        "duration_ms": 4300,
        "field_spans_ms": {"boxes": [460, 1120], "gate": [2360, 3980]},
        "default_loss_ms": [[580, 820], [3220, 3580]],
        "description": "Self-correction stress case where parser must flag ambiguity safely.",
        "hard_pair": False,
    },
    {
        "id": "demo-dispatch-05",
        "transcript": "Bring thirty eight boxes to gate ninety one.",
        "boxes": 38,
        "gate": 91,
        "duration_ms": 4100,
        "field_spans_ms": {"boxes": [520, 1480], "gate": [2540, 3620]},
        "default_loss_ms": [],
        "description": "Clean control turn with zero packet loss; optimal action is SKIP.",
        "hard_pair": False,
    },
    {
        "id": "demo-dispatch-06",
        "transcript": "Send fifty boxes to gate thirteen.",
        "boxes": 50,
        "gate": 13,
        "duration_ms": 3400,
        "field_spans_ms": {"boxes": [440, 1080], "gate": [2320, 3040]},
        "default_loss_ms": [[1180, 1520], [2440, 2800]],
        "description": "Decoy loss on filler ('boxes') vs actionable loss on 'thirteen'.",
        "hard_pair": False,
    },
]

# Feature names matching HalfSecond/engine.py:features() (18 dimensions).
ENGINE_FEATURE_NAMES: Tuple[str, ...] = (
    "conf_self",
    "gap_self",
    "entropy_self",
    "lost_self",
    "center_self",
    "unc_x_loss_self",
    "conf_min_nbr",
    "gap_min_nbr",
    "entropy_min_nbr",
    "lost_min_nbr",
    "center_min_nbr",
    "unc_x_loss_min_nbr",
    "conf_max_nbr",
    "gap_max_nbr",
    "entropy_max_nbr",
    "lost_max_nbr",
    "center_max_nbr",
    "unc_x_loss_max_nbr",
)
