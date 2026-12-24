"""Pydantic v2 request and response schemas for HalfSecond Studio FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, field_validator


EvidenceTag = Literal[
    "SIMULATED",
    "SYNTHETIC_AUDIO",
    "FSDD_PILOT",
    "NATURAL_DEV",
    "NATURAL_SEALED",
    "BILINGUAL_EXTENSION",
]

CaseFilterMode = Literal["all", "differ", "fail", "harm", "dual", "fixed", "skip"]
FieldChoice = Literal["order", "gate"]
QueryFieldType = Literal["boxes", "gate"]
FaultMode = Literal["none", "late", "duplicate", "missing", "expired", "corrupted_original"]
CodecProfile = Literal["pcm16_16k", "opus_16k", "opus_24k", "opus_32k", "opus_16k_fec"]


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    numpy_version: str
    torch_available: bool
    torch_version: Optional[str] = None
    sklearn_available: bool
    scipy_available: bool
    loaded_cases: int
    loaded_calls: int
    starter_data_present: bool
    cache_entries: int
    evidence_level: EvidenceTag = "SIMULATED"
    warnings: List[str] = Field(default_factory=list)


class PolicyMetrics(BaseModel):
    exact_match: float
    fixed: int
    broken: int
    requests: int
    fields: int
    mean_extra_ms: float
    fixes_per_1000: float = 0.0
    broken_per_1000: float = 0.0
    replay_rate: float = 0.0
    net_gain_per_1000: float = 0.0


class ExperimentMeta(BaseModel):
    seed: int
    cost_per_request: float
    before: float
    all_three_original: float
    oracle_optional: float
    mode: str
    evidence_level: EvidenceTag = "SIMULATED"
    thresholds: Dict[str, float]
    forced: Dict[str, PolicyMetrics]
    optional: Dict[str, PolicyMetrics]
    total_calls: int
    total_fields: int
    dual_eligible_calls: int
    dual_learned_both_fixed: int
    dual_rule_both_fixed: int
    dual_learned_rate: float
    dual_rule_rate: float
    feature_names: List[str]
    policy_order: List[str]
    policy_labels: Dict[str, str]
    policy_colors: Dict[str, str]
    generated_at: Optional[str] = None


class QuestionCase(BaseModel):
    row_index: int
    call_index: int
    field_index: int  # 0 = order, 1 = gate
    field_name: FieldChoice
    time_range_label: str
    received: List[int]
    reference: List[int]
    sender_prediction: List[int]
    lost: List[float]
    center: Optional[List[float]] = None
    predicted_gain: List[float]
    delta: List[int]
    before_correct: bool
    original_all_correct: bool
    forced_learned: int
    optional_learned: int
    forced_loss_x_uncertainty: int
    forced_largest_loss: Optional[int] = None
    forced_least_confident: Optional[int] = None
    forced_random: Optional[int] = None
    oracle_choice: int
    oracle_gain: int
    learned_outcome: int
    rule_outcome: int
    flags: List[str] = Field(default_factory=list)


class PairedCallDetail(BaseModel):
    call_index: int
    order: QuestionCase
    gate: QuestionCase
    dual_fixable: bool
    disjoint_repair_required: bool
    any_harm_by_learned: bool
    any_miss_by_learned: bool
    any_disagree: bool
    evidence_level: EvidenceTag = "SIMULATED"


class CasesListResponse(BaseModel):
    filter_mode: CaseFilterMode
    total_calls: int
    matched_calls: int
    offset: int
    limit: int
    call_indices: List[int]
    items: List[PairedCallDetail]
    counts_by_filter: Dict[str, int]
    evidence_level: EvidenceTag = "SIMULATED"


class SimulationRequest(BaseModel):
    seed: int = Field(default=42, ge=0, le=1_000_000)
    n_calls: int = Field(default=600, ge=50, le=2000)
    cost_per_request: float = Field(default=0.025, ge=0.0, le=0.5)
    burst_prob: float = Field(default=0.48, ge=0.05, le=0.95)
    hard_source_std: float = Field(default=1.45, ge=0.1, le=4.0)
    corruption_noise_scale: float = Field(default=2.6, ge=0.2, le=6.0)
    use_sklearn: bool = True
    activate: bool = False


class SimulationResponse(BaseModel):
    metrics: ExperimentMeta
    elapsed_ms: float
    backend_engine: str
    note: str
    activated: bool


class SeedRow(BaseModel):
    seed: int
    random: float
    largest_loss: float
    least_confident: float
    loss_x_uncertainty: float
    uncertain_damaged: float
    learned: float
    diff_vs_best_rule_pp: float


class SeedsResponse(BaseModel):
    seeds: List[SeedRow]
    means: Dict[str, float]
    stds: Dict[str, float]
    mins: Dict[str, float]
    maxs: Dict[str, float]
    positive_vs_loss_x_unc: int
    total_seeds: int
    evidence_level: EvidenceTag = "SIMULATED"
    interpretation: str


class BootstrapRequest(BaseModel):
    policy_a: str = "learned"
    policy_b: str = "loss_x_uncertainty"
    mode: Literal["forced", "optional"] = "forced"
    resamples: int = Field(default=2000, ge=100, le=5000)
    alpha: float = Field(default=0.05, ge=0.01, le=0.20)
    num_pseudo_speakers: int = Field(default=10, ge=4, le=80)
    seed: int = Field(default=42, ge=0, le=100_000)


class SpeakerPoint(BaseModel):
    speaker_id: str
    n_calls: int
    policy_a_acc: float
    policy_b_acc: float
    diff_pp: float
    policy_a_harm: int
    policy_b_harm: int


class BootstrapResponse(BaseModel):
    policy_a: str
    policy_b: str
    mode: str
    resamples: int
    alpha: float
    mean_diff_pp: float
    ci_low_pp: float
    ci_high_pp: float
    crosses_zero: bool
    p_value_two_sided: float
    harm_diff_per_1000: float
    meets_2pp_goal: bool
    meets_ci_goal: bool
    meets_harm_goal: bool
    claim_verdict: str
    claim_template: str
    histogram_bins: List[float]
    histogram_counts: List[int]
    speakers: List[SpeakerPoint]
    evidence_level: EvidenceTag = "SIMULATED"
    caveat: str


class AblationRow(BaseModel):
    id: str
    label: str
    description: str
    forced_exact_match: float
    optional_exact_match: float
    delta_vs_full_pp: float
    fixed: int
    broken: int
    requests_optional: int
    mean_extra_ms_optional: float
    status: str


class AblationResponse(BaseModel):
    seed: int
    n_calls: int
    cost_per_request: float
    rows: List[AblationRow]
    elapsed_ms: float
    backend_engine: str
    evidence_level: EvidenceTag = "SIMULATED"


class ParetoPoint(BaseModel):
    threshold: float
    replay_rate: float
    mean_extra_ms: float
    exact_match: float
    utility: float
    fixed: int
    broken: int
    coverage: float
    selective_error_rate: float


class ParetoResponse(BaseModel):
    cost_per_request: float
    curves: Dict[str, List[ParetoPoint]]
    best_thresholds: Dict[str, float]
    evidence_level: EvidenceTag = "SIMULATED"


class LayerSpec(BaseModel):
    id: str
    name: str
    stage: str
    input_shape: str
    output_shape: str
    param_count: int
    notes: str


class ModelArchitectureResponse(BaseModel):
    name: str
    framework: str
    torch_available: bool
    total_params: int
    trainable_params: int
    frozen_backbone: str
    d_model: int
    num_heads: int
    num_layers: int
    dropout: float
    window_ms: int
    stride_ms: int
    classes: List[Dict[str, Any]]
    layers: List[LayerSpec]
    mlp_control_params: int
    loss_function: str
    optimizer: str
    selection_criterion: str


class ModelInspectRequest(BaseModel):
    query_field: QueryFieldType = "boxes"
    duration_ms: int = Field(default=3400, ge=1000, le=8000)
    loss_spans_ms: List[Tuple[int, int]] = Field(
        default_factory=lambda: [(540, 880), (2500, 2860)]
    )
    field_spans_ms: Optional[Dict[str, Tuple[int, int]]] = None
    threshold: float = Field(default=0.09, ge=-1.0, le=1.0)
    transcript: str = "Send fifteen boxes to gate sixty."
    seed: int = Field(default=42, ge=0, le=100_000)


class CandidateWindowScore(BaseModel):
    index: int
    start_ms: int
    end_ms: int
    loss_fraction: float
    center_loss_fraction: float
    uncertainty: float
    p_harm: float
    p_neutral: float
    p_repair: float
    expected_gain: float
    heuristic_score: float
    selected_by_model: bool
    selected_by_heuristic: bool
    above_threshold: bool


class ModelInspectResponse(BaseModel):
    query_field: QueryFieldType
    duration_ms: int
    frame_count: int
    candidate_count: int
    execution_mode: str  # "pytorch_live" or "numpy_mirror"
    threshold: float
    decision: str  # "REQUEST" or "SKIP"
    chosen_window_index: int
    chosen_start_ms: int
    chosen_end_ms: int
    chosen_expected_gain: float
    heuristic_window_index: int
    heuristic_start_ms: int
    heuristic_end_ms: int
    windows: List[CandidateWindowScore]
    attention_layers: List[List[List[float]]]  # [layer][head][token_pair_flat or window]
    attention_token_labels: List[str]
    frame_uncertainty: List[float]
    frame_loss_mask: List[float]
    tensor_trace: List[Dict[str, Any]]
    calibration_ece: float
    calibration_brier: float
    reliability_bins: List[Dict[str, float]]
    evidence_level: EvidenceTag = "SIMULATED"
    caveat: str


class TrainDemoRequest(BaseModel):
    epochs: int = Field(default=6, ge=1, le=20)
    batch_size: int = Field(default=16, ge=4, le=64)
    learning_rate: float = Field(default=3e-4, gt=1e-6, le=1e-1)
    n_train_calls: int = Field(default=128, ge=32, le=512)
    seed: int = Field(default=42, ge=0, le=100_000)


class TrainEpochMetric(BaseModel):
    epoch: int
    train_loss: float
    dev_loss: float
    dev_exact_match: float
    dev_harm_rate: float
    dev_brier: float
    lr: float


class TrainDemoResponse(BaseModel):
    execution_mode: str
    elapsed_ms: float
    total_params: int
    best_epoch: int
    best_dev_exact_match: float
    history: List[TrainEpochMetric]
    mlp_control_dev_exact_match: float
    evidence_level: EvidenceTag = "SIMULATED"
    note: str


class ProbeParseRequest(BaseModel):
    transcript: str = Field(..., min_length=0, max_length=500)
    grammar: Literal["restricted", "extended"] = "restricted"


class ProbeParseResponse(BaseModel):
    transcript: str
    normalized: str
    grammar: str
    boxes: Optional[int]
    gate: Optional[int]
    boxes_matches: List[str]
    gate_matches: List[str]
    ambiguous_flags: List[str]
    detected_correction: bool
    field_order: List[str]
    parser_notes: str


class ProbeSweepRequest(BaseModel):
    utterance_id: Optional[str] = "demo-dispatch-01"
    transcript: str = "Send fifteen boxes to gate sixty."
    boxes: int = Field(default=15, ge=0, le=999)
    gate: int = Field(default=60, ge=0, le=999)
    duration_ms: int = Field(default=3400, ge=500, le=10000)
    loss_spans_ms: List[Tuple[int, int]] = Field(
        default_factory=lambda: [(540, 880), (2500, 2860)]
    )
    window_ms: int = Field(default=500, ge=200, le=1000)
    step_ms: int = Field(default=100, ge=40, le=250)
    seed: int = Field(default=42, ge=0, le=100_000)


class ProbeWindowEntry(BaseModel):
    index: int
    start_sample: int
    end_sample: int
    start_ms: int
    end_ms: int
    missing_samples: int
    loss_fraction: float
    gain_boxes: int
    gain_gate: int


class ProbeSweepResponse(BaseModel):
    utterance_id: Optional[str]
    transcript: str
    first_correct: List[int]
    original_correct: List[int]
    largest_loss_correct: List[int]
    oracle_correct: List[int]
    windows: List[ProbeWindowEntry]
    leak_guard_passed: bool
    cache_hit: bool
    evidence_level: EvidenceTag = "SYNTHETIC_AUDIO"
    note: str


class DispatchTurnCreateRequest(BaseModel):
    session_id: str = Field(default="demo-session", min_length=1, max_length=64)
    utterance_id: str = "demo-dispatch-01"
    transcript: str = "Send fifteen boxes to gate sixty."
    boxes_true: int = Field(default=15, ge=0, le=999)
    gate_true: int = Field(default=60, ge=0, le=999)
    duration_ms: int = Field(default=3400, ge=1000, le=10000)
    loss_spans_ms: List[Tuple[int, int]] = Field(
        default_factory=lambda: [(540, 880), (2500, 2860)]
    )
    query_field: QueryFieldType = "boxes"
    codec: CodecProfile = "opus_16k"
    rtt_ms: int = Field(default=120, ge=10, le=1500)
    buffer_ttl_ms: int = Field(default=12000, ge=1000, le=60000)
    opt_in_buffer: bool = True
    seed: int = Field(default=42, ge=0, le=100_000)

    @field_validator("loss_spans_ms")
    @classmethod
    def validate_spans(cls, spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        for lo, hi in spans:
            if lo < 0 or hi <= lo:
                raise ValueError("Each loss span must satisfy 0 <= start_ms < end_ms")
        return spans


class DispatchTurnState(BaseModel):
    turn_id: str
    session_id: str
    status: str
    created_at_ms: int
    expires_at_ms: int
    remaining_ttl_ms: int
    buffer_active: bool
    opt_in_buffer: bool
    requests_used: int
    max_requests: int
    sample_rate_hz: int
    total_samples: int
    duration_ms: int
    transcript: str
    query_field: QueryFieldType
    loss_spans_ms: List[Tuple[int, int]]
    first_parse: Dict[str, Optional[int]]
    first_confidence: Dict[str, float]
    recommended_window: Dict[str, Any]
    fallback_prompt: Optional[str] = None
    byte_ledger: Dict[str, Any]
    event_log: List[Dict[str, Any]]
    evidence_level: EvidenceTag = "SYNTHETIC_AUDIO"


class DispatchWindowRequest(BaseModel):
    turn_id: str
    session_id: str = "demo-session"
    start_sample: int = Field(ge=0)
    length_samples: int = Field(default=8000, ge=1600, le=16000)
    fault_mode: FaultMode = "none"
    rtt_ms: Optional[int] = Field(default=None, ge=10, le=2000)


class DispatchWindowResponse(BaseModel):
    turn: DispatchTurnState
    accepted: bool
    reason: str
    outcome_label: str
    repaired_parse: Dict[str, Optional[int]]
    added_wall_time_ms: float
    payload_bytes: int
    protocol_bytes: int
    needs_confirmation: bool
    confirmation_prompt: Optional[str] = None


class DispatchClearRequest(BaseModel):
    turn_id: str
    session_id: str = "demo-session"


class ByteComparisonRequest(BaseModel):
    turn_duration_ms: int = Field(default=6000, ge=1000, le=30000)
    replay_window_ms: int = Field(default=500, ge=100, le=2000)
    opus_bitrate_kbps: int = Field(default=16, ge=8, le=64)
    fec_overhead_pct: float = Field(default=20.0, ge=0.0, le=100.0)
    ipv6: bool = False
    include_srtp: bool = True
    replay_rate: float = Field(default=0.73, ge=0.0, le=1.0)


class ByteComparisonResponse(BaseModel):
    turn_duration_ms: int
    replay_window_ms: int
    profiles: List[Dict[str, Any]]
    bitrate_sweep: List[Dict[str, Any]]
    crossover_kbps: float
    insight: str


class LatencySimRequest(BaseModel):
    rtt_ms: int = Field(default=120, ge=10, le=1200)
    jitter_ms: int = Field(default=28, ge=0, le=400)
    asr_decode_ms: int = Field(default=145, ge=20, le=1000)
    selector_ms: int = Field(default=12, ge=1, le=200)
    replay_rate: float = Field(default=0.73, ge=0.0, le=1.0)
    loss_prob: float = Field(default=0.04, ge=0.0, le=0.5)
    trials: int = Field(default=1000, ge=100, le=5000)
    seed: int = Field(default=42, ge=0, le=100_000)


class LatencySimResponse(BaseModel):
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    no_replay_p95_ms: float
    confirmation_turn_est_ms: float
    histogram_bins_ms: List[float]
    histogram_counts: List[int]
    note: str


class ComputeEstimateRequest(BaseModel):
    clips: int = Field(default=800, ge=10, le=20000)
    duration_ms: int = Field(default=6000, ge=1000, le=30000)
    window_ms: int = Field(default=500, ge=100, le=2000)
    stride_ms: int = Field(default=100, ge=20, le=1000)
    corruption_variants: int = Field(default=3, ge=1, le=10)
    sec_per_decode: float = Field(default=0.2, gt=0.001, le=5.0)
    gpu_speedup_factor: float = Field(default=14.0, ge=1.0, le=100.0)
    gpu_hourly_usd: float = Field(default=0.69, ge=0.05, le=20.0)
    workers_cpu: int = Field(default=4, ge=1, le=64)


class ComputeEstimateResponse(BaseModel):
    windows_per_clip: int
    decodes_per_clip_variant: int
    total_decodes: int
    serial_hours: float
    cpu_parallel_hours: float
    gpu_minutes: float
    estimated_gpu_usd: float
    recommendation: str
    cache_savings_note: str


class EarlyExitCheckRequest(BaseModel):
    n_clips: int = Field(default=40, ge=10, le=500)
    no_replay_acc: float = Field(default=0.62, ge=0.0, le=1.0)
    best_rule_acc: float = Field(default=0.74, ge=0.0, le=1.0)
    oracle_acc: float = Field(default=0.81, ge=0.0, le=1.0)


class EarlyExitCheckResponse(BaseModel):
    headroom_over_rule_pp: float
    total_recovery_headroom_pp: float
    verdict: str
    action: str


class SplitHashRequest(BaseModel):
    speakers: List[str] = Field(..., min_length=6)
    seed: int = 42


class SplitHashResponse(BaseModel):
    train: List[str]
    dev: List[str]
    test: List[str]
    manifest_sha256: str
    counts: Dict[str, int]
    disjoint_verified: bool
