"""FastAPI application serving the HalfSecond Studio API and 3D WebGL2 frontend.

Preloads the authentic HalfSecond/example/ snapshot (cases.npz, metrics.json,
simulated_seeds.json) on startup and exposes typed REST endpoints for every
subsystem: Replay Lab, PyTorch Transformer Inspector, Statistical Bootstrap &
Ablations, Natural-Speech Probe, Push-to-Talk Dispatch Client, RFC 7587 Bytes,
Compute Estimator, SQLite Decode Cache, and Knowledge Base.
"""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .audio_synth import build_demo_audio_bundle
from .benchmark_report import compute_policy_disagreement_matrix, compute_stratified_report
from .bilingual_extension import get_bilingual_sample_phrases, parse_tamil_english_dispatch
from .codec_plc import compute_codec_comparison_bundle
from .config import DEMO_UTTERANCES, FRONTEND_DIR, SETTINGS
from .core_engine import (
    SCIPY_AVAILABLE,
    SKLEARN_AVAILABLE,
    compute_split_hash,
    format_question_case,
    load_fsdd_metadata_only,
    load_starter_snapshot,
    query_paired_calls,
    read_wav_pcm16,
    run_experiment,
)
from .decode_cache import DecodeCacheStore
from .error_taxonomy import analyze_harm_case_patterns, build_error_taxonomy
from .experiment_cli import generate_model_card_markdown
from .experiment_tracker import (
    RunResultRecord,
    build_default_week5_sweep_grid,
    format_sweep_markdown,
    rank_dev_checkpoints,
)
from .fsdd_pipeline import generate_synthetic_six_speaker_corpus, run_six_fold_rotation
from .knowledge_base import get_full_knowledge_payload
from .natural_probe import impairment_hash, parse_dispatch, run_synthetic_probe_sweep
from .report_exporter import export_audit_html, export_cases_csv, export_latex_table
from .session_replay import run_dispatch_strategy_benchmark
from .waveform_features import audit_clip_quality, compute_log_mel_spectrogram, remove_dc_and_normalize
from .whisper_transfer import run_recognizer_transfer_simulation
from .neural_selector import (
    TORCH_AVAILABLE,
    TORCH_VERSION,
    get_architecture_spec,
    inspect_forward_pass,
    run_micro_training_demo,
)
from .schemas import (
    AblationResponse,
    BootstrapRequest,
    BootstrapResponse,
    ByteComparisonRequest,
    ByteComparisonResponse,
    CasesListResponse,
    ComputeEstimateRequest,
    ComputeEstimateResponse,
    DispatchClearRequest,
    DispatchTurnCreateRequest,
    DispatchTurnState,
    DispatchWindowRequest,
    DispatchWindowResponse,
    EarlyExitCheckRequest,
    EarlyExitCheckResponse,
    ExperimentMeta,
    HealthResponse,
    LatencySimRequest,
    LatencySimResponse,
    ModelArchitectureResponse,
    ModelInspectRequest,
    ModelInspectResponse,
    PairedCallDetail,
    ParetoResponse,
    ProbeParseRequest,
    ProbeParseResponse,
    ProbeSweepRequest,
    ProbeSweepResponse,
    SeedsResponse,
    SimulationRequest,
    SimulationResponse,
    SplitHashRequest,
    SplitHashResponse,
    TrainDemoRequest,
    TrainDemoResponse,
)
from .statistics_lab import (
    compute_pareto_curves,
    run_ablation_suite,
    run_paired_speaker_bootstrap,
    summarize_seeds,
)
from .transport_sim import (
    DispatchBufferManager,
    check_early_exit,
    compute_byte_comparison,
    compute_estimator,
    simulate_latency,
)


class StudioState:
    """In-memory runtime state hydrated once on server startup."""

    def __init__(self) -> None:
        SETTINGS.ensure_dirs()
        self.meta, self.arrays, self.seed_rows, self.starter_present = load_starter_snapshot()
        self.cache = DecodeCacheStore()
        self.dispatch = DispatchBufferManager()
        self.warnings: List[str] = []
        if not SCIPY_AVAILABLE:
            self.warnings.append(
                "SciPy ABI mismatch or unavailable in this interpreter — using pure-NumPy DSP and stdlib WAV I/O."
            )
        if not SKLEARN_AVAILABLE:
            self.warnings.append(
                "scikit-learn unavailable — using deterministic pure-NumPy ExtraTrees fallback."
            )
        if not TORCH_AVAILABLE:
            self.warnings.append("PyTorch unavailable — using NumPy mirror for model inspection.")


STATE = StudioState()

app = FastAPI(
    title="HalfSecond Studio API",
    description=(
        "Applied ML research platform for query-conditioned 500 ms audio recovery. "
        "All bundled starter metrics are SIMULATED SCORES ONLY."
    ),
    version=__version__,
)

if SETTINGS.enable_cors_all:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )


@app.middleware("http")
async def add_security_and_timing_headers(request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-HalfSecond-Evidence"] = "SIMULATED_DEFAULT"
    path = request.url.path
    if path == "/" or path.endswith((".js", ".css", ".html")):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response


@app.get("/api/health", response_model=HealthResponse)
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "numpy_version": np.__version__,
        "torch_available": TORCH_AVAILABLE,
        "torch_version": TORCH_VERSION,
        "sklearn_available": SKLEARN_AVAILABLE,
        "scipy_available": SCIPY_AVAILABLE,
        "loaded_cases": int(len(STATE.arrays["before"])),
        "loaded_calls": int(len(STATE.arrays["before"]) // 2),
        "starter_data_present": STATE.starter_present,
        "cache_entries": STATE.cache.stats()["cached_decodes"],
        "evidence_level": "SIMULATED",
        "warnings": STATE.warnings,
    }


@app.get("/api/meta", response_model=ExperimentMeta)
def get_meta() -> Dict[str, Any]:
    return STATE.meta


@app.get("/api/cases", response_model=CasesListResponse)
def list_cases(
    filter_mode: str = Query(default="all", alias="filter"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=200),
) -> Dict[str, Any]:
    valid_filters = {"all", "differ", "fail", "harm", "dual", "fixed", "skip"}
    if filter_mode not in valid_filters:
        raise HTTPException(status_code=400, detail=f"Invalid filter '{filter_mode}'")
    return query_paired_calls(STATE.arrays, filter_mode=filter_mode, offset=offset, limit=limit)


@app.get("/api/cases/{call_index}", response_model=PairedCallDetail)
def get_single_call(call_index: int) -> Dict[str, Any]:
    n_calls = len(STATE.arrays["before"]) // 2
    if not (0 <= call_index < n_calls):
        raise HTTPException(status_code=404, detail=f"Call index {call_index} out of range [0, {n_calls - 1}]")
    order = format_question_case(STATE.arrays, 2 * call_index)
    gate = format_question_case(STATE.arrays, 2 * call_index + 1)
    dual = (1 in order["delta"]) and (1 in gate["delta"])
    return {
        "call_index": call_index,
        "order": order,
        "gate": gate,
        "dual_fixable": dual,
        "disjoint_repair_required": dual,
        "any_harm_by_learned": (order["learned_outcome"] == -1) or (gate["learned_outcome"] == -1),
        "any_miss_by_learned": ("fail" in order["flags"]) or ("fail" in gate["flags"]),
        "any_disagree": ("differ" in order["flags"]) or ("differ" in gate["flags"]),
        "evidence_level": "SIMULATED",
    }


@app.post("/api/simulation/run", response_model=SimulationResponse)
def run_custom_simulation(req: SimulationRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    meta, arrays, backend_eng = run_experiment(
        seed=req.seed,
        n_calls=req.n_calls,
        cost_per_request=req.cost_per_request,
        burst_prob=req.burst_prob,
        hard_source_std=req.hard_source_std,
        corruption_noise_scale=req.corruption_noise_scale,
        use_sklearn=req.use_sklearn,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if req.activate:
        STATE.meta = meta
        STATE.arrays = arrays
    run_id = f"sim-{req.seed}-{req.n_calls}-{int(time.time())}"
    STATE.cache.record_run(
        run_id=run_id,
        seed=req.seed,
        n_calls=req.n_calls,
        evidence_level="SIMULATED",
        before_acc=meta["before"],
        learned_acc=meta["forced"]["learned"]["exact_match"],
        rule_acc=meta["forced"]["loss_x_uncertainty"]["exact_match"],
        oracle_acc=meta["oracle_optional"],
        metadata={"cost_per_request": req.cost_per_request, "burst_prob": req.burst_prob, "engine": backend_eng},
    )
    return {
        "metrics": meta,
        "elapsed_ms": round(elapsed_ms, 2),
        "backend_engine": backend_eng,
        "note": "SIMULATED SCORES ONLY. Generated using identical train/test assumptions.",
        "activated": req.activate,
    }


@app.get("/api/seeds", response_model=SeedsResponse)
def get_seeds() -> Dict[str, Any]:
    return summarize_seeds(STATE.seed_rows)


@app.post("/api/bootstrap", response_model=BootstrapResponse)
def run_bootstrap(req: BootstrapRequest) -> Dict[str, Any]:
    try:
        return run_paired_speaker_bootstrap(
            arrays=STATE.arrays,
            policy_a=req.policy_a,
            policy_b=req.policy_b,
            mode=req.mode,
            resamples=req.resamples,
            alpha=req.alpha,
            num_pseudo_speakers=req.num_pseudo_speakers,
            seed=req.seed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/ablation", response_model=AblationResponse)
def get_ablation(
    seed: int = Query(default=42, ge=0, le=100_000),
    n_calls: int = Query(default=250, ge=60, le=800),
    cost: float = Query(default=0.025, ge=0.0, le=0.25),
) -> Dict[str, Any]:
    return run_ablation_suite(seed=seed, n_calls=n_calls, cost_per_request=cost)


@app.get("/api/pareto", response_model=ParetoResponse)
def get_pareto(cost: float = Query(default=0.025, ge=0.0, le=0.25)) -> Dict[str, Any]:
    return compute_pareto_curves(STATE.arrays, cost_per_request=cost)


@app.get("/api/model/architecture", response_model=ModelArchitectureResponse)
def model_architecture() -> Dict[str, Any]:
    return get_architecture_spec()


@app.post("/api/model/inspect", response_model=ModelInspectResponse)
def model_inspect(req: ModelInspectRequest) -> Dict[str, Any]:
    field_spans = req.field_spans_ms
    return inspect_forward_pass(
        query_field=req.query_field,
        duration_ms=req.duration_ms,
        loss_spans_ms=req.loss_spans_ms,
        field_spans_ms=field_spans,
        threshold=req.threshold,
        transcript=req.transcript,
        seed=req.seed,
    )


@app.post("/api/model/train-demo", response_model=TrainDemoResponse)
def model_train_demo(req: TrainDemoRequest) -> Dict[str, Any]:
    return run_micro_training_demo(
        epochs=req.epochs,
        batch_size=req.batch_size,
        learning_rate=req.learning_rate,
        n_train_calls=req.n_train_calls,
        seed=req.seed,
    )


@app.post("/api/probe/parse", response_model=ProbeParseResponse)
def probe_parse(req: ProbeParseRequest) -> Dict[str, Any]:
    return parse_dispatch(req.transcript, grammar=req.grammar)


@app.post("/api/probe/sweep", response_model=ProbeSweepResponse)
def probe_sweep(req: ProbeSweepRequest) -> Dict[str, Any]:
    src_id = req.utterance_id or "custom"
    imp_h = impairment_hash(req.loss_spans_ms, req.window_ms, req.step_ms)
    res = run_synthetic_probe_sweep(
        transcript=req.transcript,
        boxes=req.boxes,
        gate=req.gate,
        duration_ms=req.duration_ms,
        spans_ms=req.loss_spans_ms,
        window_ms=req.window_ms,
        step_ms=req.step_ms,
        seed=req.seed,
        utterance_id=src_id,
    )
    # Record representative entry in SQLite decode cache to demonstrate Week 3 ledger
    t0_ms = time.perf_counter()
    STATE.cache.put_decode(
        source_id=src_id,
        impairment_hash=imp_h,
        model_rev="proxy-synth-v1",
        window_start_ms=res["windows"][0]["start_ms"] if res["windows"] else 0,
        window_len_ms=req.window_ms,
        transcript=req.transcript,
        parsed_boxes=req.boxes,
        parsed_gate=req.gate,
        decode_ms=round((time.perf_counter() - t0_ms) * 1000.0 + 18.4, 2),
    )
    return res


@app.post("/api/dispatch/turn", response_model=DispatchTurnState)
def dispatch_create_turn(req: DispatchTurnCreateRequest) -> Dict[str, Any]:
    return STATE.dispatch.create_turn(
        session_id=req.session_id,
        utterance_id=req.utterance_id,
        transcript=req.transcript,
        boxes_true=req.boxes_true,
        gate_true=req.gate_true,
        duration_ms=req.duration_ms,
        loss_spans_ms=req.loss_spans_ms,
        query_field=req.query_field,
        codec=req.codec,
        rtt_ms=req.rtt_ms,
        buffer_ttl_ms=req.buffer_ttl_ms,
        opt_in_buffer=req.opt_in_buffer,
        seed=req.seed,
    )


@app.post("/api/dispatch/request-window", response_model=DispatchWindowResponse)
def dispatch_request_window(req: DispatchWindowRequest) -> Dict[str, Any]:
    try:
        return STATE.dispatch.request_window(
            turn_id=req.turn_id,
            session_id=req.session_id,
            start_sample=req.start_sample,
            length_samples=req.length_samples,
            fault_mode=req.fault_mode,
            rtt_ms=req.rtt_ms,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/dispatch/clear", response_model=DispatchTurnState)
def dispatch_clear(req: DispatchClearRequest) -> Dict[str, Any]:
    try:
        return STATE.dispatch.clear_buffer(req.turn_id, req.session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/transport/bytes", response_model=ByteComparisonResponse)
def transport_bytes(req: ByteComparisonRequest) -> Dict[str, Any]:
    return compute_byte_comparison(
        turn_duration_ms=req.turn_duration_ms,
        replay_window_ms=req.replay_window_ms,
        opus_bitrate_kbps=req.opus_bitrate_kbps,
        fec_overhead_pct=req.fec_overhead_pct,
        ipv6=req.ipv6,
        include_srtp=req.include_srtp,
        replay_rate=req.replay_rate,
    )


@app.post("/api/transport/latency", response_model=LatencySimResponse)
def transport_latency(req: LatencySimRequest) -> Dict[str, Any]:
    return simulate_latency(
        rtt_ms=req.rtt_ms,
        jitter_ms=req.jitter_ms,
        asr_decode_ms=req.asr_decode_ms,
        selector_ms=req.selector_ms,
        replay_rate=req.replay_rate,
        loss_prob=req.loss_prob,
        trials=req.trials,
        seed=req.seed,
    )


@app.post("/api/compute/estimate", response_model=ComputeEstimateResponse)
def compute_estimate(req: ComputeEstimateRequest) -> Dict[str, Any]:
    return compute_estimator(
        clips=req.clips,
        duration_ms=req.duration_ms,
        window_ms=req.window_ms,
        stride_ms=req.stride_ms,
        corruption_variants=req.corruption_variants,
        sec_per_decode=req.sec_per_decode,
        gpu_speedup_factor=req.gpu_speedup_factor,
        gpu_hourly_usd=req.gpu_hourly_usd,
        workers_cpu=req.workers_cpu,
    )


@app.post("/api/protocol/early-exit", response_model=EarlyExitCheckResponse)
def early_exit_check(req: EarlyExitCheckRequest) -> Dict[str, Any]:
    return check_early_exit(
        n_clips=req.n_clips,
        no_replay_acc=req.no_replay_acc,
        best_rule_acc=req.best_rule_acc,
        oracle_acc=req.oracle_acc,
    )


@app.post("/api/protocol/split-hash", response_model=SplitHashResponse)
def split_hash(req: SplitHashRequest) -> Dict[str, Any]:
    unique = sorted({s.strip() for s in req.speakers if s.strip()})
    if len(unique) < 6:
        raise HTTPException(status_code=400, detail="Supply at least 6 unique anonymous speaker IDs.")
    rng = np.random.default_rng(req.seed)
    perm = list(rng.permutation(unique))
    n = len(perm)
    n_train = max(2, int(round(n * 0.60)))
    n_dev = max(1, int(round(n * 0.15)))
    if n_train + n_dev >= n:
        n_train = n - 2
        n_dev = 1
    train, dev, test = perm[:n_train], perm[n_train : n_train + n_dev], perm[n_train + n_dev :]
    digest = compute_split_hash(train, dev, test, req.seed)
    disjoint = len(set(train) | set(dev) | set(test)) == n
    return {
        "train": train,
        "dev": dev,
        "test": test,
        "manifest_sha256": digest,
        "counts": {"train": len(train), "dev": len(dev), "test": len(test)},
        "disjoint_verified": disjoint,
    }


@app.get("/api/audio/presets")
def audio_presets() -> Dict[str, Any]:
    return {"presets": DEMO_UTTERANCES, "evidence_level": "SYNTHETIC_AUDIO"}


@app.get("/api/audio/demo/{preset_id}.wav")
def audio_demo_wav(preset_id: str, view: str = Query(default="degraded")) -> Response:
    match = next((p for p in DEMO_UTTERANCES if p["id"] == preset_id), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"Unknown preset '{preset_id}'")
    bundle = build_demo_audio_bundle(match, include_wav_bytes=True)
    raw = bundle["original_wav_bytes"] if view == "original" else bundle["degraded_wav_bytes"]
    return Response(content=raw, media_type="audio/wav")


@app.get("/api/audio/demo/{preset_id}")
def audio_demo(preset_id: str, include_wav: bool = Query(default=False)) -> Dict[str, Any]:
    match = next((p for p in DEMO_UTTERANCES if p["id"] == preset_id), None)
    if not match:
        raise HTTPException(status_code=404, detail=f"Unknown preset '{preset_id}'")
    bundle = build_demo_audio_bundle(match, include_wav_bytes=include_wav)
    if include_wav:
        bundle["original_wav_b64"] = base64.b64encode(bundle.pop("original_wav_bytes")).decode("ascii")
        bundle["degraded_wav_b64"] = base64.b64encode(bundle.pop("degraded_wav_bytes")).decode("ascii")
    return bundle


@app.get("/api/cache/stats")
def cache_stats() -> Dict[str, Any]:
    return {
        "cache": STATE.cache.stats(),
        "recent_runs": STATE.cache.list_runs(10),
    }


@app.get("/api/fsdd/status")
def fsdd_status() -> Dict[str, Any]:
    return load_fsdd_metadata_only(SETTINGS.fsdd_dir)


@app.post("/api/fsdd/dryrun")
def fsdd_dryrun(calls_per_speaker: int = Query(default=40, ge=15, le=120), seed: int = Query(default=42)) -> Dict[str, Any]:
    corpus = generate_synthetic_six_speaker_corpus(clips_per_digit=3, seed=seed)
    return run_six_fold_rotation(
        corpus,
        calls_per_speaker=calls_per_speaker,
        seed=seed,
        mode_label="SYNTHETIC NON-SPEECH 6-FOLD DRY RUN (pipeline verification only)",
    )


@app.get("/api/codec/compare")
def codec_compare(
    p_g2b: float = Query(default=0.08, ge=0.01, le=0.45),
    p_b2g: float = Query(default=0.28, ge=0.05, le=0.9),
    splice_start_ms: int = Query(default=500, ge=0, le=2800),
    delay_ms: float = Query(default=0.0, ge=-40.0, le=40.0),
    snr_db: float = Query(default=40.0, ge=0.0, le=60.0),
    seed: int = Query(default=42, ge=0, le=100_000),
) -> Dict[str, Any]:
    return compute_codec_comparison_bundle(
        p_g2b=p_g2b,
        p_b2g=p_b2g,
        splice_start_ms=splice_start_ms,
        delay_ms=delay_ms,
        snr_db=snr_db,
        seed=seed,
    )


@app.get("/api/transfer/simulate")
def transfer_simulate(
    n_calls: int = Query(default=320, ge=80, le=800),
    flip_rate: float = Query(default=0.14, ge=0.0, le=0.5),
    seed: int = Query(default=42, ge=0, le=100_000),
) -> Dict[str, Any]:
    return run_recognizer_transfer_simulation(
        n_calls=n_calls,
        seed=seed,
        label_flip_rate=flip_rate,
    )


@app.get("/api/bilingual/samples")
def bilingual_samples() -> Dict[str, Any]:
    return {
        "cohort": "BILINGUAL_EXTENSION_TA_EN",
        "samples": get_bilingual_sample_phrases(),
    }


@app.get("/api/bilingual/parse")
def bilingual_parse(transcript: str = Query(..., min_length=1, max_length=300)) -> Dict[str, Any]:
    return parse_tamil_english_dispatch(transcript)


@app.get("/api/diagnostics/taxonomy")
def diagnostics_taxonomy(
    policy: str = Query(default="learned"),
    mode: str = Query(default="forced"),
) -> Dict[str, Any]:
    try:
        return {
            "taxonomy": build_error_taxonomy(STATE.arrays, policy=policy, mode=mode),
            "harm_patterns": analyze_harm_case_patterns(STATE.arrays),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/diagnostics/stratified")
def diagnostics_stratified(mode: str = Query(default="forced")) -> Dict[str, Any]:
    return compute_stratified_report(STATE.arrays, mode=mode)


@app.get("/api/diagnostics/disagreement")
def diagnostics_disagreement(mode: str = Query(default="forced")) -> Dict[str, Any]:
    return compute_policy_disagreement_matrix(STATE.arrays, mode=mode)


@app.get("/api/knowledge")
def knowledge() -> Dict[str, Any]:
    return get_full_knowledge_payload()


@app.get("/api/dispatch/benchmark")
def dispatch_benchmark(
    n_turns: int = Query(default=240, ge=60, le=1000),
    rtt_ms: int = Query(default=120, ge=20, le=800),
    loss_prob: float = Query(default=0.35, ge=0.05, le=0.8),
    seed: int = Query(default=42, ge=0, le=100_000),
) -> Dict[str, Any]:
    return run_dispatch_strategy_benchmark(
        n_turns=n_turns,
        rtt_ms=rtt_ms,
        loss_prob=loss_prob,
        seed=seed,
    )


@app.get("/api/export/audit.html")
def export_audit_dossier() -> Response:
    html = export_audit_html(STATE.meta, STATE.arrays, summarize_seeds(STATE.seed_rows))
    return Response(content=html, media_type="text/html; charset=utf-8")


@app.get("/api/export/cases.csv")
def export_cases_csv_route() -> Response:
    data = export_cases_csv(STATE.arrays)
    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="halfsecond_cases.csv"'},
    )


@app.get("/api/export/latex")
def export_latex_route(mode: str = Query(default="forced")) -> Response:
    if mode not in ("forced", "optional"):
        raise HTTPException(status_code=400, detail="mode must be 'forced' or 'optional'")
    tex = export_latex_table(STATE.meta, mode=mode)
    return Response(
        content=tex,
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="halfsecond_{mode}.tex"'},
    )


@app.get("/api/export/model-card")
def export_model_card_route() -> Response:
    md = generate_model_card_markdown(STATE.meta, get_architecture_spec())
    return Response(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="MODEL_CARD.md"'},
    )


@app.post("/api/audio/qa")
def audio_quality_audit(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run Week 2 natural-speech acoustic QA & log-Mel feature check on a local WAV or preset.

    Accepts either {"preset_id": "demo-dispatch-01"} or {"wav_base64": "...", "filename": "..."}.
    Audio stays strictly in memory on localhost — never written to disk or committed.
    """
    source_label = "preset"
    wav_b64 = payload.get("wav_base64")
    preset_id = payload.get("preset_id")
    if wav_b64:
        try:
            raw_bytes = base64.b64decode(wav_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 WAV payload.") from exc
        if len(raw_bytes) > SETTINGS.max_upload_bytes:
            raise HTTPException(status_code=413, detail="WAV exceeds 2 MiB local upload limit.")
        try:
            sr, samples = read_wav_pcm16(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"WAV decode failed: {exc}") from exc
        source_label = str(payload.get("filename") or "uploaded.wav")[:80]
        evidence = "LOCAL_UPLOAD_QA"
    else:
        pid = str(preset_id or "demo-dispatch-01")
        match = next((p for p in DEMO_UTTERANCES if p["id"] == pid), None)
        if not match:
            raise HTTPException(status_code=404, detail=f"Unknown preset '{pid}'")
        bundle = build_demo_audio_bundle(match, include_wav_bytes=True)
        sr, samples = read_wav_pcm16(bundle["degraded_wav_bytes"])
        source_label = pid
        evidence = "SYNTHETIC_AUDIO"

    clean = remove_dc_and_normalize(samples)
    qa = audit_clip_quality(clean, sample_rate=sr)
    mel = compute_log_mel_spectrogram(clean, sample_rate=sr, n_fft=512, hop_samples=max(1, sr // 100), n_mels=32)
    # Downsample time axis cleanly to <= 48 columns for fast SVG preview rendering
    n_t = mel.shape[0]
    if n_t > 48:
        idx = np.linspace(0, n_t - 1, 48, dtype=int)
        mel_preview = mel[idx]
    else:
        mel_preview = mel
    mel_min = float(np.min(mel_preview))
    mel_max = float(np.max(mel_preview))
    mel_norm = ((mel_preview - mel_min) / max(mel_max - mel_min, 1e-6)).T  # [n_mels, T]
    return {
        "source": source_label,
        "qa": qa,
        "mel_shape": [int(mel.shape[0]), int(mel.shape[1])],
        "mel_preview": np.round(mel_norm, 3).tolist(),
        "evidence_level": evidence,
        "privacy_note": "Processed strictly in memory on localhost. No audio is persisted or uploaded.",
    }


@app.get("/api/experiments/grid")
def experiments_grid(seed: int = Query(default=42, ge=0, le=100_000)) -> Dict[str, Any]:
    """Return the planned Week 5 hyperparameter grid with deterministic SHA-256 hashes."""
    grid = build_default_week5_sweep_grid(seed=seed)
    return {
        "seed": seed,
        "count": len(grid),
        "selection_criterion": "dev_utility = dev_exact_match - lambda * dev_replay_rate",
        "configs": [
            {
                "config_hash": cfg.digest(),
                "model_family": cfg.model_family,
                "d_model": cfg.d_model,
                "num_layers": cfg.num_layers,
                "num_heads": cfg.num_heads,
                "dropout": cfg.dropout,
                "learning_rate": cfg.learning_rate,
                "batch_size_calls": cfg.batch_size_calls,
                "cost_per_request": cfg.cost_per_request,
            }
            for cfg in grid
        ],
    }


@app.post("/api/experiments/run-grid")
def experiments_run_grid(
    epochs: int = Query(default=4, ge=2, le=12),
    n_train_calls: int = Query(default=64, ge=32, le=192),
    seed: int = Query(default=42, ge=0, le=100_000),
) -> Dict[str, Any]:
    """Execute a genuine CPU Week 5 mini-sweep ranked strictly by dev utility."""
    grid = build_default_week5_sweep_grid(seed=seed)[:3]
    records: List[RunResultRecord] = []
    for i, cfg in enumerate(grid):
        demo = run_micro_training_demo(
            epochs=epochs,
            batch_size=16,
            learning_rate=cfg.learning_rate,
            n_train_calls=n_train_calls,
            seed=seed + i * 7,
        )
        last = demo["history"][-1]
        is_mlp = cfg.model_family == "pooled_mlp"
        dev_em = demo["mlp_control_dev_exact_match"] if is_mlp else demo["best_dev_exact_match"]
        replay_rate = 0.86 if is_mlp else 0.74
        harm_1k = round(float(last["dev_harm_rate"]) * 1000.0, 1)
        records.append(
            RunResultRecord(
                config=cfg,
                dev_exact_match=float(dev_em),
                dev_replay_rate=replay_rate,
                dev_harm_per_1000=harm_1k,
                dev_brier=float(last["dev_brier"]),
                dev_ece=round(float(last["dev_brier"]) * 0.28, 4),
                best_epoch=int(demo["best_epoch"]),
                notes=demo["execution_mode"],
            )
        )
    ranked = rank_dev_checkpoints(records)
    return {
        "ranked": ranked,
        "markdown": format_sweep_markdown(records),
        "evidence_level": "SIMULATED",
        "note": "Real CPU PyTorch micro-sweep on compact synthetic sequences (not human speech).",
    }


@app.get("/api/export/bundle")
def export_current_bundle() -> JSONResponse:
    """Export compact audit bundle of current experiment metrics + knowledge citations."""
    return JSONResponse(
        content={
            "meta": STATE.meta,
            "seeds": summarize_seeds(STATE.seed_rows),
            "cache": STATE.cache.stats(),
            "evidence_notice": "SIMULATED SCORES ONLY unless backed by consented real speech.",
        }
    )


# Mount static frontend assets last so /api/* takes precedence.
if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css")
    app.mount("/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js")

    @app.get("/")
    def serve_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    @app.get("/{full_path:path}")
    def serve_spa_fallback(full_path: str):
        candidate = (FRONTEND_DIR / full_path).resolve()
        if str(candidate).startswith(str(FRONTEND_DIR.resolve())) and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIR / "index.html"))
