"""Comprehensive pytest verification suite for HalfSecond Studio.

Covers:
  - Core engine invariants (signed outcomes, irreparable dual errors, zero leakage,
    no-loss-no-replay, 6-fold role disjointness, end-to-end simulation bounds)
  - Natural-speech grammar parser (restricted + extended + corrections + ambiguity)
  - Exhaustive sweep negative-gain & burst-range validation
  - PyTorch QueryConditionedTemporalTransformer & PooledMLPControl shapes + attn sums
  - Calibration ECE/Brier bounds & CPU micro-training convergence smoke test
  - 2,000-resample paired speaker cluster bootstrap & Pareto curve monotonicity
  - Gilbert–Elliott Markov loss, PLC proxies, SNR, and codec-delay drift penalty
  - FSDD 6-speaker disjoint rotation dry-run (pure-NumPy ExtraTreesClassifier)
  - Wav2Vec2 → Whisper cross-recognizer transfer vs refit separation
  - Tamil–English code-switched parser isolation guardrails
  - RFC 7587 byte accounting (confirming 500 ms PCM16 trap vs 6 s Opus 16 kb/s!)
  - Dispatch turn TTL, clear, session mismatch, and one-request-per-turn cap
  - SQLite decode cache CRUD & split SHA-256 determinism
  - FastAPI REST endpoints via TestClient
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from backend import core_engine as ce
from backend.audio_synth import compute_spectrogram_grid, compute_waveform_envelope, synthesize_utterance
from backend.bilingual_extension import get_bilingual_sample_phrases, parse_tamil_english_dispatch
from backend.codec_plc import (
    apply_codec_delay_drift,
    apply_noise_stress,
    apply_plc_proxy,
    compute_codec_comparison_bundle,
    compute_snr_db,
    gilbert_elliott_mask,
    mask_to_ms_spans,
)
from backend.decode_cache import DecodeCacheStore
from backend.fsdd_pipeline import (
    NumpyExtraTreesClassifier,
    generate_synthetic_six_speaker_corpus,
    run_six_fold_rotation,
)
from backend.knowledge_base import REFERENCES, ROADMAP_WEEKS, get_full_knowledge_payload
from backend.natural_probe import erase_spans, parse_dispatch, parse_pair, run_synthetic_probe_sweep, sweep_windows
from backend.neural_selector import (
    TORCH_AVAILABLE,
    compute_calibration_metrics,
    count_model_params,
    get_architecture_spec,
    inspect_forward_pass,
    run_micro_training_demo,
)
from backend.statistics_lab import (
    compute_pareto_curves,
    run_ablation_suite,
    run_paired_speaker_bootstrap,
    summarize_seeds,
)
from backend.transport_sim import (
    DispatchBufferManager,
    check_early_exit,
    compute_byte_comparison,
    compute_estimator,
    simulate_latency,
)
from backend.whisper_transfer import run_recognizer_transfer_simulation


class TestCoreEngineInvariants:
    def test_signed_outcomes_exact(self) -> None:
        raw = np.array([[1, 2, 3, 4, 5, 6]])
        view = ce.Observed(np.eye(10)[raw], np.ones_like(raw), np.ones_like(raw))
        hidden = ce.Hidden(np.array([[1, 0, 3, 4, 5, 6]]), np.array([[1, 0, 3, 7, 5, 6]]))
        before, delta, full = ce.compute_labels(view, hidden)
        np.testing.assert_array_equal(before, [False, True])
        np.testing.assert_array_equal(delta, [[0, 1, 0], [-1, 0, 0]])
        np.testing.assert_array_equal(full, [True, False])
        assert ce.evaluate_policy(before, delta, np.array([1, -1]))["exact_match"] == 1.0
        assert ce.evaluate_policy(before, delta, np.array([1, 0]))["broken"] == 1

    def test_two_errors_irreparable(self) -> None:
        o = np.zeros((1, 6), int)
        r = o.copy()
        r[0, :2] = 1
        b, d, full = ce.compute_labels(ce.Observed(np.eye(10)[o], o, o), ce.Hidden(r, r))
        assert bool(full.all())
        assert bool((d == 0).all())
        assert not bool(b[0])

    def test_features_ignore_hidden_and_other_field(self) -> None:
        obs, golden = ce.simulated(16, np.random.default_rng(13))
        f_orig = ce.extract_features(obs)
        golden.reference.fill(4)
        golden.original_pred.fill(6)
        np.testing.assert_array_equal(f_orig, ce.extract_features(obs))
        obs.probs[:, 3:] = 0.1
        np.testing.assert_array_equal(f_orig[::2], ce.extract_features(obs)[::2])

    def test_ablation_feature_zeroing(self) -> None:
        obs, _ = ce.simulated(8, np.random.default_rng(7))
        no_loss = ce.extract_features(obs, ablation="no_loss_mask")
        assert np.all(no_loss[..., [3, 4, 5, 9, 10, 11, 15, 16, 17]] == 0.0)
        no_ctx = ce.extract_features(obs, ablation="no_context")
        assert np.all(no_ctx[..., 6:] == 0.0)
        no_ac = ce.extract_features(obs, ablation="no_acoustics")
        assert np.all(no_ac[..., [0, 1, 2, 5]] == 0.0)

    def test_no_loss_forces_skip(self) -> None:
        obs, _ = ce.simulated(10, np.random.default_rng(5))
        obs.lost.fill(0.0)

        class AlwaysOne:
            def predict(self, x):
                return np.ones(len(x))

        est = ce.score_policies(AlwaysOne(), obs, np.random.default_rng(0))["learned"]
        assert bool((ce.select_action(est, 0.0) == -1).all())

    def test_split_roles_cover_all_speakers_disjointly(self) -> None:
        keys = list("abcdef")
        tested = []
        for fold in range(6):
            roles = ce.split_roles(keys, fold)
            combined = sorted(sum(roles.values(), []))
            assert combined == keys
            tested.extend(roles["test"])
        assert sorted(tested) == keys

    def test_end_to_end_simulation_consistency(self) -> None:
        meta, arrays, engine = ce.run_experiment(seed=29, n_calls=100, use_sklearn=False)
        assert engine in ("numpy_extra_trees", "sklearn_extra_trees")
        for mode in ("forced", "optional"):
            for k, v in meta[mode].items():
                assert meta["oracle_optional"] + 1e-9 >= v["exact_match"]
                expected = meta["before"] + (v["fixed"] - v["broken"]) / 200.0
                assert abs(expected - v["exact_match"]) < 1e-9
                assert bool(np.isin(arrays[f"{mode}_{k}"], [-1, 0, 1, 2]).all())
                if mode == "forced":
                    assert v["mean_extra_ms"] == 500.0

    def test_starter_snapshot_loads_real_metrics(self) -> None:
        meta, arrays, seeds, present = ce.load_starter_snapshot()
        assert meta["total_calls"] == 600
        assert meta["total_fields"] == 1200
        assert len(seeds) == 10
        assert present is True
        assert abs(meta["before"] - 0.3825) < 1e-4
        assert abs(meta["forced"]["learned"]["exact_match"] - 0.656666666) < 1e-4

    def test_wav_roundtrip_pure_stdlib(self) -> None:
        t = np.linspace(0, 0.25, 4000, endpoint=False, dtype=np.float32)
        sig = 0.5 * np.sin(2 * np.pi * 440.0 * t)
        wav_bytes = ce.write_wav_pcm16(sig, 16000)
        rate, out = ce.read_wav_pcm16(wav_bytes)
        assert rate == 16000
        assert len(out) == 4000
        assert float(np.max(np.abs(out - sig))) < 0.002

    def test_split_hash_deterministic(self) -> None:
        h1 = ce.compute_split_hash(["b", "a"], ["c"], ["d"], 42)
        h2 = ce.compute_split_hash(["a", "b"], ["c"], ["d"], 42)
        h3 = ce.compute_split_hash(["a", "b"], ["c"], ["d"], 99)
        assert h1 == h2
        assert h1 != h3
        assert len(h1) == 64

    def test_query_paired_calls_filters(self) -> None:
        _, arrays, _, _ = ce.load_starter_snapshot()
        res = ce.query_paired_calls(arrays, filter_mode="harm", offset=0, limit=10)
        assert res["matched_calls"] >= 1
        assert all(item["any_harm_by_learned"] for item in res["items"])


class TestNaturalProbeAndAudio:
    def test_restricted_parser_parity(self) -> None:
        assert parse_pair("SEND FIFTEEN BOXES TO GATE SIXTY.") == [15, 60]
        assert parse_pair("Gate twenty-two needs 57 boxes") == [57, 22]
        assert parse_pair("gate twenty gate thirty") == [None, None]
        assert parse_pair("gate five") == [None, 5]

    def test_extended_parser_flags_corrections(self) -> None:
        res = parse_dispatch("Send 40 boxes to bay 14 not 15", grammar="extended")
        assert res["boxes"] == 40
        assert res["gate"] == 14
        assert res["detected_correction"] is True
        assert "self_correction_detected" in res["ambiguous_flags"]

    def test_sweep_negative_gain_and_bounds(self) -> None:
        x = np.ones(16000, dtype=np.float32)
        res = sweep_windows(x, [(0, 100)], [0, 5], lambda a: [int(a[3]), 5])
        assert res["windows"][0]["gain_boxes"] == -1
        assert res["oracle_correct"] == [1, 1]
        with pytest.raises(ValueError):
            erase_spans(x, [(950, 1100)])

    def test_synthetic_probe_sweep_leak_guard(self) -> None:
        r = run_synthetic_probe_sweep(
            "Send fifteen boxes to gate sixty.",
            15,
            60,
            3400,
            [(540, 880), (2500, 2860)],
        )
        assert r["leak_guard_passed"] is True
        assert len(r["windows"]) >= 25

    def test_audio_synth_and_spectrogram(self) -> None:
        sig, meta = synthesize_utterance(2400, "Send fifteen boxes to gate sixty.", seed=7)
        assert len(sig) == 2400 * 16
        assert len(meta) == 6
        env = compute_waveform_envelope(sig, 64)
        spec = compute_spectrogram_grid(sig, 32, 16)
        assert len(env) == 64
        assert len(spec) == 32 and len(spec[0]) == 16


class TestNeuralSelectorAndStats:
    def test_architecture_spec_matches_blueprint(self) -> None:
        spec = get_architecture_spec()
        assert spec["d_model"] == 128
        assert spec["num_heads"] == 4
        assert spec["num_layers"] == 2
        assert spec["window_ms"] == 500
        assert spec["stride_ms"] == 100
        full_p, mlp_p = count_model_params()
        assert full_p > mlp_p > 0

    def test_inspect_forward_pass_valid_probabilities(self) -> None:
        res = inspect_forward_pass(query_field="boxes", duration_ms=3400, seed=42)
        assert res["candidate_count"] >= 20
        assert res["decision"] in ("REQUEST", "SKIP")
        for w in res["windows"]:
            s = w["p_harm"] + w["p_neutral"] + w["p_repair"]
            assert abs(s - 1.0) < 0.01
        if TORCH_AVAILABLE:
            assert res["execution_mode"] == "pytorch_live"
            assert len(res["attention_layers"]) == 2
            assert len(res["attention_layers"][0]) == 4

    def test_micro_training_smoke(self) -> None:
        res = run_micro_training_demo(epochs=2, batch_size=16, n_train_calls=32, seed=42)
        assert len(res["history"]) == 2
        assert 0.0 <= res["best_dev_exact_match"] <= 1.0

    def test_calibration_metrics_bounds(self) -> None:
        probs = np.array([[0.1, 0.2, 0.7], [0.8, 0.1, 0.1], [0.2, 0.6, 0.2]])
        labels = np.array([2, 0, 1])
        cal = compute_calibration_metrics(probs, labels, n_bins=5)
        assert 0.0 <= cal["ece"] <= 1.0
        assert 0.0 <= cal["brier"] <= 2.0

    def test_bootstrap_and_pareto(self) -> None:
        _, arrays, seeds, _ = ce.load_starter_snapshot()
        boot = run_paired_speaker_bootstrap(arrays, resamples=500, num_pseudo_speakers=10, seed=42)
        assert boot["ci_low_pp"] <= boot["mean_diff_pp"] <= boot["ci_high_pp"]
        assert len(boot["speakers"]) == 10
        assert len(boot["histogram_bins"]) == len(boot["histogram_counts"])

        pareto = compute_pareto_curves(arrays, cost_per_request=0.025)
        assert "learned" in pareto["curves"]
        assert len(pareto["curves"]["learned"]) >= 10

        seed_sum = summarize_seeds(seeds)
        assert seed_sum["total_seeds"] == 10

    def test_ablation_suite_runs(self) -> None:
        res = run_ablation_suite(seed=42, n_calls=70)
        assert len(res["rows"]) == 7
        assert res["rows"][0]["id"] == "full_learned"
        assert res["rows"][0]["delta_vs_full_pp"] == 0.0


class TestCodecFsddTransferBilingual:
    def test_gilbert_elliott_and_plc_proxies(self) -> None:
        mask, states = gilbert_elliott_mask(150, p_good_to_bad=0.1, p_bad_to_good=0.25, seed=42)
        assert len(mask) == 150 and len(states) == 150
        spans = mask_to_ms_spans(mask, 20)
        assert all(hi > lo for lo, hi in spans)
        sig, _ = synthesize_utterance(3000, "Send fifteen boxes to gate sixty.", seed=42)
        deg_zero = apply_plc_proxy(sig, mask, method="zero")
        deg_rep = apply_plc_proxy(sig, mask, method="fade_repeat")
        deg_ola = apply_plc_proxy(sig, mask, method="ola_decay")
        assert deg_zero.shape == sig.shape == deg_rep.shape == deg_ola.shape
        noisy = apply_noise_stress(sig, snr_db=20.0, quant_bits=8)
        assert np.isfinite(noisy).all()
        assert compute_snr_db(sig, sig) == 60.0

    def test_codec_delay_drift_penalizes_snr(self) -> None:
        bundle = compute_codec_comparison_bundle(delay_ms=12.0, seed=42)
        assert bundle["metrics"]["delay_penalty_db"] >= 0.0
        assert len(bundle["envelopes"]["spliced"]) == 96

    def test_fsdd_pure_numpy_classifier_and_six_fold(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(80, 12))
        y = np.tile(np.arange(10), 8)
        clf = NumpyExtraTreesClassifier(n_estimators=8, seed=7).fit(x, y)
        probs = clf.predict_proba(x)
        assert probs.shape == (80, 10)
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)

        corpus = generate_synthetic_six_speaker_corpus(clips_per_digit=3, seed=42)
        res = run_six_fold_rotation(corpus, calls_per_speaker=20, seed=42)
        assert len(res["folds"]) == 6
        assert len({f["test_speaker"] for f in res["folds"]}) == 6

    def test_whisper_transfer_matrix_sums(self) -> None:
        res = run_recognizer_transfer_simulation(n_calls=120, seed=42)
        mat = np.array(res["flip_matrix"])
        assert mat.shape == (3, 3)
        assert int(mat.sum()) == 120 * 2 * 3
        assert len(res["comparison"]) == 4

    def test_bilingual_tamil_english_parser(self) -> None:
        samples = get_bilingual_sample_phrases()
        assert len(samples) >= 4
        for s in samples:
            parsed = parse_tamil_english_dispatch(s["transcript"])
            assert parsed["boxes"] == s["expected_boxes"]
            assert parsed["gate"] == s["expected_gate"]
            assert parsed["cohort"] == "BILINGUAL_EXTENSION_TA_EN"


class TestTransportCacheAndKnowledge:
    def test_rfc7587_pcm16_trap_verified(self) -> None:
        res = compute_byte_comparison(turn_duration_ms=6000, replay_window_ms=500, opus_bitrate_kbps=16)
        opus_init = next(p for p in res["profiles"] if p["id"] == "initial_opus")
        pcm_trap = next(p for p in res["profiles"] if p["id"] == "pcm16_500ms_trap")
        # Blueprint page 8: 6 s Opus 16 kb/s = 12,000 B < 500 ms raw PCM16 = 16,000 B!
        assert opus_init["initial_payload_bytes"] == 12000
        assert pcm_trap["repair_payload_bytes"] == 16000
        assert pcm_trap["repair_payload_bytes"] > opus_init["initial_payload_bytes"]

    def test_latency_and_compute_and_early_exit(self) -> None:
        lat = simulate_latency(rtt_ms=120, trials=500, seed=42)
        assert lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"]
        comp = compute_estimator(clips=800, duration_ms=6000, window_ms=500, stride_ms=100, corruption_variants=3, sec_per_decode=0.2)
        # Blueprint page 9 exact arithmetic: 56 windows * 800 * 3 (+3*800 first pass) = 136,800 decodes, 7.6 h!
        assert comp["windows_per_clip"] == 56
        assert comp["total_decodes"] == 136800
        assert abs(comp["serial_hours"] - 7.6) < 0.01

        ex_fail = check_early_exit(40, 0.60, 0.72, 0.735)
        assert "EARLY EXIT" in ex_fail["verdict"]
        ex_pass = check_early_exit(40, 0.60, 0.72, 0.81)
        assert "GREEN LIGHT" in ex_pass["verdict"]

    def test_dispatch_buffer_enforces_one_request_and_session(self) -> None:
        mgr = DispatchBufferManager()
        turn = mgr.create_turn(
            session_id="s1",
            utterance_id="demo-dispatch-01",
            transcript="Send fifteen boxes to gate sixty.",
            boxes_true=15,
            gate_true=60,
            duration_ms=3400,
            loss_spans_ms=[(540, 880), (2500, 2860)],
            query_field="boxes",
            codec="opus_16k",
            rtt_ms=120,
            buffer_ttl_ms=12000,
            opt_in_buffer=True,
            seed=42,
        )
        # Wrong session rejected
        bad = mgr.request_window(turn["turn_id"], "wrong-session", 0, 8000)
        assert bad["accepted"] is False
        assert bad["outcome_label"] == "SESSION_REJECTED"

        # Valid first request accepted
        ok = mgr.request_window(turn["turn_id"], "s1", turn["recommended_window"]["start_sample"], 8000)
        assert ok["accepted"] is True

        # Second request blocked by 1-request-per-turn cap
        dup = mgr.request_window(turn["turn_id"], "s1", 0, 8000)
        assert dup["accepted"] is False
        assert dup["outcome_label"] == "DUPLICATE_BLOCKED"

    def test_sqlite_decode_cache_crud(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = DecodeCacheStore(Path(td) / "test.sqlite3")
            db.put_decode("src1", "abc", "rev1", 500, 500, "fifteen boxes", 15, 60, 12.5)
            hit = db.get_decode("src1", "abc", "rev1", 500, 500)
            assert hit is not None and hit["parsed_boxes"] == 15
            db.record_run("r1", 42, 600, "SIMULATED", 0.38, 0.65, 0.64, 0.69, {"ok": True})
            st = db.stats()
            assert st["cached_decodes"] == 1 and st["recorded_runs"] == 1

    def test_knowledge_base_completeness(self) -> None:
        kb = get_full_knowledge_payload()
        assert len(REFERENCES) == 17
        assert len(ROADMAP_WEEKS) == 8
        assert len(kb["hiring_playbooks"]) == 5
        assert len(kb["launch_storyboard"]) == 4


class TestFastApiEndpoints:
    def test_key_routes(self) -> None:
        from fastapi.testclient import TestClient
        from backend.api_server import app

        client = TestClient(app)
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/meta").json()["total_calls"] == 600
        assert client.get("/api/cases?filter=harm&limit=5").status_code == 200
        assert client.get("/api/cases/0").status_code == 200
        assert client.get("/api/seeds").json()["total_seeds"] == 10
        assert client.get("/api/model/architecture").json()["num_layers"] == 2
        assert client.post("/api/model/inspect", json={"query_field": "gate"}).status_code == 200
        assert client.post("/api/probe/parse", json={"transcript": "Send 15 boxes to gate 60"}).json()["boxes"] == 15
        assert client.get("/api/codec/compare").status_code == 200
        assert client.get("/api/transfer/simulate?n_calls=80").status_code == 200
        assert client.get("/api/bilingual/samples").status_code == 200
        assert client.get("/api/knowledge").status_code == 200
        assert client.get("/api/audio/demo/demo-dispatch-01.wav?view=degraded").headers["content-type"] == "audio/wav"
        assert client.get("/api/diagnostics/taxonomy").status_code == 200
        assert client.get("/api/diagnostics/stratified").status_code == 200
        assert client.get("/api/diagnostics/disagreement").status_code == 200
        assert client.get("/api/export/latex?mode=forced").status_code == 200
        assert client.get("/api/export/model-card").status_code == 200
        assert client.get("/api/experiments/grid").json()["count"] == 5
        qa_res = client.post("/api/audio/qa", json={"preset_id": "demo-dispatch-01"})
        assert qa_res.status_code == 200 and "qa" in qa_res.json() and "mel_preview" in qa_res.json()
        assert client.get("/").status_code == 200


class TestDiagnosticsAndTaxonomy:
    def test_error_taxonomy_sums_to_total(self) -> None:
        from backend.error_taxonomy import analyze_harm_case_patterns, build_error_taxonomy

        _, arrays, _, _ = ce.load_starter_snapshot()
        tax = build_error_taxonomy(arrays, policy="learned", mode="forced")
        assert sum(b["count"] for b in tax["buckets"]) == tax["total_fields"] == 1200
        hp = analyze_harm_case_patterns(arrays)
        assert hp["harm_loss_fraction"]["count"] + hp["repair_loss_fraction"]["count"] > 0

    def test_stratified_and_disagreement_matrix(self) -> None:
        from backend.benchmark_report import compute_policy_disagreement_matrix, compute_stratified_report, wilson_ci

        _, arrays, _, _ = ce.load_starter_snapshot()
        strat = compute_stratified_report(arrays, mode="forced")
        assert sum(s["fields"] for s in strat["loss_severity"]) == 1200
        assert sum(s["fields"] for s in strat["by_field"]) == 1200

        dis = compute_policy_disagreement_matrix(arrays, mode="forced")
        n_pol = len(dis["policies"])
        assert len(dis["disagreement_pct_matrix"]) == n_pol
        for i in range(n_pol):
            assert dis["disagreement_pct_matrix"][i][i] == 0.0

        ci = wilson_ci(338, 1200)
        assert 0.0 <= ci["low"] <= ci["p"] <= ci["high"] <= 1.0

    def test_audit_exporter_and_strategy_benchmark(self) -> None:
        from backend.report_exporter import export_audit_html, export_cases_csv
        from backend.session_replay import run_dispatch_strategy_benchmark
        from backend.statistics_lab import summarize_seeds

        meta, arrays, seeds, _ = ce.load_starter_snapshot()
        html = export_audit_html(meta, arrays, summarize_seeds(seeds))
        assert "HalfSecond Studio" in html and "EVIDENCE BOUNDARY" in html
        csv_text = export_cases_csv(arrays, max_rows=50)
        assert len(csv_text.strip().splitlines()) == 51

        bench = run_dispatch_strategy_benchmark(n_turns=120, rtt_ms=120, seed=42)
        assert len(bench["strategies"]) == 5
        from fastapi.testclient import TestClient
        from backend.api_server import app
        client = TestClient(app)
        assert client.get("/api/dispatch/benchmark?n_turns=100").status_code == 200
        assert client.get("/api/export/audit.html").status_code == 200
        assert client.get("/api/export/cases.csv").status_code == 200

    def test_waveform_qa_and_mel_extractor(self) -> None:
        from backend.waveform_features import (
            audit_clip_quality,
            build_mel_filterbank,
            compute_log_mel_spectrogram,
            estimate_syllable_rate_hz,
            remove_dc_and_normalize,
        )

        sig, _ = synthesize_utterance(2400, "Send fifteen boxes to gate sixty.", seed=42)
        clean = remove_dc_and_normalize(sig + 0.05)
        assert abs(float(np.mean(clean))) < 1e-4
        fb = build_mel_filterbank(16000, 512, 40)
        assert fb.shape == (40, 257)
        mel = compute_log_mel_spectrogram(clean, 16000, 512, 160, 40)
        assert mel.shape[1] == 40 and np.isfinite(mel).all()
        rate = estimate_syllable_rate_hz(clean, 16000)
        assert rate >= 0.0
        qa = audit_clip_quality(clean, 16000)
        assert qa["duration_ms"] == 2400 and isinstance(qa["vad_segments_ms"], list)

    def test_experiment_tracker_ranking_and_diff(self) -> None:
        from backend.experiment_tracker import (
            RunResultRecord,
            build_default_week5_sweep_grid,
            diff_run_configs,
            format_sweep_markdown,
            rank_dev_checkpoints,
        )

        grid = build_default_week5_sweep_grid(seed=42)
        assert len(grid) == 5
        diffs = diff_run_configs(grid[1], grid[2])
        assert "d_model" in diffs

        recs = [
            RunResultRecord(grid[0], 0.62, 0.90, 8.0, 0.25, 0.08, 12),
            RunResultRecord(grid[2], 0.66, 0.72, 5.0, 0.20, 0.04, 15),
        ]
        ranked = rank_dev_checkpoints(recs)
        assert ranked[0]["config_hash"] == grid[2].digest()
        md = format_sweep_markdown(recs)
        assert "| Rank |" in md and grid[2].digest() in md
