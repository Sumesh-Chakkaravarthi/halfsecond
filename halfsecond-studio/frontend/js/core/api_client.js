/**
 * HalfSecond Studio — Typed HTTP API Client with Graceful Offline Fallback
 */

import {
  generateOfflineCalls,
  OFFLINE_KNOWLEDGE,
  OFFLINE_METRICS,
  OFFLINE_PRESETS,
  OFFLINE_SEEDS,
} from '../data/fallback_data.js';

const API_BASE = window.location.protocol.startsWith('http')
  ? `${window.location.origin}/api`
  : 'http://127.0.0.1:8000/api';

class HalfSecondApiClient {
  constructor() {
    this.live = false;
    this.lastLatencyMs = 0;
    this.offlineCalls = generateOfflineCalls(42, 80);
  }

  async _fetchJson(path, opts = {}) {
    const t0 = performance.now();
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), opts.timeoutMs || 15000);
    try {
      const res = await fetch(`${API_BASE}${path}`, {
        headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
        signal: ctrl.signal,
        ...opts,
      });
      this.lastLatencyMs = Math.round(performance.now() - t0);
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`HTTP ${res.status}: ${text}`);
      }
      return await res.json();
    } finally {
      window.clearTimeout(timer);
    }
  }

  async probeHealth() {
    try {
      const info = await this._fetchJson('/health', { timeoutMs: 2500 });
      this.live = info.status === 'ok';
      return { live: this.live, info };
    } catch {
      this.live = false;
      return { live: false, info: null };
    }
  }

  async getMeta() {
    if (!this.live) return OFFLINE_METRICS;
    return this._fetchJson('/meta');
  }

  async getSeeds() {
    if (!this.live) return OFFLINE_SEEDS;
    return this._fetchJson('/seeds');
  }

  async getKnowledge() {
    if (!this.live) return OFFLINE_KNOWLEDGE;
    return this._fetchJson('/knowledge');
  }

  async getPresets() {
    if (!this.live) return { presets: OFFLINE_PRESETS };
    return this._fetchJson('/audio/presets');
  }

  async listCases(filter = 'all', offset = 0, limit = 25) {
    if (!this.live) {
      const matched = this.offlineCalls.filter((c) => {
        if (filter === 'all') return true;
        if (filter === 'dual') return c.dual_fixable;
        if (filter === 'harm') return c.any_harm_by_learned;
        if (filter === 'fail') return c.any_miss_by_learned;
        if (filter === 'differ') return c.any_disagree;
        if (filter === 'fixed') return c.order.learned_outcome === 1 || c.gate.learned_outcome === 1;
        if (filter === 'skip') return c.order.optional_learned === -1 || c.gate.optional_learned === -1;
        return true;
      });
      return {
        filter_mode: filter,
        total_calls: this.offlineCalls.length,
        matched_calls: matched.length,
        offset,
        limit,
        call_indices: matched.map((c) => c.call_index),
        items: matched.slice(offset, offset + limit),
        counts_by_filter: {
          all: this.offlineCalls.length,
          differ: this.offlineCalls.filter((c) => c.any_disagree).length,
          fail: this.offlineCalls.filter((c) => c.any_miss_by_learned).length,
          harm: this.offlineCalls.filter((c) => c.any_harm_by_learned).length,
          dual: this.offlineCalls.filter((c) => c.dual_fixable).length,
          fixed: this.offlineCalls.filter((c) => c.order.learned_outcome === 1 || c.gate.learned_outcome === 1).length,
          skip: this.offlineCalls.filter((c) => c.order.optional_learned === -1 || c.gate.optional_learned === -1).length,
        },
        evidence_level: 'SIMULATED',
      };
    }
    return this._fetchJson(`/cases?filter=${encodeURIComponent(filter)}&offset=${offset}&limit=${limit}`);
  }

  async getCall(callIdx) {
    if (!this.live) {
      return this.offlineCalls[Math.max(0, Math.min(this.offlineCalls.length - 1, callIdx))];
    }
    return this._fetchJson(`/cases/${callIdx}`);
  }

  async runSimulation(payload) {
    if (!this.live) {
      this.offlineCalls = generateOfflineCalls(payload.seed, 80);
      return { metrics: { ...OFFLINE_METRICS, seed: payload.seed }, elapsed_ms: 14, backend_engine: 'offline_browser_sim', activated: true, note: 'Offline browser simulation preview.' };
    }
    return this._fetchJson('/simulation/run', { method: 'POST', body: JSON.stringify(payload), timeoutMs: 25000 });
  }

  async runBootstrap(payload) {
    if (!this.live) {
      return {
        policy_a: payload.policy_a,
        policy_b: payload.policy_b,
        mode: payload.mode,
        resamples: payload.resamples,
        alpha: payload.alpha,
        mean_diff_pp: 0.58,
        ci_low_pp: -0.62,
        ci_high_pp: 1.84,
        crosses_zero: true,
        p_value_two_sided: 0.34,
        harm_diff_per_1000: 0.8,
        meets_2pp_goal: false,
        meets_ci_goal: false,
        meets_harm_goal: false,
        claim_verdict: 'INCONCLUSIVE — 95% interval crosses zero (offline preview)',
        claim_template: 'Run the FastAPI backend for live 2,000-resample cluster bootstrap on real cases.npz.',
        histogram_bins: [-1.2, -0.8, -0.4, 0, 0.4, 0.8, 1.2, 1.6, 2.0],
        histogram_counts: [4, 18, 42, 68, 92, 74, 48, 22, 6],
        speakers: [],
        evidence_level: 'SIMULATED',
        caveat: 'Offline fallback estimate.',
      };
    }
    return this._fetchJson('/bootstrap', { method: 'POST', body: JSON.stringify(payload) });
  }

  async getAblation(seed = 42, nCalls = 220, cost = 0.025) {
    if (!this.live) return null;
    return this._fetchJson(`/ablation?seed=${seed}&n_calls=${nCalls}&cost=${cost}`, { timeoutMs: 30000 });
  }

  async getPareto(cost = 0.025) {
    if (!this.live) return null;
    return this._fetchJson(`/pareto?cost=${cost}`);
  }

  async getModelArchitecture() {
    if (!this.live) return null;
    return this._fetchJson('/model/architecture');
  }

  async inspectModel(payload) {
    if (!this.live) return null;
    return this._fetchJson('/model/inspect', { method: 'POST', body: JSON.stringify(payload) });
  }

  async trainModelDemo(payload) {
    if (!this.live) return null;
    return this._fetchJson('/model/train-demo', { method: 'POST', body: JSON.stringify(payload), timeoutMs: 45000 });
  }

  async parseProbe(transcript, grammar = 'restricted') {
    if (!this.live) {
      const mBoxes = transcript.toLowerCase().match(/(\d+)\s+boxes/);
      const mGate = transcript.toLowerCase().match(/gate\s+(\d+)/);
      return {
        transcript, normalized: transcript.toLowerCase(), grammar,
        boxes: mBoxes ? Number(mBoxes[1]) : null,
        gate: mGate ? Number(mGate[1]) : null,
        boxes_matches: mBoxes ? [mBoxes[1]] : [], gate_matches: mGate ? [mGate[1]] : [],
        ambiguous_flags: [], detected_correction: false, field_order: ['boxes', 'gate'],
        parser_notes: 'Simple offline regex preview. Start FastAPI for full word-number parser.',
      };
    }
    return this._fetchJson('/probe/parse', { method: 'POST', body: JSON.stringify({ transcript, grammar }) });
  }

  async sweepProbe(payload) {
    if (!this.live) return null;
    return this._fetchJson('/probe/sweep', { method: 'POST', body: JSON.stringify(payload) });
  }

  async createDispatchTurn(payload) {
    if (!this.live) return null;
    return this._fetchJson('/dispatch/turn', { method: 'POST', body: JSON.stringify(payload) });
  }

  async requestDispatchWindow(payload) {
    if (!this.live) return null;
    return this._fetchJson('/dispatch/request-window', { method: 'POST', body: JSON.stringify(payload) });
  }

  async clearDispatchBuffer(turnId, sessionId = 'demo-session') {
    if (!this.live) return null;
    return this._fetchJson('/dispatch/clear', { method: 'POST', body: JSON.stringify({ turn_id: turnId, session_id: sessionId }) });
  }

  async computeBytes(payload) {
    if (!this.live) return null;
    return this._fetchJson('/transport/bytes', { method: 'POST', body: JSON.stringify(payload) });
  }

  async simulateLatency(payload) {
    if (!this.live) return null;
    return this._fetchJson('/transport/latency', { method: 'POST', body: JSON.stringify(payload) });
  }

  async estimateCompute(payload) {
    if (!this.live) return null;
    return this._fetchJson('/compute/estimate', { method: 'POST', body: JSON.stringify(payload) });
  }

  async checkEarlyExit(payload) {
    if (!this.live) return null;
    return this._fetchJson('/protocol/early-exit', { method: 'POST', body: JSON.stringify(payload) });
  }

  async hashSplit(speakers, seed = 42) {
    if (!this.live) return null;
    return this._fetchJson('/protocol/split-hash', { method: 'POST', body: JSON.stringify({ speakers, seed }) });
  }

  async getCacheStats() {
    if (!this.live) return null;
    return this._fetchJson('/cache/stats');
  }

  async getFsddStatus() {
    if (!this.live) return null;
    return this._fetchJson('/fsdd/status');
  }

  getDemoWavUrl(presetId, view = 'degraded') {
    return `${API_BASE}/audio/demo/${encodeURIComponent(presetId)}.wav?view=${view}`;
  }
}

export const api = new HalfSecondApiClient();
