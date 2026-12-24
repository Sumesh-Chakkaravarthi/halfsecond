/**
 * View 05 — Live Push-to-Talk Dispatch Client Demo (Retell AI SWE Interview Showcase)
 * Paired with Scene 5's 3D Client-Server Transport Tunnel & Byte Towers.
 */

import { api } from '../core/api_client.js';
import { audioEngine } from '../core/audio_engine.js';
import { renderByteStackBars, renderHistogram } from '../core/charts.js';
import { showToast, store } from '../core/store.js';

export class DispatchView {
  constructor(root, ctx) {
    this.root = root;
    this.ctx = ctx; // { dispatchScene }
    this.turn = null;
    this.bytesData = null;
    this.latencyData = null;
    this.presetIdx = 0;
    this.queryField = 'boxes';
    this.codec = 'opus_16k';
    this.rttMs = 120;
    this.bitrate = 16;
    this.fecPct = 20;
    this.faultMode = 'none';
    this.optInBuffer = true;
    this.recording = false;
    this.ttlTimer = null;
    this.lastOutcome = 'idle';
    this.boxesForm = '15';
    this.gateForm = '60';
    this._mounted = false;
  }

  async ensureLoaded() {
    if (!this._mounted) {
      this._mounted = true;
      await this.refreshTransport();
      await this.captureSyntheticTurn();
    }
    this._syncScene();
  }

  _syncScene() {
    if (!this.ctx.dispatchScene) return;
    const ttlFrac = this.turn ? Math.max(0, Math.min(1, this.turn.remaining_ttl_ms / 12000)) : 1;
    this.ctx.dispatchScene.setTurnState({
      bufferActive: this.turn ? this.turn.buffer_active : this.optInBuffer,
      ttlFraction: ttlFrac,
      outcome: this.lastOutcome,
      opusBytes: this.bytesData?.profiles?.[0]?.initial_payload_bytes || 12000,
      pcmBytes: 16000,
    });
  }

  async refreshTransport() {
    if (!store.get().backendLive) return;
    const [b, l] = await Promise.all([
      api.computeBytes({
        turn_duration_ms: 6000,
        replay_window_ms: 500,
        opus_bitrate_kbps: this.bitrate,
        fec_overhead_pct: this.fecPct,
        replay_rate: 0.73,
      }),
      api.simulateLatency({
        rtt_ms: this.rttMs,
        jitter_ms: Math.round(this.rttMs * 0.22),
        asr_decode_ms: 145,
        selector_ms: 12,
        replay_rate: 0.73,
      }),
    ]);
    this.bytesData = b;
    this.latencyData = l;
  }

  async captureSyntheticTurn() {
    const presets = store.get().presets || [];
    const p = presets[this.presetIdx % Math.max(1, presets.length)] || {
      id: 'demo-dispatch-01',
      transcript: 'Send fifteen boxes to gate sixty.',
      boxes: 15,
      gate: 60,
      duration_ms: 3400,
      default_loss_ms: [[540, 880], [2500, 2860]],
    };
    this.lastOutcome = 'idle';
    if (!store.get().backendLive) {
      this.render();
      return;
    }
    this.turn = await api.createDispatchTurn({
      session_id: 'demo-session',
      utterance_id: p.id,
      transcript: p.transcript,
      boxes_true: p.boxes,
      gate_true: p.gate,
      duration_ms: p.duration_ms,
      loss_spans_ms: p.default_loss_ms || [],
      query_field: this.queryField,
      codec: this.codec,
      rtt_ms: this.rttMs,
      buffer_ttl_ms: 12000,
      opt_in_buffer: this.optInBuffer,
    });
    this.boxesForm = String(this.turn.first_parse.boxes ?? '');
    this.gateForm = String(this.turn.first_parse.gate ?? '');
    this._syncScene();
    this._startTtlTicker();
    this.render();
  }

  _startTtlTicker() {
    if (this.ttlTimer) window.clearInterval(this.ttlTimer);
    this.ttlTimer = window.setInterval(() => {
      if (!this.turn || !this.turn.buffer_active) return;
      this.turn.remaining_ttl_ms = Math.max(0, this.turn.remaining_ttl_ms - 500);
      if (this.turn.remaining_ttl_ms <= 0) this.turn.buffer_active = false;
      const el = this.root.querySelector('#dsp-ttl-val');
      if (el) el.textContent = `${(this.turn.remaining_ttl_ms / 1000).toFixed(1)} s`;
      this._syncScene();
    }, 500);
  }

  render() {
    const t = this.turn;
    const presets = store.get().presets || [];
    const byteSvg = this.bytesData ? renderByteStackBars(this.bytesData.profiles) : '<p class="tiny muted">Start FastAPI for live RFC 7587 byte stack.</p>';
    const latSvg = this.latencyData ? renderHistogram(this.latencyData.histogram_bins_ms, this.latencyData.histogram_counts, '#38bdf8', 'ms') : '';

    const eventsHtml = (t?.event_log || []).slice().reverse().map((ev) => {
      const cls = ev.event.includes('REPAIRED') ? 'ok' : ev.event.includes('REJECT') || ev.event.includes('MISSING') || ev.event.includes('LATE') || ev.event.includes('CLEAR') ? 'err' : ev.event.includes('FALLBACK') ? 'warn' : '';
      return `<div class="event-item ${cls}"><strong class="mono">${ev.event}</strong> — ${ev.detail}</div>`;
    }).join('');

    this.root.innerHTML = `
      <div class="hud-split">
        <!-- Left Column: Fictional Dispatch Form, Push-to-Talk & Buffer Controls -->
        <div class="hud-col">
          <div class="glass-card accent">
            <div class="card-header">
              <span class="card-title">Dispatch Desk (PTT)</span>
              <span class="tag ${t?.buffer_active ? 'mint' : 'coral'}">${t?.buffer_active ? 'ARMED' : 'EMPTY'}</span>
            </div>
            <div class="ptt-wrap">
              <button type="button" class="ptt-orb ${this.recording ? 'recording' : ''}" id="dsp-ptt">
                ${this.recording ? 'STOP<br/>MIC' : 'HOLD /<br/>MIC'}
              </button>
              <div style="flex:1;display:flex;flex-direction:column;gap:6px;">
                <select id="dsp-preset" style="width:100%;">
                  ${presets.map((p, i) => `<option value="${i}" ${i === this.presetIdx ? 'selected' : ''}>${p.transcript}</option>`).join('')}
                </select>
                <div class="flex-row">
                  <button type="button" class="btn-sm btn-primary" id="dsp-sim-turn">Send Demo Turn</button>
                  <button type="button" class="btn-sm btn-ghost" id="dsp-play-deg">▶ Audio</button>
                </div>
              </div>
            </div>
            <div class="flex-between">
              <label class="tiny secondary" style="display:flex;align-items:center;gap:6px;cursor:pointer;">
                <input type="checkbox" id="dsp-optin" ${this.optInBuffer ? 'checked' : ''} /> Opt-in local sender buffer
              </label>
              <span class="mono tiny ${t && t.remaining_ttl_ms < 3000 ? 'coral' : 'cyan'}">TTL <strong id="dsp-ttl-val">${t ? (t.remaining_ttl_ms / 1000).toFixed(1) : '12.0'} s</strong></span>
            </div>
            <div class="grid-2">
              <label class="tiny muted">Quantity (boxes)<br /><input type="text" id="dsp-boxes" value="${this.boxesForm}" style="width:100%;" /></label>
              <label class="tiny muted">Gate code<br /><input type="text" id="dsp-gate" value="${this.gateForm}" style="width:100%;" /></label>
            </div>
            <div class="flex-between">
              <div class="seg-group">
                <button type="button" class="seg-btn ${this.queryField === 'boxes' ? 'active' : ''}" data-dq="boxes">Ask boxes</button>
                <button type="button" class="seg-btn amber ${this.queryField === 'gate' ? 'active' : ''}" data-dq="gate">Ask gate</button>
              </div>
              <button type="button" class="btn-sm btn-danger" id="dsp-clear-buf">Clear Buffer</button>
            </div>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">1-Request Cap &amp; Fault Injection</span>
              <span class="mono tiny">${t ? `${t.requests_used}/${t.max_requests} REQ` : '0/1'}</span>
            </div>
            <div class="grid-2">
              <label class="tiny muted">Fault mode
                <select id="dsp-fault" style="width:100%;">
                  <option value="none" ${this.faultMode === 'none' ? 'selected' : ''}>Clean recovery</option>
                  <option value="missing" ${this.faultMode === 'missing' ? 'selected' : ''}>Missing / timeout</option>
                  <option value="late" ${this.faultMode === 'late' ? 'selected' : ''}>Late arrival</option>
                  <option value="duplicate" ${this.faultMode === 'duplicate' ? 'selected' : ''}>Duplicate replay</option>
                  <option value="expired" ${this.faultMode === 'expired' ? 'selected' : ''}>Expired buffer</option>
                  <option value="corrupted_original" ${this.faultMode === 'corrupted_original' ? 'selected' : ''}>Unclear original</option>
                </select>
              </label>
              <label class="tiny muted">Codec
                <select id="dsp-codec" style="width:100%;">
                  <option value="opus_16k" ${this.codec === 'opus_16k' ? 'selected' : ''}>Opus 16 kb/s</option>
                  <option value="opus_24k" ${this.codec === 'opus_24k' ? 'selected' : ''}>Opus 24 kb/s</option>
                  <option value="opus_16k_fec" ${this.codec === 'opus_16k_fec' ? 'selected' : ''}>Opus 16k + FEC</option>
                  <option value="pcm16_16k" ${this.codec === 'pcm16_16k' ? 'selected' : ''}>PCM16 (raw trap)</option>
                </select>
              </label>
            </div>
            <button type="button" class="btn-amber btn-sm" id="dsp-req-btn" ${!t ? 'disabled' : ''}>
              Request 500 ms Window ${t?.recommended_window ? `[${t.recommended_window.start_ms}–${t.recommended_window.end_ms} ms]` : ''}
            </button>
            <button type="button" class="btn-sm btn-ghost" id="dsp-strat-btn">Compare vs Confirmation-Only &amp; FEC →</button>
            ${t?.fallback_prompt ? `<div class="callout-bar coral tiny"><strong>Targeted Confirmation Fallback:</strong><br />${t.fallback_prompt}</div>` : ''}
            <div class="event-log">${eventsHtml || '<p class="tiny muted">Events appear here after each turn.</p>'}</div>
          </div>
        </div>

        <!-- Center Stage Spacer for 3D client-server transport tunnel -->
        <div class="hud-stage-spacer">
          <div class="float-top" style="align-self:center;">
            <span class="tag amber">Fictional dispatch desk only — never executes real orders</span>
          </div>
          <div></div>
        </div>

        <!-- Right Column: RFC 7587 Equal-Codec Byte Comparison & Latency -->
        <div class="hud-col">
          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Equal-Codec Bytes (RFC 7587)</span>
              <span class="tag cyan">6 s TURN</span>
            </div>
            <div class="control-row">
              <div class="control-label"><span>Opus Bitrate</span><span class="mono accent">${this.bitrate} kb/s</span></div>
              <input type="range" id="dsp-br" min="8" max="64" step="4" value="${this.bitrate}" />
            </div>
            <div class="control-row">
              <div class="control-label"><span>In-band FEC Overhead</span><span class="mono amber">${this.fecPct}%</span></div>
              <input type="range" id="dsp-fec" min="0" max="50" step="5" value="${this.fecPct}" />
            </div>
            <div class="chart-box">${byteSvg}</div>
            <p class="tiny amber">${this.bytesData?.insight || 'Raw 500 ms PCM16 (16,000 B) exceeds a full 6 s Opus 16 kb/s turn (12,000 B). Always compare equal codecs!'}</p>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Added Wall Time (RTT + Re-decode)</span>
              <span class="mono tiny">${this.rttMs} ms RTT</span>
            </div>
            <input type="range" id="dsp-rtt" min="20" max="600" step="10" value="${this.rttMs}" />
            ${this.latencyData ? `
              <div class="grid-3">
                <div class="kpi-tile"><span class="kpi-label">p50</span><span class="kpi-val" style="font-size:16px;">${this.latencyData.p50_ms}</span><span class="kpi-sub">ms</span></div>
                <div class="kpi-tile"><span class="kpi-label">p95</span><span class="kpi-val amber" style="font-size:16px;">${this.latencyData.p95_ms}</span><span class="kpi-sub">ms</span></div>
                <div class="kpi-tile"><span class="kpi-label">Confirm Turn</span><span class="kpi-val cyan" style="font-size:16px;">${(this.latencyData.confirmation_turn_est_ms / 1000).toFixed(1)}s</span><span class="kpi-sub">est.</span></div>
              </div>
              <div class="chart-box">${latSvg}</div>
              <p class="tiny muted">${this.latencyData.note}</p>
            ` : ''}
          </div>
        </div>
      </div>
    `;

    this.root.querySelector('#dsp-preset')?.addEventListener('change', (e) => { this.presetIdx = Number(e.target.value); this.captureSyntheticTurn(); });
    this.root.querySelector('#dsp-sim-turn')?.addEventListener('click', () => this.captureSyntheticTurn());
    this.root.querySelector('#dsp-optin')?.addEventListener('change', (e) => { this.optInBuffer = e.target.checked; this.captureSyntheticTurn(); });
    this.root.querySelectorAll('[data-dq]').forEach((b) => b.addEventListener('click', () => { this.queryField = b.dataset.dq; this.captureSyntheticTurn(); }));
    this.root.querySelector('#dsp-fault')?.addEventListener('change', (e) => { this.faultMode = e.target.value; });
    this.root.querySelector('#dsp-codec')?.addEventListener('change', (e) => { this.codec = e.target.value; this.captureSyntheticTurn(); });
    this.root.querySelector('#dsp-play-deg')?.addEventListener('click', () => {
      const p = presets[this.presetIdx];
      if (p && store.get().backendLive) audioEngine.playUrl(api.getDemoWavUrl(p.id, 'degraded'));
      else audioEngine.playTone('switch');
    });
    this.root.querySelector('#dsp-br')?.addEventListener('change', async (e) => { this.bitrate = Number(e.target.value); await this.refreshTransport(); this.render(); });
    this.root.querySelector('#dsp-fec')?.addEventListener('change', async (e) => { this.fecPct = Number(e.target.value); await this.refreshTransport(); this.render(); });
    this.root.querySelector('#dsp-rtt')?.addEventListener('change', async (e) => { this.rttMs = Number(e.target.value); await this.refreshTransport(); this.render(); });
    this.root.querySelector('#dsp-strat-btn')?.addEventListener('click', () => this.ctx.openStrategyBench?.());

    this.root.querySelector('#dsp-clear-buf')?.addEventListener('click', async () => {
      audioEngine.clearLocalBuffer();
      if (this.turn && store.get().backendLive) {
        this.turn = await api.clearDispatchBuffer(this.turn.turn_id, 'demo-session');
        this.lastOutcome = 'EXPIRED';
        audioEngine.playTone('harm');
        this._syncScene();
        this.render();
      }
      showToast('Local sender audio buffer purged immediately.', 'warn');
    });

    this.root.querySelector('#dsp-req-btn')?.addEventListener('click', async () => {
      if (!this.turn) return;
      try {
        const rw = this.turn.recommended_window;
        const res = await api.requestDispatchWindow({
          turn_id: this.turn.turn_id,
          session_id: 'demo-session',
          start_sample: rw.start_sample,
          length_samples: rw.length_samples,
          fault_mode: this.faultMode,
          rtt_ms: this.rttMs,
        });
        this.turn = res.turn;
        this.lastOutcome = res.outcome_label;
        this.boxesForm = String(res.repaired_parse.boxes ?? '');
        this.gateForm = String(res.repaired_parse.gate ?? '');
        audioEngine.playTone(res.outcome_label === 'REPAIRED' ? 'repair' : 'harm');
        if (res.outcome_label !== 'REPAIRED') this.ctx.camera?.shake(0.18);
        showToast(`${res.outcome_label}: ${res.reason}`, res.accepted && !res.needs_confirmation ? 'info' : 'warn');
        this._syncScene();
        this.render();
      } catch (err) {
        showToast(`Request error: ${err.message}`, 'err');
      }
    });

    this.root.querySelector('#dsp-ptt')?.addEventListener('click', async () => {
      if (!this.recording) {
        try {
          await audioEngine.startMicCapture();
          this.recording = true;
          showToast('Recording locally in memory (never uploaded automatically).', 'info', 2500);
          this.render();
        } catch {
          showToast('Mic permission declined or unavailable — using synthetic demo turn.', 'warn');
          await this.captureSyntheticTurn();
        }
      } else {
        const info = audioEngine.stopMicCapture();
        this.recording = false;
        showToast(`Captured ${info.durationMs} ms locally (${info.samples.toLocaleString()} samples @ ${info.sampleRate} Hz).`, 'info');
        await this.captureSyntheticTurn();
      }
    });
  }
}
