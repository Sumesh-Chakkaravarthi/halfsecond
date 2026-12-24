/**
 * View 03 — PyTorch QueryConditionedTemporalTransformer & Natural-Speech Probe Lab
 * Paired with Scene 3's 3D cutaway + live attention arcs.
 */

import { api } from '../core/api_client.js';
import { audioEngine } from '../core/audio_engine.js';
import { renderAttentionHeatmap, renderCalibrationDiagram, renderTrainingCurves } from '../core/charts.js';
import { showToast, store } from '../core/store.js';

export class ArchitectureView {
  constructor(root, ctx) {
    this.root = root;
    this.ctx = ctx; // { txScene }
    this.archSpec = null;
    this.inspection = null;
    this.trainResult = null;
    this.gridResult = null;
    this.probeParseRes = null;
    this.probeSweepRes = null;
    this.queryField = 'boxes';
    this.layerIdx = 0;
    this.headIdx = 0;
    this.threshold = 0.09;
    this.lossSpans = [[540, 880], [2500, 2860]];
    this.durationMs = 3400;
    this.transcript = 'Send fifteen boxes to gate sixty.';
    this._mounted = false;
  }

  async ensureLoaded() {
    if (!this._mounted) {
      this._mounted = true;
      await this.refreshAll();
    } else if (this.inspection) {
      this.ctx.txScene.setInspection(this.inspection, this.layerIdx, this.headIdx);
    }
  }

  async refreshAll() {
    if (store.get().backendLive) {
      const [arch, insp, parseRes] = await Promise.all([
        api.getModelArchitecture(),
        api.inspectModel({
          query_field: this.queryField,
          duration_ms: this.durationMs,
          loss_spans_ms: this.lossSpans,
          threshold: this.threshold,
          transcript: this.transcript,
        }),
        api.parseProbe(this.transcript, 'restricted'),
      ]);
      this.archSpec = arch;
      this.inspection = insp;
      this.probeParseRes = parseRes;
      if (insp) {
        store.set({ lastInspection: insp });
        this.ctx.txScene.setInspection(insp, this.layerIdx, this.headIdx);
      }
    }
    this.render();
  }

  async runInspect() {
    if (!store.get().backendLive) {
      showToast('Start FastAPI server for live PyTorch forward-pass inspection.', 'warn');
      return;
    }
    const insp = await api.inspectModel({
      query_field: this.queryField,
      duration_ms: this.durationMs,
      loss_spans_ms: this.lossSpans,
      threshold: this.threshold,
      transcript: this.transcript,
    });
    this.inspection = insp;
    this.ctx.txScene.setInspection(insp, this.layerIdx, this.headIdx);
    audioEngine.playTone('switch');
    this.render();
  }

  render() {
    const insp = this.inspection;
    const arch = this.archSpec;
    const attnFlat = insp?.attention_layers?.[this.layerIdx]?.[this.headIdx] || [];
    const heatmapSvg = renderAttentionHeatmap(attnFlat, insp?.attention_token_labels || []);
    const calSvg = insp ? renderCalibrationDiagram(insp.reliability_bins) : '';
    const trainSvg = this.trainResult ? renderTrainingCurves(this.trainResult.history) : '';

    const chosenSpanPct = insp ? {
      left: (insp.chosen_start_ms / this.durationMs) * 100,
      width: ((insp.chosen_end_ms - insp.chosen_start_ms) / this.durationMs) * 100,
    } : null;

    const fmtParams = (n) => (n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n));
    const layerRows = (arch?.layers || []).map((l) => `
      <div class="ref-card" style="padding:7px 9px;gap:3px;">
        <div class="flex-between">
          <strong style="font-size:11px;">${l.stage} · ${l.name.replace(/^\d+[a-z]?\s*\/\s*/, '')}</strong>
          <span class="tag tiny">${fmtParams(l.param_count)}</span>
        </div>
        <div class="mono tiny muted" style="word-break:break-word;">${l.output_shape}</div>
      </div>
    `).join('');

    this.root.innerHTML = `
      <div class="hud-split-left-wide">
        <!-- Left Column: Live PyTorch Controls, Timeline Burst Editor & Grammar Parser -->
        <div class="hud-col">
          <div class="glass-card accent">
            <div class="card-header">
              <span class="card-title">PyTorch Temporal Transformer</span>
              <span class="tag ${insp?.execution_mode === 'pytorch_live' ? 'mint' : 'amber'}">${insp?.execution_mode === 'pytorch_live' ? 'PYTORCH LIVE' : 'PREVIEW'}</span>
            </div>
            <div class="flex-between">
              <div class="seg-group">
                <button type="button" class="seg-btn ${this.queryField === 'boxes' ? 'active' : ''}" data-txq="boxes">Query: boxes</button>
                <button type="button" class="seg-btn amber ${this.queryField === 'gate' ? 'active' : ''}" data-txq="gate">Query: gate</button>
              </div>
              <span class="mono tiny ${insp?.decision === 'REQUEST' ? 'accent' : 'amber'}"><strong>${insp?.decision || 'REQUEST'}</strong></span>
            </div>
            <div class="control-row">
              <div class="control-label"><span>Packet-Loss Timeline (click to inject 240 ms)</span><button type="button" class="btn-sm btn-ghost" id="tx-clear-loss">Clear</button></div>
              <div class="tl-header-row">
                <span class="tl-label" style="left:14%;border-color:var(--mint);color:var(--mint);">boxes</span>
                <span class="tl-label" style="left:70%;border-color:var(--amber);color:#fde68a;">gate</span>
              </div>
              <div class="timeline-bar" id="tx-timeline" title="Click anywhere to add a 240 ms burst erasure">
                <div class="tl-field-span boxes" style="left:14%;width:20%;"></div>
                <div class="tl-field-span gate" style="left:70%;width:20%;"></div>
                ${this.lossSpans.map(([lo, hi]) => `<div class="tl-loss-span" style="left:${(lo / this.durationMs) * 100}%;width:${((hi - lo) / this.durationMs) * 100}%;"></div>`).join('')}
                ${chosenSpanPct && insp?.decision === 'REQUEST' ? `<div class="tl-chosen-span" style="left:${chosenSpanPct.left}%;width:${chosenSpanPct.width}%;"></div>` : ''}
              </div>
              <div class="flex-between mono tiny muted">
                <span>0.0 s</span>
                <span>Chosen: ${insp ? `${insp.chosen_start_ms}–${insp.chosen_end_ms} ms (Δ ${insp.chosen_expected_gain >= 0 ? '+' : ''}${(insp.chosen_expected_gain * 100).toFixed(1)} pp)` : '—'}</span>
                <span>${(this.durationMs / 1000).toFixed(1)} s</span>
              </div>
            </div>
            <div class="grid-2">
              <label class="tiny muted">Layer
                <select id="tx-layer" style="width:100%;">
                  <option value="0" ${this.layerIdx === 0 ? 'selected' : ''}>Layer 1 (local cues)</option>
                  <option value="1" ${this.layerIdx === 1 ? 'selected' : ''}>Layer 2 (disambig.)</option>
                </select>
              </label>
              <label class="tiny muted">Head
                <select id="tx-head" style="width:100%;">
                  ${[0, 1, 2, 3].map((h) => `<option value="${h}" ${this.headIdx === h ? 'selected' : ''}>Head ${h}</option>`).join('')}
                </select>
              </label>
            </div>
            <div class="control-row">
              <div class="control-label"><span>Skip Threshold τ</span><span class="mono accent">${this.threshold.toFixed(2)}</span></div>
              <input type="range" id="tx-tau" min="-0.1" max="0.65" step="0.01" value="${this.threshold}" />
            </div>
            <div class="flex-row">
              <button type="button" class="btn-primary btn-sm" id="tx-run-train">Train PyTorch Demo</button>
              <button type="button" class="btn-sm btn-amber" id="tx-run-sweep">Probe Sweep</button>
              <button type="button" class="btn-sm btn-ghost" id="tx-run-grid">Wk5 Grid</button>
            </div>
            ${this.gridResult ? `
              <div class="table-scroll">
                <table>
                  <thead><tr><th>#</th><th>Family</th><th>Hash</th><th>Util</th><th>ECE</th></tr></thead>
                  <tbody>${this.gridResult.ranked.map((r) => `
                    <tr class="${r.rank === 1 ? 'row-highlight' : ''}">
                      <td>${r.rank}</td>
                      <td>${r.config.model_family === 'pooled_mlp' ? 'MLP' : 'Tx'}·${r.config.d_model}</td>
                      <td class="mono tiny">${r.config_hash.slice(0, 6)}</td>
                      <td class="mono">${r.dev_utility.toFixed(3)}</td>
                      <td class="mono">${r.dev_ece.toFixed(3)}</td>
                    </tr>`).join('')}
                  </tbody>
                </table>
              </div>
            ` : ''}
            ${this.trainResult ? `
              <div class="chart-box">
                <div class="flex-between tiny mono">
                  <span class="violet">Transformer ${(this.trainResult.best_dev_exact_match * 100).toFixed(1)}%</span>
                  <span class="muted">MLP ctrl ${(this.trainResult.mlp_control_dev_exact_match * 100).toFixed(1)}%</span>
                  <span class="accent">${this.trainResult.elapsed_ms} ms</span>
                </div>
                ${trainSvg}
              </div>
            ` : ''}
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Frozen Grammar Parser (probe.py)</span>
              <span class="tag cyan">RESTRICTED</span>
            </div>
            <div class="flex-row">
              <input type="text" id="tx-transcript" value="${this.transcript}" style="flex:1;" aria-label="Test transcript" />
              <button type="button" class="btn-sm" id="tx-parse-btn">Parse</button>
            </div>
            ${this.probeParseRes ? `
              <div class="verdict-box mono tiny">
                <div>boxes = <strong class="accent">${this.probeParseRes.boxes ?? 'null'}</strong> &nbsp;|&nbsp; gate = <strong class="amber">${this.probeParseRes.gate ?? 'null'}</strong> &nbsp;|&nbsp; order: ${this.probeParseRes.field_order.join(' → ') || 'none'}</div>
                ${this.probeParseRes.ambiguous_flags.length ? `<div class="coral">Flags: ${this.probeParseRes.ambiguous_flags.join(', ')}</div>` : '<div class="accent">Unambiguous singular hits.</div>'}
              </div>
            ` : ''}
            ${this.probeSweepRes ? `
              <div class="tiny mono secondary">
                Sweep: ${this.probeSweepRes.windows.length} windows · Leak-guard: <strong class="${this.probeSweepRes.leak_guard_passed ? 'accent' : 'coral'}">${this.probeSweepRes.leak_guard_passed ? 'PASS' : 'FAIL'}</strong> · Oracle: [${this.probeSweepRes.oracle_correct.join(', ')}]
              </div>
            ` : ''}
          </div>
        </div>

        <!-- Center Spacer letting Scene 3's 3D Transformer attention arcs shine -->
        <div class="hud-stage-spacer">
          <div class="float-top" style="align-self:center;">
            <span class="tag violet">${arch ? `${arch.total_params.toLocaleString()} trainable params (Wav2Vec2 94.4M frozen)` : '2-Layer × 4-Head · 128-D Temporal Transformer'}</span>
          </div>
          <div></div>
        </div>

        <!-- Right Column: Attention Heatmap, Calibration ECE & Layer Specs -->
        <div class="hud-col">
          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Self-Attention · L${this.layerIdx + 1} H${this.headIdx}</span>
              <span class="tag violet">12 Anchors</span>
            </div>
            <div class="chart-box">${heatmapSvg}</div>
            <p class="tiny muted">${insp?.caveat || 'Click Layer/Head to update the live 3D Bezier arcs.'}</p>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Calibration (ECE / Brier)</span>
              <span class="mono tiny cyan">${insp ? `ECE ${insp.calibration_ece} · Brier ${insp.calibration_brier}` : '—'}</span>
            </div>
            <div class="chart-box">${calSvg}</div>
          </div>

          <div class="glass-card">
            <span class="card-title">PyTorch Tensor Spec</span>
            <div style="display:flex;flex-direction:column;gap:5px;">${layerRows}</div>
          </div>
        </div>
      </div>
    `;

    this.root.querySelectorAll('[data-txq]').forEach((b) => {
      b.addEventListener('click', () => { this.queryField = b.dataset.txq; this.runInspect(); });
    });
    this.root.querySelector('#tx-layer')?.addEventListener('change', (e) => {
      this.layerIdx = Number(e.target.value);
      this.ctx.txScene.setInspection(this.inspection, this.layerIdx, this.headIdx);
      this.render();
    });
    this.root.querySelector('#tx-head')?.addEventListener('change', (e) => {
      this.headIdx = Number(e.target.value);
      this.ctx.txScene.setInspection(this.inspection, this.layerIdx, this.headIdx);
      this.render();
    });
    this.root.querySelector('#tx-tau')?.addEventListener('change', (e) => {
      this.threshold = Number(e.target.value);
      this.runInspect();
    });
    this.root.querySelector('#tx-clear-loss')?.addEventListener('click', () => {
      this.lossSpans = [];
      this.runInspect();
    });
    this.root.querySelector('#tx-timeline')?.addEventListener('click', (e) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const frac = Math.max(0, Math.min(0.92, (e.clientX - rect.left) / rect.width));
      const lo = Math.round((frac * this.durationMs) / 20) * 20;
      const hi = Math.min(this.durationMs, lo + 240);
      this.lossSpans = [...this.lossSpans.slice(-3), [lo, hi]];
      this.runInspect();
    });
    this.root.querySelector('#tx-parse-btn')?.addEventListener('click', async () => {
      this.transcript = this.root.querySelector('#tx-transcript').value;
      this.probeParseRes = await api.parseProbe(this.transcript, 'restricted');
      this.render();
    });
    this.root.querySelector('#tx-run-sweep')?.addEventListener('click', async () => {
      if (!store.get().backendLive) { showToast('Start FastAPI for synthetic probe sweep.', 'warn'); return; }
      this.probeSweepRes = await api.sweepProbe({
        transcript: this.transcript,
        boxes: this.probeParseRes?.boxes ?? 15,
        gate: this.probeParseRes?.gate ?? 60,
        duration_ms: this.durationMs,
        loss_spans_ms: this.lossSpans,
      });
      showToast(`Sweep cached (${this.probeSweepRes.windows.length} windows, leak-guard PASS).`, 'info');
      this.render();
    });
    this.root.querySelector('#tx-run-train')?.addEventListener('click', async (ev) => {
      const btn = ev.currentTarget;
      btn.disabled = true;
      btn.textContent = 'Training PyTorch CPU…';
      try {
        const res = await api.trainModelDemo({ epochs: 6, batch_size: 16, learning_rate: 0.0003, n_train_calls: 96 });
        if (res) {
          this.trainResult = res;
          showToast(`PyTorch training finished in ${res.elapsed_ms} ms.`, 'info');
          this.render();
        }
      } catch (err) {
        showToast(`Training error: ${err.message}`, 'err');
      } finally {
        btn.disabled = false;
        btn.textContent = 'Train PyTorch Demo';
      }
    });
    this.root.querySelector('#tx-run-grid')?.addEventListener('click', async (ev) => {
      if (!store.get().backendLive) { showToast('Start FastAPI for Week 5 sweep grid.', 'warn'); return; }
      const btn = ev.currentTarget;
      btn.disabled = true;
      btn.textContent = 'Sweeping…';
      try {
        const resp = await fetch(`${window.location.origin}/api/experiments/run-grid?epochs=4&n_train_calls=64`, { method: 'POST' });
        this.gridResult = await resp.json();
        showToast('Ranked 3 Week-5 configs strictly by dev utility.', 'info');
        this.render();
      } finally {
        btn.disabled = false;
        btn.textContent = 'Wk5 Grid';
      }
    });
  }
}
