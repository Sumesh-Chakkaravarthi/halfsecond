/**
 * View 02 — Interactive 3D Replay Lab
 * Upgraded successor to HalfSecond/template.html & HalfSecond_Lab.html.
 * Bidirectionally synced with Scene 2's GPU-pickable 3D digit monoliths.
 */

import { api } from '../core/api_client.js';
import { audioEngine } from '../core/audio_engine.js';
import { showToast, store } from '../core/store.js';

export class ReplayView {
  constructor(root, ctx) {
    this.root = root;
    this.ctx = ctx; // { replayScene }
    this.filter = 'all';
    this.pool = [];
    this.counts = {};
    this.pos = 0;
    this.field = 0; // 0 = order, 1 = gate
    this.selectedSlot = null; // null | -1 | 0 | 1 | 2
    this.currentCall = null;
    this.customThreshold = 0.09;
    this._mounted = false;
  }

  async ensureLoaded() {
    if (!this._mounted) {
      this._mounted = true;
      await this.loadFilter(store.get().replayFilter || 'all');
    } else if (store.get().replayFilter !== this.filter) {
      await this.loadFilter(store.get().replayFilter);
    } else if (this.currentCall) {
      this.ctx.replayScene.setState(this.currentCall, this.field, this.selectedSlot, false);
    }
  }

  async loadFilter(filterMode) {
    this.filter = filterMode;
    store.set({ replayFilter: filterMode });
    const data = await api.listCases(filterMode, 0, 120);
    this.counts = data.counts_by_filter || {};
    this.pool = data.call_indices || [];
    if (!this.pool.length) {
      showToast(`No calls matched filter "${filterMode}". Returning to all.`, 'warn');
      this.filter = 'all';
      const fallback = await api.listCases('all', 0, 120);
      this.pool = fallback.call_indices || [0];
      this.counts = fallback.counts_by_filter || {};
    }
    this.pos = 0;
    await this.loadCallAtPos(0);
  }

  async loadCallAtPos(pos) {
    this.pos = ((pos % this.pool.length) + this.pool.length) % this.pool.length;
    const callIdx = this.pool[this.pos];
    this.currentCall = await api.getCall(callIdx);
    // Auto-select the field that matches active filter
    const f = this.filter;
    const orderMatches = this.currentCall.order.flags.includes(f) || (f === 'dual' && this.currentCall.dual_fixable);
    this.field = f === 'all' ? this.field : (orderMatches ? 0 : 1);
    this.selectedSlot = null;
    this.render();
    this.ctx.replayScene.setState(this.currentCall, this.field, this.selectedSlot, false);
  }

  pickSlot(slot, fromScene = false) {
    this.selectedSlot = slot;
    if (this.currentCall) {
      const q = this.field === 0 ? this.currentCall.order : this.currentCall.gate;
      if (slot >= 0) {
        const d = q.delta[slot];
        audioEngine.playTone(d === 1 ? 'repair' : d === -1 ? 'harm' : 'select');
        if (d === -1) this.ctx.camera?.shake(0.2);
      } else {
        audioEngine.playTone('switch');
      }
      this.ctx.replayScene.setState(this.currentCall, this.field, this.selectedSlot, true);
    }
    if (fromScene) showToast(`Picked 3D digit slot ${slot + 1} (${this.field === 0 ? 'Order' : 'Gate'}).`, 'info', 1800);
    this.render();
  }

  render() {
    const c = this.currentCall;
    const m = store.get().metrics;
    if (!c || !m) {
      this.root.innerHTML = '<div class="glass-card"><p class="muted">Loading Replay Lab cases…</p></div>';
      return;
    }

    const q = this.field === 0 ? c.order : c.gate;
    const firstStr = q.received.join('');
    const truthStr = q.reference.join('');
    const patchedArr = q.received.slice();
    if (this.selectedSlot !== null && this.selectedSlot >= 0) {
      patchedArr[this.selectedSlot] = q.sender_prediction[this.selectedSlot];
    }
    const resultStr = patchedArr.join('');

    let verdictHtml = '<span class="muted tiny">Click a digit slot card OR click a glowing 3D pillar to spend your 500 ms window.</span>';
    let verdictTone = '';
    if (this.selectedSlot !== null) {
      const label = resultStr === truthStr
        ? (firstStr === truthStr ? 'STILL CORRECT (0)' : 'FIXED (+1)')
        : (firstStr === truthStr ? 'BROKE A CORRECT CODE (−1)' : 'STILL WRONG (0)');
      const cls = label.startsWith('FIXED') ? 'accent' : label.startsWith('BROKE') ? 'coral' : 'muted';
      verdictTone = label.startsWith('FIXED') ? 'accent' : label.startsWith('BROKE') ? 'coral' : '';
      const optAct = q.predicted_gain[q.forced_learned] > this.customThreshold ? `digit ${q.forced_learned + 1}` : 'SKIP';
      verdictHtml = `
        <div class="flex-between">
          <span class="verdict-big">${firstStr} → ${resultStr}</span>
          <span class="tag ${cls === 'accent' ? 'mint' : cls === 'coral' ? 'coral' : ''}">${label}</span>
        </div>
        <div class="tiny secondary mono">Target: <strong>${truthStr}</strong> &nbsp;|&nbsp; Model: digit ${q.forced_learned + 1} &nbsp;|&nbsp; Loss×Unc: digit ${q.forced_loss_x_uncertainty + 1}</div>
        <div class="tiny muted mono">Optional @ τ=${this.customThreshold.toFixed(2)}: <strong>${optAct}</strong> &nbsp;|&nbsp; Oracle: ${q.oracle_choice === -1 ? 'SKIP' : `digit ${q.oracle_choice + 1}`}</div>
      `;
    }

    const slotCards = q.received.map((digit, j) => {
      const t0 = 1.5 * this.field + 0.5 * j;
      const lossPct = Math.round(q.lost[j] * 100);
      const gainPp = (q.predicted_gain[j] * 100).toFixed(1);
      const isModel = j === q.forced_learned;
      const isRule = j === q.forced_loss_x_uncertainty;
      const active = this.selectedSlot === j;
      return `
        <button type="button" class="digit-card ${isModel ? 'is-model' : ''}" data-slot="${j}" aria-pressed="${active}">
          <div class="flex-between" style="width:100%;">
            <span class="mono tiny muted">${t0.toFixed(1)}–${(t0 + 0.5).toFixed(1)} s</span>
            ${isModel ? '<span class="tag mint">M</span>' : isRule ? '<span class="tag amber">R</span>' : ''}
          </div>
          <span class="digit-num">${active ? q.sender_prediction[j] : digit}</span>
          <span class="tiny mono ${lossPct > 30 ? 'amber' : 'muted'}">${lossPct}% lost</span>
          <div class="loss-meter"><i style="width:${lossPct}%"></i></div>
          <span class="tiny mono accent" style="white-space:nowrap;">+${gainPp} pp</span>
          <div class="gain-meter"><i style="width:${Math.min(100, Math.max(0, q.predicted_gain[j] * 120))}%"></i></div>
        </button>
      `;
    }).join('');

    const polOrder = ['random', 'largest_loss', 'least_confident', 'loss_x_uncertainty', 'uncertain_damaged', 'learned'];
    const tableRows = polOrder.map((k) => {
      const pm = m.forced[k];
      return `
        <tr class="${k === 'learned' ? 'row-highlight' : ''}">
          <td>${m.policy_labels[k] || k}</td>
          <td class="mono">${(pm.exact_match * 100).toFixed(1)}%</td>
          <td class="mono accent">+${pm.fixed}</td>
          <td class="mono coral">−${pm.broken}</td>
        </tr>
      `;
    }).join('');

    this.root.innerHTML = `
      <div class="hud-split">
        <!-- Left Column: Filter, Navigation & Interactive Slot Controls -->
        <div class="hud-col">
          <div class="glass-card accent">
            <div class="card-header">
              <span class="card-title">Replay Lab · Call #${c.call_index + 1}</span>
              <span class="tag amber">SIMULATED</span>
            </div>
            <div class="flex-between">
              <div class="flex-row">
                <button type="button" class="btn-sm" id="rep-prev">← Prev</button>
                <span class="mono tiny muted">${this.pos + 1} / ${this.pool.length}</span>
                <button type="button" class="btn-sm" id="rep-next">Next →</button>
              </div>
              <div class="flex-row">
                <button type="button" class="btn-sm btn-amber" id="rep-diag-btn" title="Open Root-Cause Taxonomy & Disagreement Matrix">Taxonomy</button>
                <button type="button" class="btn-sm btn-ghost" id="rep-export">Export</button>
              </div>
            </div>
            <div class="control-row">
              <label class="tiny muted" for="rep-filter">Filter Diagnostic Cases</label>
              <select id="rep-filter">
                <option value="all" ${this.filter === 'all' ? 'selected' : ''}>All calls (${this.counts.all ?? 0})</option>
                <option value="harm" ${this.filter === 'harm' ? 'selected' : ''}>Model broke a correct code (−1) (${this.counts.harm ?? 0})</option>
                <option value="fail" ${this.filter === 'fail' ? 'selected' : ''}>Model missed a repair (${this.counts.fail ?? 0})</option>
                <option value="differ" ${this.filter === 'differ' ? 'selected' : ''}>Model &amp; rule disagree (${this.counts.differ ?? 0})</option>
                <option value="dual" ${this.filter === 'dual' ? 'selected' : ''}>Both codes can be fixed (${this.counts.dual ?? 0})</option>
                <option value="fixed" ${this.filter === 'fixed' ? 'selected' : ''}>Model repaired (+1) (${this.counts.fixed ?? 0})</option>
                <option value="skip" ${this.filter === 'skip' ? 'selected' : ''}>Optional policy skipped (${this.counts.skip ?? 0})</option>
              </select>
            </div>
            <div class="flex-between">
              <div class="seg-group" role="group" aria-label="Target code field">
                <button type="button" class="seg-btn ${this.field === 0 ? 'active' : ''}" id="rep-field-0">Order code</button>
                <button type="button" class="seg-btn amber ${this.field === 1 ? 'active' : ''}" id="rep-field-1">Gate code</button>
              </div>
              <span class="mono tiny muted">${q.time_range_label}</span>
            </div>
            <div class="digit-grid">${slotCards}</div>
            <div class="grid-3">
              <button type="button" class="btn-sm btn-ghost" id="rep-skip">Keep</button>
              <button type="button" class="btn-sm btn-primary" id="rep-model">Model</button>
              <button type="button" class="btn-sm btn-amber" id="rep-rule">Rule</button>
            </div>
            <div class="verdict-box ${verdictTone}">${verdictHtml}</div>
            <div class="flex-row">${q.flags.map((fl) => `<span class="tag ${fl === 'harm' ? 'coral' : fl === 'fixed' ? 'mint' : fl === 'fail' ? 'amber' : ''}">${fl}</span>`).join('')}</div>
          </div>
        </div>

        <!-- Center Stage Spacer letting users click 3D monoliths directly -->
        <div class="hud-stage-spacer">
          <div></div>
          <div class="float-bottom" style="align-self:center;">
            <span class="tag cyan">TIP: Click any highlighted 3D digit monolith to request its 500 ms sender window</span>
          </div>
        </div>

        <!-- Right Column: Equal-Budget Policy Table, Skip Threshold & Seed Re-Runner -->
        <div class="hud-col">
          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Equal Replay Budget</span>
              <span class="tag">1 × 500 ms</span>
            </div>
            <table>
              <thead><tr><th>Policy</th><th>Exact</th><th>Fixed</th><th>Broken</th></tr></thead>
              <tbody>${tableRows}</tbody>
            </table>
            <p class="tiny muted">No replay baseline: ${(m.before * 100).toFixed(1)}% · Full 3-window original: ${(m.all_three_original * 100).toFixed(1)}% · Dual-fixable calls: ${m.dual_eligible_calls} (${(m.dual_learned_rate * 100).toFixed(1)}% both fixed).</p>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Optional Skip Threshold (τ)</span>
              <span class="mono tiny accent">τ = ${this.customThreshold.toFixed(2)}</span>
            </div>
            <input type="range" id="rep-tau" min="-0.05" max="0.55" step="0.01" value="${this.customThreshold}" />
            <p class="tiny muted">
              In production, request the best 500 ms window only when <code>P(repair) − P(harm) &gt; τ</code>. Starter dev-tuned τ = ${(m.thresholds.learned ?? 0.09).toFixed(3)} at cost λ = ${m.cost_per_request}.
            </p>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Re-run Custom Simulation</span>
              <span class="tag amber">CPU</span>
            </div>
            <div class="grid-2">
              <label class="tiny muted">Seed<br /><input type="number" id="rep-seed-in" value="${m.seed}" min="0" max="99999" style="width:100%;" /></label>
              <label class="tiny muted">Calls/split<br /><input type="number" id="rep-n-in" value="600" min="50" max="1200" step="50" style="width:100%;" /></label>
            </div>
            <button type="button" class="btn-primary btn-sm" id="rep-rerun-btn">Run &amp; Activate New Seed</button>
          </div>
        </div>
      </div>
    `;

    this.root.querySelector('#rep-prev')?.addEventListener('click', () => this.loadCallAtPos(this.pos - 1));
    this.root.querySelector('#rep-next')?.addEventListener('click', () => this.loadCallAtPos(this.pos + 1));
    this.root.querySelector('#rep-filter')?.addEventListener('change', (e) => this.loadFilter(e.target.value));
    this.root.querySelector('#rep-field-0')?.addEventListener('click', () => { this.field = 0; this.selectedSlot = null; this.render(); this.ctx.replayScene.setState(this.currentCall, 0, null); });
    this.root.querySelector('#rep-field-1')?.addEventListener('click', () => { this.field = 1; this.selectedSlot = null; this.render(); this.ctx.replayScene.setState(this.currentCall, 1, null); });
    this.root.querySelectorAll('[data-slot]').forEach((b) => b.addEventListener('click', () => this.pickSlot(Number(b.dataset.slot))));
    this.root.querySelector('#rep-skip')?.addEventListener('click', () => this.pickSlot(-1));
    this.root.querySelector('#rep-model')?.addEventListener('click', () => this.pickSlot(q.forced_learned));
    this.root.querySelector('#rep-rule')?.addEventListener('click', () => this.pickSlot(q.forced_loss_x_uncertainty));
    this.root.querySelector('#rep-tau')?.addEventListener('input', (e) => { this.customThreshold = Number(e.target.value); this.render(); });
    this.root.querySelector('#rep-diag-btn')?.addEventListener('click', () => this.ctx.openDiagnostics?.());
    this.root.querySelector('#rep-export')?.addEventListener('click', () => {
      const blob = new Blob([JSON.stringify(c, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `halfsecond_call_${c.call_index + 1}.json`;
      a.click();
      showToast(`Exported Call #${c.call_index + 1} signed-gain record.`, 'info', 2200);
    });
    this.root.querySelector('#rep-rerun-btn')?.addEventListener('click', async (ev) => {
      const btn = ev.currentTarget;
      btn.disabled = true;
      btn.textContent = 'Running…';
      try {
        const seed = Number(this.root.querySelector('#rep-seed-in').value || 42);
        const nCalls = Number(this.root.querySelector('#rep-n-in').value || 600);
        const res = await api.runSimulation({ seed, n_calls: nCalls, activate: true });
        store.set({ metrics: res.metrics });
        this.ctx.onMetricsUpdated?.(res.metrics);
        showToast(`Simulation seed ${seed} completed in ${res.elapsed_ms} ms (${res.backend_engine}).`, 'info');
        await this.loadFilter(this.filter);
      } catch (err) {
        showToast(`Simulation failed: ${err.message}`, 'err');
      } finally {
        btn.disabled = false;
        btn.textContent = 'Run & Activate New Seed';
      }
    });
  }
}
