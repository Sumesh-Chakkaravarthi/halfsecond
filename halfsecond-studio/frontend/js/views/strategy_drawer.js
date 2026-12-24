/**
 * HalfSecond Studio — Multi-Turn Voice Recovery Strategy Benchmark Drawer
 * Compares HalfSecond vs Confirmation-Only vs Opus FEC vs Full Resend vs No Recovery
 * (Blueprint page 8: "Compare against confirmation alone. If it is faster and more
 * accurate, report that result.").
 */

import { renderLatencyComparisonBars, renderStrategyScatter } from '../core/strategy_charts.js';
import { store } from '../core/store.js';

export class StrategyBenchmarkDrawer {
  constructor() {
    this.nTurns = 240;
    this.rttMs = 120;
    this.lossProb = 0.35;
    this.data = null;
    this.backdrop = null;
    this._build();
  }

  _build() {
    const el = document.createElement('div');
    el.className = 'modal-backdrop';
    el.id = 'strat-backdrop';
    el.hidden = true;
    el.innerHTML = `
      <div class="cmdk-dialog" role="dialog" aria-modal="true" aria-label="Multi-turn strategy benchmark" style="width:min(900px,95vw);max-height:86vh;display:flex;flex-direction:column;">
        <div class="flex-between" style="padding:14px 18px;border-bottom:1px solid var(--border-subtle);">
          <div>
            <span class="eyebrow">Product Feasibility · Blueprint Page 08</span>
            <h2>Selective Replay vs Confirmation-Only vs Opus FEC vs Full Resend</h2>
          </div>
          <button type="button" class="btn-sm btn-ghost" id="str-close">Close ESC</button>
        </div>
        <div style="padding:14px 18px;border-bottom:1px solid var(--border-subtle);" class="grid-3">
          <div class="control-row">
            <div class="control-label"><span>RTT Delay</span><span class="mono cyan" id="str-rtt-lbl">120 ms</span></div>
            <input type="range" id="str-rtt" min="20" max="600" step="20" value="120" />
          </div>
          <div class="control-row">
            <div class="control-label"><span>Turn Burst Loss Prob</span><span class="mono amber" id="str-loss-lbl">35%</span></div>
            <input type="range" id="str-loss" min="5" max="75" step="5" value="35" />
          </div>
          <div class="control-row">
            <div class="control-label"><span>Simulated Turns</span><span class="mono accent" id="str-n-lbl">240</span></div>
            <input type="range" id="str-n" min="100" max="800" step="20" value="240" />
          </div>
        </div>
        <div id="str-body" style="padding:16px 18px;overflow-y:auto;display:flex;flex-direction:column;gap:14px;"></div>
      </div>
    `;
    document.body.appendChild(el);
    this.backdrop = el;

    el.addEventListener('click', (e) => { if (e.target === el) this.close(); });
    el.querySelector('#str-close')?.addEventListener('click', () => this.close());
    const sync = (id, lblId, fmt, key) => {
      el.querySelector(id)?.addEventListener('input', (e) => {
        const v = Number(e.target.value);
        this[key] = key === 'lossProb' ? v / 100 : v;
        el.querySelector(lblId).textContent = fmt(v);
      });
      el.querySelector(id)?.addEventListener('change', () => this.refresh());
    };
    sync('#str-rtt', '#str-rtt-lbl', (v) => `${v} ms`, 'rttMs');
    sync('#str-loss', '#str-loss-lbl', (v) => `${v}%`, 'lossProb');
    sync('#str-n', '#str-n-lbl', (v) => `${v}`, 'nTurns');
  }

  async open() {
    this.backdrop.hidden = false;
    await this.refresh();
  }

  close() {
    this.backdrop.hidden = true;
  }

  async refresh() {
    const body = this.backdrop.querySelector('#str-body');
    if (!store.get().backendLive) {
      body.innerHTML = '<div class="callout-bar amber">Start FastAPI (`./start.sh`) to run live multi-turn strategy Monte Carlo comparisons.</div>';
      return;
    }
    const resp = await fetch(
      `${window.location.origin}/api/dispatch/benchmark?n_turns=${this.nTurns}&rtt_ms=${this.rttMs}&loss_prob=${this.lossProb}`,
    );
    this.data = await resp.json();
    const strats = this.data.strategies || [];

    const rowsHtml = strats.map((s) => `
      <tr class="${s.id === 'halfsecond' ? 'row-highlight' : s.id === 'confirm_only' ? 'row-warn' : ''}">
        <td><strong>${s.strategy}</strong><br/><span class="tiny muted">${s.notes}</span></td>
        <td class="mono">${(s.exact_match * 100).toFixed(1)}%</td>
        <td class="mono">${s.avg_bytes_per_turn.toLocaleString()} B</td>
        <td class="mono">${s.p50_latency_ms} ms</td>
        <td class="mono">${s.p95_latency_ms} ms</td>
      </tr>
    `).join('');

    body.innerHTML = `
      <div class="callout-bar amber tiny">
        <strong>SIMULATED PRODUCT COMPARISON:</strong> ${this.data.insight}
      </div>
      <div class="grid-2">
        <div class="chart-box">${renderStrategyScatter(strats, 'p95_latency_ms', 'p95 Turn Latency (ms)', 'ms')}</div>
        <div class="chart-box">${renderStrategyScatter(strats, 'avg_bytes_per_turn', 'Avg Total Bytes / Turn (RFC 7587)', 'B')}</div>
      </div>
      <div class="chart-box">
        <div class="tiny muted mono" style="margin-bottom:4px;">p50 (solid) vs p95 (translucent) Turn Latency</div>
        ${renderLatencyComparisonBars(strats)}
      </div>
      <table>
        <thead><tr><th>Strategy</th><th>Exact Match</th><th>Bytes/Turn</th><th>p50</th><th>p95</th></tr></thead>
        <tbody>${rowsHtml}</tbody>
      </table>
    `;
  }
}
