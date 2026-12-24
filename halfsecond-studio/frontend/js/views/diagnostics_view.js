/**
 * HalfSecond Studio — Interactive Failure Taxonomy, Stratification & Disagreement Explorer
 * Designed for ML interviews (Quora ref [3]): inspect every root-cause bucket,
 * severity stratum, pairwise policy disagreement matrix, and jump directly to
 * any example call ID inside 3D Replay Lab.
 */

import { showToast, store } from '../core/store.js';

export class DiagnosticsDrawer {
  constructor(onJumpCall) {
    this.onJumpCall = onJumpCall;
    this.backdrop = null;
    this.taxonomy = null;
    this.harmPatterns = null;
    this.stratified = null;
    this.disagreement = null;
    this.policy = 'learned';
    this.mode = 'forced';
    this._buildShell();
  }

  _buildShell() {
    const el = document.createElement('div');
    el.className = 'modal-backdrop';
    el.id = 'diag-backdrop';
    el.hidden = true;
    el.innerHTML = `
      <div class="cmdk-dialog" role="dialog" aria-modal="true" aria-label="Failure taxonomy diagnostics" style="width:min(940px,95vw);max-height:86vh;display:flex;flex-direction:column;">
        <div class="flex-between" style="padding:14px 18px;border-bottom:1px solid var(--border-subtle);">
          <div>
            <span class="eyebrow">ML Interview Failure Analysis</span>
            <h2>Root-Cause Taxonomy, Severity Strata &amp; Disagreement Matrix</h2>
          </div>
          <div class="flex-row">
            <select id="dg-policy">
              <option value="learned">Learned selector</option>
              <option value="loss_x_uncertainty">Loss × uncertainty</option>
              <option value="largest_loss">Largest loss</option>
            </select>
            <select id="dg-mode">
              <option value="forced">Mandatory (1×500ms)</option>
              <option value="optional">Optional (skip)</option>
            </select>
            <button type="button" class="btn-sm btn-ghost" id="dg-close">Close ESC</button>
          </div>
        </div>
        <div id="dg-body" style="padding:16px 18px;overflow-y:auto;display:flex;flex-direction:column;gap:14px;"></div>
      </div>
    `;
    document.body.appendChild(el);
    this.backdrop = el;

    el.addEventListener('click', (e) => {
      if (e.target === el) this.close();
    });
    el.querySelector('#dg-close')?.addEventListener('click', () => this.close());
    el.querySelector('#dg-policy')?.addEventListener('change', (e) => { this.policy = e.target.value; this.refresh(); });
    el.querySelector('#dg-mode')?.addEventListener('change', (e) => { this.mode = e.target.value; this.refresh(); });
  }

  async open() {
    this.backdrop.hidden = false;
    await this.refresh();
  }

  close() {
    this.backdrop.hidden = true;
  }

  async refresh() {
    const body = this.backdrop.querySelector('#dg-body');
    if (!store.get().backendLive) {
      body.innerHTML = '<div class="callout-bar amber">Start the FastAPI backend (`./start.sh`) to compute live error taxonomy & stratification across all 1,200 questions.</div>';
      return;
    }
    body.innerHTML = '<div class="skeleton" style="height:180px;"></div>';
    try {
      const [tax, strat, dis] = await Promise.all([
        fetch(`${window.location.origin}/api/diagnostics/taxonomy?policy=${this.policy}&mode=${this.mode}`).then((r) => r.json()),
        fetch(`${window.location.origin}/api/diagnostics/stratified?mode=${this.mode}`).then((r) => r.json()),
        fetch(`${window.location.origin}/api/diagnostics/disagreement?mode=${this.mode}`).then((r) => r.json()),
      ]);
      this.taxonomy = tax.taxonomy;
      this.harmPatterns = tax.harm_patterns;
      this.stratified = strat;
      this.disagreement = dis;
      this._renderContent(body);
    } catch (err) {
      body.innerHTML = `<div class="callout-bar coral">Failed to load diagnostics: ${err.message}</div>`;
    }
  }

  _renderContent(body) {
    const t = this.taxonomy;
    const hp = this.harmPatterns;
    const st = this.stratified;
    const dis = this.disagreement;

    const bucketsHtml = (t.buckets || []).map((b) => `
      <div class="ref-card" style="border-color:${b.severity === 'critical' ? 'var(--border-coral)' : b.severity === 'good' ? 'var(--border-strong)' : b.severity === 'warn' ? 'var(--border-amber)' : 'var(--border-neutral)'};">
        <div class="flex-between">
          <strong style="font-size:12px;">${b.label}</strong>
          <span class="tag ${b.severity === 'critical' ? 'coral' : b.severity === 'good' ? 'mint' : b.severity === 'warn' ? 'amber' : ''}">${b.count} (${b.share_pct}%)</span>
        </div>
        <p class="tiny secondary">${b.description}</p>
        <p class="tiny muted"><strong>Mitigation:</strong> ${b.mitigation}</p>
        ${b.example_calls.length ? `<div class="flex-row">${b.example_calls.slice(0, 6).map((cid) => `<button type="button" class="chip-btn" data-jump-call="${cid}">Call #${cid + 1}</button>`).join('')}</div>` : ''}
      </div>
    `).join('');

    const strataRows = [...(st.loss_severity || []), ...(st.by_field || [])].map((row) => `
      <tr>
        <td>${row.label}</td>
        <td class="mono">${row.fields}</td>
        <td class="mono">${(row.before * 100).toFixed(1)}%</td>
        <td class="mono accent">${row.policies.learned ? `${(row.policies.learned.exact_match * 100).toFixed(1)}%` : '—'}</td>
        <td class="mono amber">${row.policies.loss_x_uncertainty ? `${(row.policies.loss_x_uncertainty.exact_match * 100).toFixed(1)}%` : '—'}</td>
        <td class="mono">${(row.oracle * 100).toFixed(1)}%</td>
      </tr>
    `).join('');

    const wlRows = (dis.learned_vs_baselines || []).map((w) => `
      <tr>
        <td>Learned vs ${w.label}</td>
        <td class="mono accent">${w.learned_wins}</td>
        <td class="mono coral">${w.baseline_wins}</td>
        <td class="mono muted">${w.ties}</td>
        <td class="mono">${w.disagree_fields}</td>
        <td class="mono ${w.net_pp >= 0 ? 'accent' : 'coral'}">${w.net_pp >= 0 ? '+' : ''}${w.net_pp.toFixed(2)} pp</td>
      </tr>
    `).join('');

    body.innerHTML = `
      <div class="callout-bar ${t.field_balance.order.harmed + t.field_balance.gate.harmed > 0 ? 'coral' : ''}">
        <strong>${t.headline}</strong><br/>
        <span class="tiny">Order code: +${t.field_balance.order.fixed} fixed / −${t.field_balance.order.harmed} harmed · Gate code: +${t.field_balance.gate.fixed} fixed / −${t.field_balance.gate.harmed} harmed · SIMULATED ONLY</span>
      </div>

      <div class="grid-3">
        <div class="kpi-tile"><span class="kpi-label">Harm Mean Loss</span><span class="kpi-val coral">${(hp.harm_loss_fraction.mean * 100).toFixed(1)}%</span><span class="kpi-sub">n=${hp.harm_loss_fraction.count} harms</span></div>
        <div class="kpi-tile"><span class="kpi-label">Harm Mean Est Gain</span><span class="kpi-val amber">${(hp.harm_predicted_gain.mean * 100).toFixed(1)} pp</span><span class="kpi-sub">vs repair ${(hp.repair_predicted_gain.mean * 100).toFixed(1)} pp</span></div>
        <div class="kpi-tile"><span class="kpi-label">Repair Mean Loss</span><span class="kpi-val accent">${(hp.repair_loss_fraction.mean * 100).toFixed(1)}%</span><span class="kpi-sub">n=${hp.repair_loss_fraction.count} repairs</span></div>
      </div>

      <div class="ref-grid">${bucketsHtml}</div>

      <div class="glass-card">
        <span class="card-title">Stratified Performance (Loss Severity &amp; Field Position)</span>
        <table>
          <thead><tr><th>Stratum</th><th>Fields</th><th>No Replay</th><th>Learned</th><th>Loss×Unc</th><th>Oracle</th></tr></thead>
          <tbody>${strataRows}</tbody>
        </table>
      </div>

      <div class="glass-card">
        <span class="card-title">Pairwise Learned vs Baseline Win / Loss / Tie Ledger</span>
        <table>
          <thead><tr><th>Comparison</th><th>Wins</th><th>Losses</th><th>Ties</th><th>Disagree</th><th>Net Δ</th></tr></thead>
          <tbody>${wlRows}</tbody>
        </table>
      </div>
    `;

    body.querySelectorAll('[data-jump-call]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const cid = Number(btn.dataset.jumpCall);
        this.close();
        if (this.onJumpCall) this.onJumpCall(cid);
        showToast(`Jumped to Call #${cid + 1} in 3D Replay Lab.`, 'info', 2200);
      });
    });
  }
}
