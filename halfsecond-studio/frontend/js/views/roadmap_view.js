/**
 * View 06 — 8-Week Build Roadmap, Early-Exit Gate, Compute Estimator & Dataset Protocol
 * Paired with Scene 6's ascending 8-week helix monument.
 */

import { api } from '../core/api_client.js';
import { showToast, store } from '../core/store.js';

export class RoadmapView {
  constructor(root, ctx) {
    this.root = root;
    this.ctx = ctx; // { roadmapScene }
    this.computeRes = null;
    this.exitRes = null;
    this.splitRes = null;
    this.cacheInfo = null;
    this.fsddInfo = null;
    this.clips = 800;
    this.variants = 3;
    this.secPerDecode = 0.2;
    this.oracleInput = 0.81;
    this.ruleInput = 0.74;
    this.deckOpen = true;
    this._mounted = false;
  }

  async ensureLoaded() {
    if (!this._mounted) {
      this._mounted = true;
      await this.refreshTools();
    }
    this._syncScene();
  }

  _syncScene() {
    const k = store.get().knowledge;
    const completed = new Set(store.get().completedTasks || []);
    const doneWeeks = new Set();
    (k?.roadmap || []).forEach((w) => {
      if (w.tasks.every((t) => completed.has(t.id))) doneWeeks.add(w.week);
    });
    this.ctx.roadmapScene?.setData(k?.references || [], doneWeeks);
  }

  async refreshTools() {
    if (store.get().backendLive) {
      const [comp, ex, cache, fsdd] = await Promise.all([
        api.estimateCompute({ clips: this.clips, corruption_variants: this.variants, sec_per_decode: this.secPerDecode }),
        api.checkEarlyExit({ n_clips: 40, no_replay_acc: 0.62, best_rule_acc: this.ruleInput, oracle_acc: this.oracleInput }),
        api.getCacheStats(),
        api.getFsddStatus(),
      ]);
      this.computeRes = comp;
      this.exitRes = ex;
      this.cacheInfo = cache;
      this.fsddInfo = fsdd;
    }
    this.render();
  }

  render() {
    const k = store.get().knowledge;
    const doneSet = new Set(store.get().completedTasks || []);
    const protoSet = new Set(store.get().checkedProtocol || []);
    const weeks = k?.roadmap || [];
    const totalTasks = weeks.reduce((acc, w) => acc + w.tasks.length, 0);
    const doneTasks = weeks.reduce((acc, w) => acc + w.tasks.filter((t) => doneSet.has(t.id)).length, 0);

    const weeksHtml = weeks.map((w) => {
      const wDone = w.tasks.filter((t) => doneSet.has(t.id)).length;
      const complete = wDone === w.tasks.length && w.tasks.length > 0;
      return `
        <div class="week-card ${w.week === 1 ? 'gate' : complete ? 'complete' : ''}">
          <div class="flex-between">
            <div>
              <span class="eyebrow ${w.week === 1 ? 'amber' : ''}">${w.code}</span>
              <h3>${w.title}</h3>
            </div>
            <span class="tag ${complete ? 'mint' : w.week === 1 ? 'amber' : ''}">${wDone}/${w.tasks.length} · ${w.hours}</span>
          </div>
          <p class="tiny secondary">${w.summary}</p>
          <div class="callout-bar ${w.week === 1 ? 'amber' : 'cyan'} tiny"><strong>Exit gate:</strong> ${w.exit_gate}</div>
          <div>
            ${w.tasks.map((t) => `
              <label class="check-item tiny ${doneSet.has(t.id) ? 'done' : ''}">
                <input type="checkbox" data-task="${t.id}" ${doneSet.has(t.id) ? 'checked' : ''} />
                <span>${t.label} <em class="mono muted">(${t.day})</em></span>
              </label>
            `).join('')}
          </div>
        </div>
      `;
    }).join('');

    const datasetsHtml = (k?.dataset_cards || []).map((d) => `
      <div class="ref-card">
        <div class="flex-between"><strong>${d.name}</strong><span class="tag cyan tiny">${d.size.split('·')[0].trim()}</span></div>
        <div class="tiny muted">${d.split} · ${d.audio_spec}</div>
        <div class="tiny secondary">${d.limitations.map((x) => `• ${x}`).join('<br/>')}</div>
      </div>
    `).join('');

    const protoHtml = (k?.protocol_checklist || []).map((p) => `
      <label class="check-item tiny ${protoSet.has(p.id) ? 'done' : ''}">
        <input type="checkbox" data-proto="${p.id}" ${protoSet.has(p.id) ? 'checked' : ''} />
        <span><span class="tag" style="margin-right:4px;">${p.category}</span>${p.item}</span>
      </label>
    `).join('');

    this.root.innerHTML = `
      <div class="hud-deck-split ${this.deckOpen ? '' : 'deck-collapsed'}">
        <!-- Left Rail: Feasibility Gate, Compute Estimator & Split Hasher -->
        <div class="hud-col">
          <div class="glass-card accent">
            <div class="card-header">
              <span class="card-title">Build Progress</span>
              <div class="flex-row">
                <span class="tag mint">${doneTasks}/${totalTasks} DONE</span>
                <button type="button" class="btn-sm btn-ghost" id="rm-toggle-deck">${this.deckOpen ? '3D' : 'Deck'}</button>
              </div>
            </div>
            <div class="story-progress"><i style="width:${totalTasks ? Math.round((doneTasks / totalTasks) * 100) : 0}%"></i></div>
            <p class="tiny muted">96–120 hrs total (~12–15 hrs/wk). Start consented speaker outreach in Week 1.</p>
            <button type="button" class="btn-sm btn-primary" id="rm-open-consent">Open 40-Speaker Consent &amp; Script Studio</button>
          </div>

          <div class="glass-card amber">
            <div class="card-header">
              <span class="card-title">Week 1 Early-Exit Gate</span>
              <span class="tag amber">FALSIFIABLE</span>
            </div>
            <div class="grid-2">
              <label class="tiny muted">Best Rule Acc<br /><input type="number" id="rm-rule" step="0.01" min="0" max="1" value="${this.ruleInput}" style="width:100%;" /></label>
              <label class="tiny muted">Oracle Acc<br /><input type="number" id="rm-oracle" step="0.01" min="0" max="1" value="${this.oracleInput}" style="width:100%;" /></label>
            </div>
            <button type="button" class="btn-amber btn-sm" id="rm-check-exit">Evaluate Ceiling</button>
            ${this.exitRes ? `<div class="callout-bar ${this.exitRes.headroom_over_rule_pp < 2 ? 'coral' : ''} tiny"><strong>${this.exitRes.verdict}</strong><br/>${this.exitRes.action}</div>` : ''}
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Compute Before Spending</span>
              <span class="tag cyan">PAGE 09</span>
            </div>
            <div class="grid-3">
              <label class="tiny muted">Clips<input type="number" id="rm-clips" value="${this.clips}" style="width:100%;" /></label>
              <label class="tiny muted">Variants<input type="number" id="rm-var" value="${this.variants}" style="width:100%;" /></label>
              <label class="tiny muted">s/decode<input type="number" id="rm-sec" step="0.05" value="${this.secPerDecode}" style="width:100%;" /></label>
            </div>
            <button type="button" class="btn-primary btn-sm" id="rm-est-btn">Estimate Decodes</button>
            ${this.computeRes ? `
              <div class="grid-2">
                <div class="kpi-tile"><span class="kpi-label">Total Decodes</span><span class="kpi-val" style="font-size:15px;">${this.computeRes.total_decodes.toLocaleString()}</span><span class="kpi-sub">${this.computeRes.windows_per_clip} win/clip</span></div>
                <div class="kpi-tile"><span class="kpi-label">Serial CPU</span><span class="kpi-val amber" style="font-size:15px;">${this.computeRes.serial_hours} h</span><span class="kpi-sub">GPU ~${this.computeRes.gpu_minutes}m ($${this.computeRes.estimated_gpu_usd})</span></div>
              </div>
              <p class="tiny secondary">${this.computeRes.recommendation}</p>
            ` : ''}
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">SQLite Decode Cache &amp; FSDD</span>
              <button type="button" class="btn-sm btn-ghost" id="rm-hash-split">Hash 40-Spk Split</button>
            </div>
            <div class="tiny mono secondary">
              Cache entries: <strong>${this.cacheInfo?.cache?.cached_decodes ?? 0}</strong> · Runs logged: <strong>${this.cacheInfo?.cache?.recorded_runs ?? 0}</strong><br/>
              External FSDD: <strong class="${this.fsddInfo?.present ? 'accent' : 'amber'}">${this.fsddInfo?.present ? 'FOUND (3,000 WAVs)' : 'NOT DOWNLOADED'}</strong>
            </div>
            ${this.splitRes ? `<div class="tiny mono muted" style="word-break:break-all;">24/6/10 SHA-256: <span class="accent">${this.splitRes.manifest_sha256.slice(0, 28)}…</span> (disjoint: ${this.splitRes.disjoint_verified})</div>` : ''}
          </div>
        </div>

        <!-- Center Spacer showcasing 8-Week 3D Helix -->
        <div class="hud-stage-spacer">
          <div class="float-top" style="align-self:center;">
            <span class="tag mint">8-Week Build Helix · W1 Early-Exit Gate Ring</span>
          </div>
          <div></div>
        </div>

        <!-- Right Scrollable 8-Week Deck & Data Cards -->
        ${this.deckOpen ? `
        <div class="hud-overlay-scroll">
          <div style="display:flex;flex-direction:column;gap:10px;">${weeksHtml}</div>
          <div class="glass-card">
            <span class="card-title">Three Datasets, Distinct Claims</span>
            <div style="display:flex;flex-direction:column;gap:8px;">${datasetsHtml}</div>
          </div>
          <div class="glass-card">
            <span class="card-title">Pre-Registered Evaluation Protocol Checklist</span>
            <div style="display:flex;flex-direction:column;gap:4px;">${protoHtml}</div>
          </div>
        </div>
        ` : `<button type="button" class="deck-toggle-btn" id="rm-expand-deck">◀ 8-WK DECK</button>`}
      </div>
    `;

    this.root.querySelectorAll('[data-task]').forEach((cb) => {
      cb.addEventListener('change', () => {
        store.toggleTask(cb.dataset.task);
        this._syncScene();
        this.render();
      });
    });
    this.root.querySelectorAll('[data-proto]').forEach((cb) => {
      cb.addEventListener('change', () => {
        store.toggleProtocolItem(cb.dataset.proto);
        this.render();
      });
    });
    this.root.querySelector('#rm-check-exit')?.addEventListener('click', () => {
      this.ruleInput = Number(this.root.querySelector('#rm-rule').value || 0.74);
      this.oracleInput = Number(this.root.querySelector('#rm-oracle').value || 0.81);
      this.refreshTools();
    });
    this.root.querySelector('#rm-est-btn')?.addEventListener('click', () => {
      this.clips = Number(this.root.querySelector('#rm-clips').value || 800);
      this.variants = Number(this.root.querySelector('#rm-var').value || 3);
      this.secPerDecode = Number(this.root.querySelector('#rm-sec').value || 0.2);
      this.refreshTools();
    });
    this.root.querySelector('#rm-open-consent')?.addEventListener('click', () => this.ctx.openProtocolStudio?.());
    this.root.querySelector('#rm-hash-split')?.addEventListener('click', async () => {
      if (!store.get().backendLive) { showToast('Start FastAPI to hash speaker splits.', 'warn'); return; }
      const speakers = Array.from({ length: 40 }, (_, i) => `SPK_${String(i + 1).padStart(2, '0')}`);
      this.splitRes = await api.hashSplit(speakers, 42);
      showToast('Immutable 24/6/10 speaker-disjoint SHA-256 generated.', 'info');
      this.render();
    });
    this.root.querySelector('#rm-toggle-deck')?.addEventListener('click', () => {
      this.deckOpen = !this.deckOpen;
      this.render();
    });
    this.root.querySelector('#rm-expand-deck')?.addEventListener('click', () => {
      this.deckOpen = true;
      this.render();
    });
  }
}
