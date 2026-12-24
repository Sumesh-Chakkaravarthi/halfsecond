/**
 * View 07 — Research Boundary, 17 Citations, Hiring Playbooks & 45-Second Launch Video Storyboard
 * Shares Scene 6's 17-node 3D citation constellation backdrop.
 */

import { showToast, store } from '../core/store.js';

export class ResearchView {
  constructor(root, ctx) {
    this.root = root;
    this.ctx = ctx; // { switchView, roadmapScene }
    this.refFilter = 'all';
    this.activeStoryIdx = 0;
    this.storyTimer = null;
    this.deckOpen = true;
    this._mounted = false;
  }

  ensureLoaded() {
    if (!this._mounted) {
      this._mounted = true;
      const k = store.get().knowledge;
      this.ctx.roadmapScene?.setData(k?.references || [], new Set());
      this.render();
    }
  }

  render() {
    const k = store.get().knowledge;
    if (!k) return;
    const refs = (k.references || []).filter((r) => this.refFilter === 'all' || r.cluster === this.refFilter);
    const story = k.launch_storyboard || [];
    const curStory = story[this.activeStoryIdx] || null;
    const progPct = story.length ? ((this.activeStoryIdx + 1) / story.length) * 100 : 0;

    const priorCards = (k.business_problem?.prior_work_matrix || []).map((pw) => `
      <div class="prior-art-card">
        <div class="flex-between">
          <strong style="font-size:12px;">${pw.area}</strong>
          <span class="mono tiny muted">[${pw.ref_ids.join(',')}]</span>
        </div>
        <p class="tiny secondary">${pw.what_exists}</p>
        <p class="tiny accent"><strong>Delta:</strong> ${pw.halfsecond_delta}</p>
      </div>
    `).join('');

    const hiringHtml = (k.hiring_playbooks || []).map((h) => `
      <div class="ref-card">
        <div class="flex-between"><strong>${h.stage}</strong><span class="tag violet">${h.signal_ref}</span></div>
        <div class="tiny secondary"><strong>Focus:</strong> ${h.focus}</div>
        <div class="tiny secondary"><strong>Show:</strong> ${h.what_to_show}</div>
        <div class="tiny coral"><strong>Avoid:</strong> ${h.antipattern}</div>
      </div>
    `).join('');

    this.root.innerHTML = `
      <div class="hud-deck-split ${this.deckOpen ? '' : 'deck-collapsed'}">
        <!-- Left Column: Evidence Guardrails, Launch Templates & GitHub Checklist -->
        <div class="hud-col">
          <div class="glass-card amber">
            <div class="card-header">
              <span class="card-title">Evidence &amp; Novelty Boundary</span>
              <button type="button" class="btn-sm btn-ghost" id="res-toggle-deck">${this.deckOpen ? 'Show 3D' : 'Show Deck'}</button>
            </div>
            <p class="tiny" style="color:#fef3c7;">${k.overview?.boundary_note || ''}</p>
            <p class="tiny muted">Always check related work before publishing. Never imply employer endorsement, job guarantees, or "world first" status.</p>
          </div>

          <div class="glass-card accent">
            <div class="card-header">
              <span class="card-title">Verified Résumé Template</span>
              <button type="button" class="btn-sm btn-ghost" id="res-copy-tpl">Copy</button>
            </div>
            <p class="tiny mono secondary" id="res-tpl-text">${k.resume_strategy?.resume_template || ''}</p>
            <p class="tiny muted">${k.resume_strategy?.tie_guidance || ''}</p>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">LinkedIn Launch Opening</span>
              <button type="button" class="btn-sm btn-ghost" id="res-copy-li">Copy</button>
            </div>
            <p class="tiny secondary" id="res-li-text">“${k.resume_strategy?.linkedin_template || ''}”</p>
          </div>

          <div class="glass-card">
            <span class="card-title">GitHub Above-the-Fold Checklist</span>
            <ul class="tiny secondary" style="margin:0;padding-left:16px;display:flex;flex-direction:column;gap:4px;">
              ${(k.github_above_fold || []).map((g) => `<li>${g}</li>`).join('')}
            </ul>
          </div>
        </div>

        <!-- Center Stage Spacer showcasing 17-Node 3D Research Constellation -->
        <div class="hud-stage-spacer">
          <div class="float-top" style="align-self:center;">
            <span class="tag violet">17-Node 3D Research Constellation · Drag to inspect</span>
          </div>
          <div></div>
        </div>

        <!-- Right Scrollable Research Matrix, 45s Video Storyboard & 17 Sources -->
        ${this.deckOpen ? `
        <div class="hud-overlay-scroll">
          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">45-Second Launch Video Storyboard</span>
              <div class="flex-row">
                <button type="button" class="btn-sm btn-primary" id="st-play">${this.storyTimer ? 'Pause' : '▶ Auto-play'}</button>
                ${curStory ? `<button type="button" class="btn-sm btn-ghost" id="st-jump">Open Scene</button>` : ''}
              </div>
            </div>
            <div class="story-progress"><i style="width:${progPct}%"></i></div>
            <div class="grid-2">
              ${story.map((s, i) => `
                <button type="button" class="story-step ${i === this.activeStoryIdx ? 'active' : ''}" data-st="${i}">
                  <span class="mono tiny accent">${s.segment}</span>
                  <strong style="font-size:11.5px;">${s.title}</strong>
                </button>
              `).join('')}
            </div>
            ${curStory ? `<div class="callout-bar tiny"><strong>${curStory.segment} · ${curStory.title}:</strong> ${curStory.visual}<br/><em class="muted">Caption: “${curStory.narration}”</em></div>` : ''}
          </div>

          <div class="glass-card">
            <span class="card-title">Prior-Art Overlap vs Specific HalfSecond Delta</span>
            <div class="prior-art-list">${priorCards}</div>
          </div>

          <div class="glass-card">
            <span class="card-title">What To Show At Each Hiring Stage</span>
            <div style="display:flex;flex-direction:column;gap:8px;">${hiringHtml}</div>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">17 Annotated Research &amp; Hiring Sources</span>
            </div>
            <div class="flex-row">
              <button type="button" class="seg-btn ${this.refFilter === 'all' ? 'active' : ''}" data-rf="all">All</button>
              <button type="button" class="seg-btn ${this.refFilter === 'hiring' ? 'active' : ''}" data-rf="hiring">Hiring</button>
              <button type="button" class="seg-btn ${this.refFilter === 'problem' ? 'active' : ''}" data-rf="problem">Problem</button>
              <button type="button" class="seg-btn ${this.refFilter === 'prior_work' ? 'active' : ''}" data-rf="prior_work">Prior Art</button>
              <button type="button" class="seg-btn ${this.refFilter === 'stack' ? 'active' : ''}" data-rf="stack">Stack</button>
            </div>
            <div style="display:flex;flex-direction:column;gap:7px;">
              ${refs.map((r) => `
                <div class="ref-card">
                  <div class="flex-between">
                    <span class="mono tiny ${r.cluster === 'hiring' ? 'violet' : r.cluster === 'problem' ? 'amber' : r.cluster === 'prior_work' ? 'coral' : 'cyan'}">[${String(r.id).padStart(2, '0')}] ${r.short}</span>
                    <span class="tag tiny">${r.group}</span>
                  </div>
                  <strong style="font-size:12px;">${r.title}</strong>
                  <p class="tiny muted">${r.detail}</p>
                  ${r.url ? `<a href="${r.url}" target="_blank" rel="noopener noreferrer" class="tiny mono">Open source ↗</a>` : ''}
                </div>
              `).join('')}
            </div>
          </div>
        </div>
        ` : `<button type="button" class="deck-toggle-btn" id="res-expand-deck">◀ STUDY DECK</button>`}
      </div>
    `;

    this.root.querySelectorAll('[data-rf]').forEach((b) => {
      b.addEventListener('click', () => { this.refFilter = b.dataset.rf; this.render(); });
    });
    this.root.querySelectorAll('[data-st]').forEach((b) => {
      b.addEventListener('click', () => { this.activeStoryIdx = Number(b.dataset.st); this.render(); });
    });
    this.root.querySelector('#st-jump')?.addEventListener('click', () => {
      if (curStory?.scene_target) this.ctx.switchView(curStory.scene_target);
    });
    this.root.querySelector('#st-play')?.addEventListener('click', () => {
      if (this.storyTimer) {
        window.clearInterval(this.storyTimer);
        this.storyTimer = null;
      } else {
        this.storyTimer = window.setInterval(() => {
          this.activeStoryIdx = (this.activeStoryIdx + 1) % Math.max(1, story.length);
          this.render();
        }, 3200);
      }
      this.render();
    });
    this.root.querySelector('#res-copy-tpl')?.addEventListener('click', () => {
      navigator.clipboard?.writeText(k.resume_strategy?.resume_template || '').catch(() => {});
      showToast('Copied verified résumé template (placeholders preserved).', 'info', 2200);
    });
    this.root.querySelector('#res-copy-li')?.addEventListener('click', () => {
      navigator.clipboard?.writeText(k.resume_strategy?.linkedin_template || '').catch(() => {});
      showToast('Copied LinkedIn opening draft.', 'info', 2200);
    });
    this.root.querySelector('#res-toggle-deck')?.addEventListener('click', () => {
      this.deckOpen = !this.deckOpen;
      this.render();
    });
    this.root.querySelector('#res-expand-deck')?.addEventListener('click', () => {
      this.deckOpen = true;
      this.render();
    });
  }
}
