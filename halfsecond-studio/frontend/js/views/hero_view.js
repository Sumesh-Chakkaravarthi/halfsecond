/**
 * View 01 — Executive Hero & Business Problem Briefing
 * Paired directly with Scene 1 ("Send fifteen boxes to gate sixty.")
 */

import { api } from '../core/api_client.js';
import { audioEngine } from '../core/audio_engine.js';
import { renderHorizontalBars } from '../core/charts.js';
import { showToast, store } from '../core/store.js';

export class HeroView {
  constructor(root, ctx) {
    this.root = root;
    this.ctx = ctx; // { switchView, heroScene }
    this.activeField = 'boxes';
    this.render();
  }

  setField(field, playAudio = true) {
    this.activeField = field;
    store.set({ heroQuery: field });
    this.ctx.heroScene.setQueryField(field);
    const tx = field === 'boxes' ? -3.55 : 5.55;
    const col = field === 'boxes' ? [0.56, 0.96, 0.81] : [0.96, 0.62, 0.08];
    this.ctx.shockwaves?.trigger([tx, -0.45, 0.35], col, 5.4, 0.95);
    if (playAudio) audioEngine.playTone('switch');
    this.syncQueryUi();
  }

  syncQueryUi() {
    this.root.querySelectorAll('[data-qfield]').forEach((b) => {
      b.classList.toggle('active', b.dataset.qfield === this.activeField);
    });
    const callout = this.root.querySelector('#hero-query-callout');
    if (callout) {
      callout.className = `callout-bar ${this.activeField === 'boxes' ? '' : 'amber'}`;
      callout.innerHTML = this.activeField === 'boxes'
        ? `<strong>How many boxes?</strong> Request the 500 ms source window spanning <em>“fifteen”</em> (0.48–1.12 s). Leaves <em>“sixty”</em> untouched.`
        : `<strong>Which gate?</strong> Keep the exact same damaged audio fixed — shift the 500 ms request to <em>“sixty”</em> (2.38–3.04 s).`;
    }
  }

  render() {
    const m = store.get().metrics;
    const beforePct = m ? (m.before * 100).toFixed(1) : '38.3';
    const learnedPct = m ? (m.forced.learned.exact_match * 100).toFixed(1) : '65.7';
    const oraclePct = m ? (m.oracle_optional * 100).toFixed(1) : '69.0';
    const optMs = m ? Math.round(m.optional.learned.mean_extra_ms) : 365;

    const benchBars = renderHorizontalBars([
      { label: 'Random', value: 0.4702, color: '#7c8d94' },
      { label: 'Least confident', value: 0.5627, color: '#a78bfa' },
      { label: 'Loss × uncertainty', value: 0.6284, color: '#f59e0b' },
      { label: 'Largest loss', value: 0.6293, color: '#38bdf8' },
      { label: 'Learned selector', value: 0.6365, color: '#8ef4cf', highlight: true },
    ], { width: 320, rowH: 25, labelW: 112, decimals: 2 });

    this.root.innerHTML = `
      <div class="hero-overlay-grid">
        <!-- Left Lockup: Problem Statement & Question Switcher -->
        <div class="hud-col">
          <div class="hero-lockup">
            <div class="flex-between">
              <span class="eyebrow">Applied ML · Project 01</span>
              <span class="tag amber">23 DEC 2026</span>
            </div>
            <h1>HalfSecond</h1>
            <p class="hero-quote">
              A voice app can recover just <strong>500 ms</strong> of a broken sentence. Which part should it ask for — and when does another listen make things worse?
            </p>
            <div class="hero-tokens" aria-label="Canonical utterance">
              <span class="hero-token">Send</span>
              <span class="hero-token lost-boxes">fifteen</span>
              <span class="hero-token">boxes</span>
              <span class="hero-token">to</span>
              <span class="hero-token">gate</span>
              <span class="hero-token lost-gate">sixty</span>
            </div>
            <div class="flex-between">
              <div class="seg-group" role="group" aria-label="Active downstream question">
                <button type="button" class="seg-btn active" data-qfield="boxes">How many boxes?</button>
                <button type="button" class="seg-btn amber" data-qfield="gate">Which gate?</button>
              </div>
              <div class="flex-row" style="gap:4px;">
                <button type="button" class="btn-sm btn-ghost" id="hero-play-orig" title="Play synthetic clean reference cadence">▶ Clean</button>
                <button type="button" class="btn-sm btn-amber" id="hero-play-audio" title="Play synthetic degraded cadence with burst loss">▶ Damaged</button>
              </div>
            </div>
            <div id="hero-query-callout" class="callout-bar">
              <strong>How many boxes?</strong> Request the 500 ms source window spanning <em>“fifteen”</em> (0.48–1.12 s). Leaves <em>“sixty”</em> untouched.
            </div>
            <div class="flex-row">
              <button type="button" class="btn-primary" data-jump="replay">Open 3D Replay Lab →</button>
              <button type="button" class="btn-amber" data-jump="dispatch">Live Dispatch Demo</button>
            </div>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">The Business Problem</span>
              <span class="tag cyan">Ref [6–8]</span>
            </div>
            <p class="tiny secondary">
              An order fails completely if <em>one</em> structured value is wrong, even when transcript WER looks great.
              <strong>VoiceCodeBench</strong> tests 1,482 structured values in 300 segments; <strong>Zhou et al.</strong> found 44% mean error rate across 15 models on street names; <strong>AssemblyAI</strong> documents entity error concentration.
            </p>
            <p class="tiny muted">
              Evidence boundary: those benchmarks motivate structured-field errors — none measures replay gain.
            </p>
          </div>
        </div>

        <!-- Center Stage Spacer letting the 3D WebGL2 waveform + 500ms lens breathe -->
        <div class="hud-stage-spacer">
          <div></div>
          <div class="float-bottom">
            <div class="hero-bottom-strip">
              <div class="glass-card" style="flex:1;min-width:210px;padding:10px 12px;">
                <span class="kpi-label">Research Question</span>
                <p class="tiny secondary">
                  Can a small model learn the <strong>signed gain</strong> (+1 repair, 0 unchanged, −1 harm) of recovering each 500 ms window for a specific downstream question?
                </p>
              </div>
              <div class="glass-card amber" style="width:240px;padding:10px 12px;">
                <span class="kpi-label amber">Key Shortcut To Remove</span>
                <p class="tiny" style="color:#fef3c7;">
                  Starter fixes field order &amp; digit boundaries. Natural speech must randomize order &amp; hide boundaries.
                </p>
              </div>
            </div>
          </div>
        </div>

        <!-- Right Column: Headline Simulated Snapshot & Role Quick-Links -->
        <div class="hud-col">
          <div class="glass-card accent">
            <div class="card-header">
              <span class="card-title">Seed 42 Snapshot</span>
              <span class="tag amber">SIMULATED</span>
            </div>
            <div class="grid-2">
              <div class="kpi-tile">
                <span class="kpi-label">No Replay</span>
                <span class="kpi-val">${beforePct}%</span>
                <span class="kpi-sub">1,200 questions</span>
              </div>
              <div class="kpi-tile">
                <span class="kpi-label">Learned (1×500ms)</span>
                <span class="kpi-val accent">${learnedPct}%</span>
                <span class="kpi-sub">338 fixed · 9 harmed</span>
              </div>
              <div class="kpi-tile">
                <span class="kpi-label">Oracle Ceiling</span>
                <span class="kpi-val">${oraclePct}%</span>
                <span class="kpi-sub">With skip allowed</span>
              </div>
              <div class="kpi-tile">
                <span class="kpi-label">Optional Avg</span>
                <span class="kpi-val cyan">${optMs} ms</span>
                <span class="kpi-sub">73.1% replay rate</span>
              </div>
            </div>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">10-Seed Synthetic Check</span>
              <span class="tag">42–51</span>
            </div>
            <div class="chart-box">${benchBars}</div>
            <p class="tiny amber">
              Margin over best average rule is <strong>+0.72 pp</strong> on synthetic scores (63.65% vs 62.93%). Keep toy numbers off your résumé until real held-out speaker validation passes.
            </p>
          </div>

          <div class="glass-card">
            <span class="card-title">Inspect By Audience</span>
            <div class="grid-2">
              <button type="button" class="btn-sm btn-ghost" data-jump="replay" style="text-align:left;">
                <strong class="accent">ML Interview</strong><br /><span class="tiny muted">Harm cases &amp; CI</span>
              </button>
              <button type="button" class="btn-sm btn-ghost" data-jump="dispatch" style="text-align:left;">
                <strong class="cyan">SWE Interview</strong><br /><span class="tiny muted">Buffer &amp; timeouts</span>
              </button>
              <button type="button" class="btn-sm btn-ghost" data-jump="architecture" style="text-align:left;">
                <strong class="violet">Model Lab</strong><br /><span class="tiny muted">PyTorch attention</span>
              </button>
              <button type="button" class="btn-sm btn-ghost" data-jump="roadmap" style="text-align:left;">
                <strong class="amber">8-Wk Plan</strong><br /><span class="tiny muted">Compute &amp; splits</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    `;

    this.root.querySelectorAll('[data-qfield]').forEach((btn) => {
      btn.addEventListener('click', () => this.setField(btn.dataset.qfield));
    });
    this.root.querySelectorAll('[data-jump]').forEach((btn) => {
      btn.addEventListener('click', () => {
        audioEngine.playTone('switch');
        this.ctx.switchView(btn.dataset.jump);
      });
    });
    this.root.querySelector('#hero-play-orig')?.addEventListener('click', () => {
      if (store.get().backendLive) {
        audioEngine.playUrl(api.getDemoWavUrl('demo-dispatch-01', 'original'));
        showToast('Playing synthetic clean cadence (not human speech) — watch the 3D playhead.', 'info', 2800);
      } else {
        audioEngine.playTone('repair');
        showToast('Start FastAPI backend for full WAV audio synthesis preview.', 'warn', 2600);
      }
    });
    this.root.querySelector('#hero-play-audio')?.addEventListener('click', () => {
      if (store.get().backendLive) {
        audioEngine.playUrl(api.getDemoWavUrl('demo-dispatch-01', 'degraded'));
        showToast('Playing synthetic degraded cadence with burst loss (not human speech).', 'info', 2800);
      } else {
        audioEngine.playTone('repair');
        showToast('Start FastAPI backend for full WAV audio synthesis preview.', 'warn', 2600);
      }
    });
    this.syncQueryUi();
  }
}
