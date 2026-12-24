/**
 * View 04 — Statistical Evaluation, Paired Speaker Bootstrap & Ablation Arena
 * Paired with Scene 4's 3D policy monolith city & 10-seed terrain ribbon.
 */

import { api } from '../core/api_client.js';
import {
  renderBootstrapHistogram,
  renderHorizontalBars,
  renderParetoCurve,
  renderSeedTrajectory,
  renderSpeakerForest,
} from '../core/charts.js';
import { showToast, store } from '../core/store.js';

export class EvaluationView {
  constructor(root, ctx) {
    this.root = root;
    this.ctx = ctx; // { evalScene }
    this.mode = 'forced';
    this.bootstrap = null;
    this.ablation = null;
    this.pareto = null;
    this.policyA = 'learned';
    this.policyB = 'loss_x_uncertainty';
    this.cost = 0.025;
    this.bootSeed = 42;
    this.lastResampleAt = '';
    this._mounted = false;
  }

  async ensureLoaded() {
    if (!this._mounted) {
      this._mounted = true;
      await this.refreshStats();
    } else {
      this.ctx.evalScene.setData(store.get().metrics, store.get().seeds, this.mode);
    }
  }

  async refreshStats(bumpSeed = false) {
    if (bumpSeed) this.bootSeed += 1;
    this.ctx.evalScene.setData(store.get().metrics, store.get().seeds, this.mode);
    const [boot, pareto] = await Promise.all([
      api.runBootstrap({
        policy_a: this.policyA,
        policy_b: this.policyB,
        mode: this.mode,
        resamples: 2000,
        alpha: 0.05,
        num_pseudo_speakers: 10,
        seed: this.bootSeed,
      }),
      api.getPareto(this.cost),
    ]);
    this.bootstrap = boot;
    this.pareto = pareto;
    this.lastResampleAt = `seed ${this.bootSeed} · ${new Date().toLocaleTimeString([], { hour12: false })}`;
    this.render();
    if (bumpSeed) {
      const card = this.root.querySelector('#ev-boot-card');
      card?.classList.remove('flash-update');
      void card?.offsetWidth;
      card?.classList.add('flash-update');
      showToast(`Bootstrap resampled (2,000 draws, seed ${this.bootSeed}): Δ ${boot.mean_diff_pp >= 0 ? '+' : ''}${boot.mean_diff_pp.toFixed(2)} pp`, 'info', 2400);
    }
  }

  render() {
    const m = store.get().metrics;
    const seeds = store.get().seeds;
    if (!m) return;

    const boot = this.bootstrap;
    const seedSvg = seeds ? renderSeedTrajectory(seeds.seeds) : '';
    const histSvg = boot ? renderBootstrapHistogram(boot) : '';
    const forestSvg = boot?.speakers?.length ? renderSpeakerForest(boot.speakers) : '';
    const paretoSvg = this.pareto ? renderParetoCurve(this.pareto) : '';

    const abRows = this.ablation?.rows?.map((r) => `
      <tr class="${r.id === 'full_learned' ? 'row-highlight' : r.delta_vs_full_pp < -1.5 ? 'row-danger' : ''}">
        <td>${r.label}</td>
        <td class="mono">${(r.forced_exact_match * 100).toFixed(2)}%</td>
        <td class="mono ${r.delta_vs_full_pp < 0 ? 'coral' : 'accent'}">${r.delta_vs_full_pp >= 0 ? '+' : ''}${r.delta_vs_full_pp.toFixed(2)} pp</td>
        <td class="mono coral">−${r.broken}</td>
      </tr>
    `).join('') || '';

    const polItems = ['random', 'least_confident', 'uncertain_damaged', 'largest_loss', 'loss_x_uncertainty', 'learned'].map((k) => ({
      label: m.policy_labels[k] || k,
      value: m[this.mode][k].exact_match,
      color: m.policy_colors[k],
      highlight: k === 'learned',
    }));

    this.root.innerHTML = `
      <div class="hud-split-left-wide">
        <!-- Left Column: Bootstrap & Résumé Claim Guard -->
        <div class="hud-col">
          <div class="glass-card accent" id="ev-boot-card">
            <div class="card-header">
              <span class="card-title">2,000 Paired Bootstrap</span>
              <span class="tag amber">PSEUDO-SPK</span>
            </div>
            <div class="tiny mono muted">${this.lastResampleAt || 'seed 42 · ready'} · sign-flip exact p</div>
            <div class="grid-2">
              <label class="tiny muted">Policy A
                <select id="ev-pola" style="width:100%;">
                  <option value="learned" ${this.policyA === 'learned' ? 'selected' : ''}>Learned selector</option>
                  <option value="largest_loss" ${this.policyA === 'largest_loss' ? 'selected' : ''}>Largest loss</option>
                </select>
              </label>
              <label class="tiny muted">vs Baseline B
                <select id="ev-polb" style="width:100%;">
                  <option value="loss_x_uncertainty" ${this.policyB === 'loss_x_uncertainty' ? 'selected' : ''}>Loss × uncertainty</option>
                  <option value="largest_loss" ${this.policyB === 'largest_loss' ? 'selected' : ''}>Largest loss</option>
                  <option value="least_confident" ${this.policyB === 'least_confident' ? 'selected' : ''}>Least confident</option>
                </select>
              </label>
            </div>
            <div class="flex-between">
              <div class="seg-group">
                <button type="button" class="seg-btn ${this.mode === 'forced' ? 'active' : ''}" data-evmode="forced">Mandatory 1×500ms</button>
                <button type="button" class="seg-btn amber ${this.mode === 'optional' ? 'active' : ''}" data-evmode="optional">Optional (skip)</button>
              </div>
              <button type="button" class="btn-sm btn-primary" id="ev-run-boot">Resample</button>
            </div>
            ${boot ? `
              <div class="grid-3">
                <div class="kpi-tile"><span class="kpi-label">Mean Δ</span><span class="kpi-val ${boot.mean_diff_pp >= 0 ? 'accent' : 'coral'}">${boot.mean_diff_pp >= 0 ? '+' : ''}${boot.mean_diff_pp.toFixed(2)}</span><span class="kpi-sub">pp</span></div>
                <div class="kpi-tile"><span class="kpi-label">95% CI</span><span class="kpi-val" style="font-size:13px;">[${boot.ci_low_pp.toFixed(2)}, ${boot.ci_high_pp.toFixed(2)}]</span><span class="kpi-sub">p=${boot.p_value_two_sided}</span></div>
                <div class="kpi-tile"><span class="kpi-label">Harm Δ</span><span class="kpi-val ${boot.harm_diff_per_1000 <= 0 ? 'accent' : 'amber'}">${boot.harm_diff_per_1000 >= 0 ? '+' : ''}${boot.harm_diff_per_1000.toFixed(1)}</span><span class="kpi-sub">/1k Q</span></div>
              </div>
              <div class="chart-box">${histSvg}</div>
              <div class="callout-bar ${boot.crosses_zero ? 'amber' : boot.meets_2pp_goal ? '' : 'cyan'}">
                <strong>${boot.claim_verdict}</strong><br />
                <span class="tiny">${boot.claim_template}</span>
              </div>
            ` : ''}
          </div>

          ${forestSvg ? `
            <div class="glass-card">
              <span class="card-title">Per-Speaker Paired Differences (n=10)</span>
              <div class="chart-box">${forestSvg}</div>
            </div>
          ` : ''}
        </div>

        <!-- Center Spacer showcasing Scene 4's 3D policy monolith city & seed ribbon -->
        <div class="hud-stage-spacer">
          <div class="float-top" style="align-self:center;">
            <span class="tag mint">Proposed Success Rule: ≥ +2.0 pp vs strongest baseline · 95% CI &gt; 0 · No rise in −1 harms</span>
          </div>
          <div></div>
        </div>

        <!-- Right Column: Multi-Seed Consistency, Pareto Curve & Ablations -->
        <div class="hud-col">
          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">10-Seed Consistency</span>
              <span class="tag mint">${seeds ? `${seeds.positive_vs_loss_x_unc}/${seeds.total_seeds} WINS` : ''}</span>
            </div>
            <div class="chart-box">${seedSvg}</div>
            <p class="tiny muted">${seeds?.interpretation || ''}</p>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Threshold Pareto (Acc vs ms)</span>
              <span class="mono tiny cyan">λ=${this.cost}</span>
            </div>
            <div class="chart-box">${paretoSvg}</div>
            <div class="chart-box">${renderHorizontalBars(polItems, { width: 340, rowH: 22, labelW: 152 })}</div>
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Controlled Ablations</span>
              <button type="button" class="btn-sm btn-amber" id="ev-run-abl">${this.ablation ? 'Re-run' : 'Run 7 Ablations'}</button>
            </div>
            ${this.ablation ? `
              <table>
                <thead><tr><th>Variant</th><th>Exact</th><th>Δ Full</th><th>Harm</th></tr></thead>
                <tbody>${abRows}</tbody>
              </table>
              <p class="tiny muted">Elapsed ${this.ablation.elapsed_ms} ms (${this.ablation.backend_engine}).</p>
            ` : '<p class="tiny muted">Click to measure −query, −loss mask, −context, −acoustics, shuffled questions, and localization-only baselines.</p>'}
          </div>
        </div>
      </div>
    `;

    this.root.querySelector('#ev-pola')?.addEventListener('change', (e) => { this.policyA = e.target.value; });
    this.root.querySelector('#ev-polb')?.addEventListener('change', (e) => { this.policyB = e.target.value; });
    this.root.querySelectorAll('[data-evmode]').forEach((b) => {
      b.addEventListener('click', () => { this.mode = b.dataset.evmode; this.refreshStats(); });
    });
    this.root.querySelector('#ev-run-boot')?.addEventListener('click', () => this.refreshStats(true));
    this.root.querySelector('#ev-run-abl')?.addEventListener('click', async (ev) => {
      if (!store.get().backendLive) { showToast('Start FastAPI backend to execute controlled ablations.', 'warn'); return; }
      const btn = ev.currentTarget;
      btn.disabled = true;
      btn.textContent = 'Running…';
      try {
        this.ablation = await api.getAblation(m.seed, 220, this.cost);
        showToast(`7 ablations completed in ${this.ablation.elapsed_ms} ms.`, 'info');
        this.render();
      } catch (err) {
        showToast(`Ablation failed: ${err.message}`, 'err');
      } finally {
        btn.disabled = false;
      }
    });
  }
}
