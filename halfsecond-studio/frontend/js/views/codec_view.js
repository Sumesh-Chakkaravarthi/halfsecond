/**
 * View 08 — Codec PLC Chamber, FSDD 6-Fold Rotation, Whisper Transfer & Bilingual Lab
 * Paired directly with Scene 7's 4-ribbon Gilbert–Elliott acoustic chamber.
 */

import { api } from '../core/api_client.js';
import {
  renderFlipMatrixHeatmap,
  renderFsddRotationMatrix,
  renderMarkovStateRibbon,
  renderWaveformOverlay,
} from '../core/advanced_charts.js';
import { exportDataCardDoc, exportLatexTable, exportProtocolDoc } from '../core/exporters.js';
import { showToast, store } from '../core/store.js';

export class CodecView {
  constructor(root, ctx) {
    this.root = root;
    this.ctx = ctx; // { codecScene }
    this.bundle = null;
    this.transfer = null;
    this.fsddDry = null;
    this.bilingualRes = null;
    this.wavQa = null;
    this.pg2b = 0.08;
    this.pb2g = 0.28;
    this.spliceStartMs = 500;
    this.delayMs = 0;
    this.snrDb = 40;
    this.bilingualText = 'Padhinanju boxes gate arubadhu ku anuppu';
    this._mounted = false;
  }

  async ensureLoaded() {
    if (!this._mounted) {
      this._mounted = true;
      await this.refreshCodec();
    }
    if (this.bundle) {
      this.ctx.codecScene?.setBundle(this.bundle, this.spliceStartMs, 500);
    }
  }

  async refreshCodec() {
    if (!store.get().backendLive) {
      this.render();
      return;
    }
    const resp = await fetch(
      `${window.location.origin}/api/codec/compare?p_g2b=${this.pg2b}&p_b2g=${this.pb2g}&splice_start_ms=${this.spliceStartMs}&delay_ms=${this.delayMs}&snr_db=${this.snrDb}`,
    );
    if (resp.ok) {
      this.bundle = await resp.json();
      this.ctx.codecScene?.setBundle(this.bundle, this.spliceStartMs, 500);
    }
    this.render();
  }

  render() {
    const b = this.bundle;
    const markovSvg = b ? renderMarkovStateRibbon(b.markov_states) : '';
    const overlaySvg = b
      ? renderWaveformOverlay(
          b.envelopes.original,
          b.envelopes.spliced,
          b.loss_mask_bins,
          this.spliceStartMs / Math.max(1, b.duration_ms),
          500 / Math.max(1, b.duration_ms),
        )
      : '';
    const fsddSvg = renderFsddRotationMatrix(this.fsddDry?.folds || []);
    const flipSvg = this.transfer ? renderFlipMatrixHeatmap(this.transfer.flip_matrix, this.transfer.flip_matrix_labels) : '';

    const transferRows = (this.transfer?.comparison || []).map((row) => `
      <tr>
        <td>${row.regime}</td>
        <td class="mono">${(row.exact_match * 100).toFixed(2)}%</td>
        <td class="mono accent">+${row.fixed}</td>
        <td class="mono coral">−${row.broken}</td>
      </tr>
    `).join('');

    this.root.innerHTML = `
      <div class="hud-split-left-wide">
        <!-- Left Column: Gilbert-Elliott Markov Loss, PLC & Codec Delay Drift -->
        <div class="hud-col">
          <div class="glass-card accent">
            <div class="card-header">
              <span class="card-title">Gilbert–Elliott Loss &amp; PLC Chamber</span>
              <span class="tag amber">SYNTHETIC</span>
            </div>
            <div class="grid-2">
              <div class="control-row">
                <div class="control-label"><span>P(G→B) burst start</span><span class="mono amber">${this.pg2b.toFixed(2)}</span></div>
                <input type="range" id="cd-pg2b" min="0.02" max="0.30" step="0.01" value="${this.pg2b}" />
              </div>
              <div class="control-row">
                <div class="control-label"><span>P(B→G) recover</span><span class="mono accent">${this.pb2g.toFixed(2)}</span></div>
                <input type="range" id="cd-pb2g" min="0.10" max="0.80" step="0.02" value="${this.pb2g}" />
              </div>
            </div>
            <div class="grid-2">
              <div class="control-row">
                <div class="control-label"><span>Splice Window Start</span><span class="mono cyan">${this.spliceStartMs} ms</span></div>
                <input type="range" id="cd-spl" min="0" max="2800" step="100" value="${this.spliceStartMs}" />
              </div>
              <div class="control-row">
                <div class="control-label"><span>Uncomp. Delay Drift</span><span class="mono ${Math.abs(this.delayMs) > 4 ? 'coral' : 'accent'}">${this.delayMs.toFixed(1)} ms</span></div>
                <input type="range" id="cd-del" min="-20" max="20" step="0.5" value="${this.delayMs}" />
              </div>
            </div>
            <div class="control-row">
              <div class="control-label"><span>Channel SNR</span><span class="mono">${this.snrDb} dB</span></div>
              <input type="range" id="cd-snr" min="5" max="60" step="5" value="${this.snrDb}" />
            </div>
            ${b ? `
              <div class="grid-4">
                <div class="kpi-tile"><span class="kpi-label">Loss</span><span class="kpi-val amber" style="font-size:14px;">${(b.loss_rate * 100).toFixed(1)}%</span></div>
                <div class="kpi-tile"><span class="kpi-label">Zero SNR</span><span class="kpi-val" style="font-size:14px;">${b.metrics.zero_snr_db}</span></div>
                <div class="kpi-tile"><span class="kpi-label">OLA PLC</span><span class="kpi-val violet" style="font-size:14px;">${b.metrics.ola_decay_snr_db}</span></div>
                <div class="kpi-tile"><span class="kpi-label">Splice</span><span class="kpi-val accent" style="font-size:14px;">${b.metrics.spliced_snr_db}</span></div>
              </div>
              <div class="chart-box">${markovSvg}</div>
              <div class="chart-box">${overlaySvg}</div>
              <p class="tiny muted">Uncompensated delay penalty: <strong class="${b.metrics.delay_penalty_db > 0.5 ? 'coral' : 'accent'}">${Math.abs(b.metrics.delay_penalty_db) < 0.05 ? '0.0 dB' : `−${b.metrics.delay_penalty_db.toFixed(2)} dB`}</strong>. Opus lookahead delay (~6.5 ms) must be aligned before re-decoding.</p>
            ` : '<p class="tiny muted">Start FastAPI to compute live Gilbert–Elliott + PLC metrics.</p>'}
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Real WAV QA &amp; Log-Mel Check</span>
              <span class="tag cyan">LOCAL ONLY</span>
            </div>
            <div class="flex-row">
              <input type="file" id="cd-wav-file" accept=".wav,audio/wav" style="display:none;" />
              <button type="button" class="btn-sm btn-primary" id="cd-wav-pick">Upload .WAV</button>
              <button type="button" class="btn-sm btn-ghost" id="cd-wav-demo">Audit Preset</button>
            </div>
            ${this.wavQa ? (() => {
              const q = this.wavQa.qa;
              const mel = this.wavQa.mel_preview || [];
              const rows = mel.length;
              const cols = rows ? mel[0].length : 0;
              let rects = '';
              for (let r = 0; r < rows; r++) {
                for (let c = 0; c < cols; c++) {
                  const v = mel[rows - 1 - r][c];
                  rects += `<rect x="${c * 6}" y="${r * 3}" width="6" height="3" fill="rgba(142,244,207,${(0.08 + v * 0.92).toFixed(2)})" />`;
                }
              }
              return `
                <div class="grid-3">
                  <div class="kpi-tile"><span class="kpi-label">Dur</span><span class="kpi-val" style="font-size:12px;white-space:nowrap;">${(q.duration_ms / 1000).toFixed(1)} s</span></div>
                  <div class="kpi-tile"><span class="kpi-label">RMS</span><span class="kpi-val cyan" style="font-size:12px;white-space:nowrap;">${q.mean_rms_dbfs.toFixed(1)} dB</span></div>
                  <div class="kpi-tile"><span class="kpi-label">QA</span><span class="kpi-val ${q.passed ? 'accent' : 'amber'}" style="font-size:12px;white-space:nowrap;">${q.passed ? 'PASS' : 'WARN'}</span></div>
                </div>
                <div class="chart-box" style="padding:4px;"><svg viewBox="0 0 ${Math.max(6, cols * 6)} ${Math.max(3, rows * 3)}" style="height:64px;width:100%;">${rects}</svg></div>
                <p class="tiny muted">${this.wavQa.source} · ${q.sample_rate_hz} Hz · speech ${(q.speech_ratio * 100).toFixed(0)}% · clip ${(q.clipped_fraction * 100).toFixed(2)}% · ~${q.estimated_syllable_rate_hz} syl/s</p>
                ${q.warnings?.length ? `<p class="tiny amber">${q.warnings.join(' ')}</p>` : ''}
              `;
            })() : '<p class="tiny muted">Inspect any 16 kHz mono PCM16 .wav strictly in localhost memory (RMS dBFS, clipping, DC offset, VAD, syllable rate, log-Mel).</p>'}
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Reproducible Exports</span>
              <span class="tag mint">AUDIT</span>
            </div>
            <div class="flex-row">
              <button type="button" class="btn-sm btn-ghost" id="exp-tex">LaTeX</button>
              <button type="button" class="btn-sm btn-ghost" id="exp-proto">Protocol</button>
              <button type="button" class="btn-sm btn-ghost" id="exp-data">Data Card</button>
              <button type="button" class="btn-sm btn-ghost" id="exp-mc">Model Card</button>
            </div>
          </div>
        </div>

        <!-- Center Stage Spacer showcasing Scene 7's 4-ribbon 3D codec chamber -->
        <div class="hud-stage-spacer">
          <div class="float-top" style="align-self:center;">
            <span class="tag cyan">Back→Front: Original · Zero Burst · OLA PLC Proxy · 500 ms Aligned Splice</span>
          </div>
          <div></div>
        </div>

        <!-- Right Column: FSDD 6-Fold Dry-Run, Whisper Transfer & Tamil-English Parser -->
        <div class="hud-col">
          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">FSDD 6-Fold Rotation (2/2/1/1)</span>
              <button type="button" class="btn-sm btn-primary" id="cd-fsdd-btn">${this.fsddDry ? 'Re-run' : 'Dry Run'}</button>
            </div>
            <div class="chart-box">${fsddSvg}</div>
            ${this.fsddDry ? `<p class="tiny mono accent">Unweighted mean: No replay ${(this.fsddDry.unweighted_speaker_means.before * 100).toFixed(1)}% → Learned ${(this.fsddDry.unweighted_speaker_means.learned * 100).toFixed(1)}% (synthetic non-speech fixture).</p>` : '<p class="tiny muted">Speaker-disjoint rotation matrix ensuring every speaker serves as test exactly once.</p>'}
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Wav2Vec2 → Whisper Transfer</span>
              <button type="button" class="btn-sm btn-amber" id="cd-xfer-btn">${this.transfer ? 'Re-run' : 'Simulate'}</button>
            </div>
            ${this.transfer ? `
              <table>
                <thead><tr><th>Regime</th><th>Exact</th><th>Fix</th><th>Harm</th></tr></thead>
                <tbody>${transferRows}</tbody>
              </table>
              <div class="chart-box">${flipSvg}</div>
              <p class="tiny muted">Label agree: ${(this.transfer.label_agreement_rate * 100).toFixed(1)}% · Spearman ρ = ${this.transfer.score_spearman_rho} · Refit gap: ${this.transfer.transfer_gap_pp >= 0 ? '+' : ''}${this.transfer.transfer_gap_pp} pp.</p>
            ` : '<p class="tiny muted">Week 7 protocol: distinguish zero-shot transfer from Whisper-refitted policy (Ref [17]).</p>'}
          </div>

          <div class="glass-card">
            <div class="card-header">
              <span class="card-title">Tamil–English Parser</span>
              <span class="tag violet">ISOLATED</span>
            </div>
            <div class="flex-row">
              <input type="text" id="cd-ta-in" value="${this.bilingualText}" style="flex:1;" aria-label="Bilingual dispatch phrase" />
              <button type="button" class="btn-sm" id="cd-ta-btn">Parse</button>
            </div>
            ${this.bilingualRes ? `
              <div class="verdict-box mono tiny">
                <div>boxes = <strong class="accent">${this.bilingualRes.boxes ?? 'null'}</strong> · gate = <strong class="amber">${this.bilingualRes.gate ?? 'null'}</strong></div>
                <div class="muted">Tamil tokens: ${this.bilingualRes.tamil_tokens_detected.join(', ') || 'none'}</div>
              </div>
            ` : '<p class="tiny muted">Try: “Padhinanju boxes gate arubadhu ku anuppu” or “Fifteen petti vaasal irubadhu”.</p>'}
          </div>
        </div>
      </div>
    `;

    const bindSlider = (id, setter) => {
      this.root.querySelector(id)?.addEventListener('change', (e) => {
        setter(Number(e.target.value));
        this.refreshCodec();
      });
    };
    bindSlider('#cd-pg2b', (v) => { this.pg2b = v; });
    bindSlider('#cd-pb2g', (v) => { this.pb2g = v; });
    bindSlider('#cd-spl', (v) => { this.spliceStartMs = v; });
    bindSlider('#cd-del', (v) => { this.delayMs = v; });
    bindSlider('#cd-snr', (v) => { this.snrDb = v; });

    this.root.querySelector('#exp-tex')?.addEventListener('click', () => {
      const m = store.get().metrics;
      if (m) { exportLatexTable(m, 'forced'); showToast('Downloaded LaTeX table snippet.', 'info', 2200); }
    });
    this.root.querySelector('#exp-proto')?.addEventListener('click', () => {
      const m = store.get().metrics;
      if (m) { exportProtocolDoc(m); showToast('Downloaded HALFSECOND_PROTOCOL.md.', 'info', 2200); }
    });
    this.root.querySelector('#exp-data')?.addEventListener('click', () => {
      exportDataCardDoc();
      showToast('Downloaded HALFSECOND_DATA_CARD.md.', 'info', 2200);
    });
    this.root.querySelector('#exp-mc')?.addEventListener('click', () => {
      window.open('/api/export/model-card', '_blank');
    });
    this.root.querySelector('#cd-wav-pick')?.addEventListener('click', () => {
      this.root.querySelector('#cd-wav-file')?.click();
    });
    this.root.querySelector('#cd-wav-demo')?.addEventListener('click', async () => {
      if (!store.get().backendLive) { showToast('Start FastAPI for audio QA.', 'warn'); return; }
      const resp = await fetch(`${window.location.origin}/api/audio/qa`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preset_id: 'demo-dispatch-01' }),
      });
      if (resp.ok) {
        this.wavQa = await resp.json();
        showToast('Completed acoustic QA & log-Mel preview.', 'info', 2000);
        this.render();
      }
    });
    this.root.querySelector('#cd-wav-file')?.addEventListener('change', async (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      if (!store.get().backendLive) { showToast('Start FastAPI for local WAV QA.', 'warn'); return; }
      if (file.size > 2 * 1024 * 1024) { showToast('WAV file must be <= 2 MiB.', 'warn'); return; }
      const buf = await file.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let bin = '';
      for (let i = 0; i < bytes.length; i += 0x8000) {
        bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      }
      const b64 = btoa(bin);
      const resp = await fetch(`${window.location.origin}/api/audio/qa`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ wav_base64: b64, filename: file.name }),
      });
      if (resp.ok) {
        this.wavQa = await resp.json();
        showToast(`Audited ${file.name} locally in memory.`, 'info', 2200);
        this.render();
      } else {
        showToast(`WAV QA failed: ${await resp.text()}`, 'err');
      }
    });

    this.root.querySelector('#cd-fsdd-btn')?.addEventListener('click', async (ev) => {
      if (!store.get().backendLive) { showToast('Start FastAPI to execute FSDD 6-fold dry run.', 'warn'); return; }
      const btn = ev.currentTarget;
      btn.disabled = true;
      btn.textContent = 'Running 6 folds…';
      try {
        const resp = await fetch(`${window.location.origin}/api/fsdd/dryrun?calls_per_speaker=30`, { method: 'POST' });
        this.fsddDry = await resp.json();
        showToast('6-fold speaker-disjoint dry run passed!', 'info');
        this.render();
      } finally {
        btn.disabled = false;
      }
    });

    this.root.querySelector('#cd-xfer-btn')?.addEventListener('click', async () => {
      if (!store.get().backendLive) { showToast('Start FastAPI to simulate Whisper transfer.', 'warn'); return; }
      const resp = await fetch(`${window.location.origin}/api/transfer/simulate?n_calls=320`);
      this.transfer = await resp.json();
      showToast('Computed Wav2Vec2 → Whisper flip matrix.', 'info');
      this.render();
    });

    this.root.querySelector('#cd-ta-btn')?.addEventListener('click', async () => {
      this.bilingualText = this.root.querySelector('#cd-ta-in').value;
      if (!store.get().backendLive) { showToast('Start FastAPI for Tamil–English parser.', 'warn'); return; }
      const resp = await fetch(`${window.location.origin}/api/bilingual/parse?transcript=${encodeURIComponent(this.bilingualText)}`);
      this.bilingualRes = await resp.json();
      this.render();
    });
  }
}
