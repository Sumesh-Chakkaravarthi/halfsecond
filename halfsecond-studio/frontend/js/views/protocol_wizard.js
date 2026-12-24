/**
 * HalfSecond Studio — Speaker Consent & Balanced Script Deck Generator Drawer
 * Directly implements Blueprint page 5:
 *   - 40 anonymous speaker IDs assigned to 24 train / 6 dev / 10 sealed test
 *   - Separate consent checkboxes (participation, training, public redistribution)
 *   - Balanced script families (varied word order, fillers, corrections, minimal pairs)
 *   - Exports pilot.csv manifest compatible with HalfSecond/probe.py
 */

import { showToast } from '../core/store.js';

const SCRIPT_FAMILIES = [
  { family: 'standard_order', splitHint: 'train', template: 'Send {B} boxes to gate {G}.' },
  { family: 'standard_polite', splitHint: 'train', template: 'Could you move {B} boxes over to gate {G}, please?' },
  { family: 'reversed_order', splitHint: 'dev', template: 'Gate {G} needs {B} boxes right away.' },
  { family: 'reversed_filler', splitHint: 'dev', template: 'At gate {G}, ah, bring {B} boxes.' },
  { family: 'split_unseen', splitHint: 'test', template: 'For gate {G} dispatch, prepare {B} boxes total.' },
  { family: 'correction_pair', splitHint: 'test', template: 'Send {B} boxes — sorry, to gate {G}.' },
];

const NUMBER_PAIRS = [
  [13, 30], [14, 40], [15, 50], [16, 60], [17, 70],
  [18, 80], [19, 90], [22, 57], [38, 91], [45, 54],
];

export class ProtocolStudioDrawer {
  constructor() {
    this.speakers = Array.from({ length: 40 }, (_, i) => ({
      id: `SPK_${String(i + 1).padStart(2, '0')}`,
      role: i < 24 ? 'train' : i < 30 ? 'dev' : 'test',
      participation: i < 6,
      training: i < 6,
      redistribution: i < 4,
    }));
    this.backdrop = null;
    this._buildShell();
  }

  _buildShell() {
    const el = document.createElement('div');
    el.className = 'modal-backdrop';
    el.id = 'proto-backdrop';
    el.hidden = true;
    el.innerHTML = `
      <div class="cmdk-dialog" role="dialog" aria-modal="true" aria-label="Consent and script deck studio" style="width:min(900px,95vw);max-height:86vh;display:flex;flex-direction:column;">
        <div class="flex-between" style="padding:14px 18px;border-bottom:1px solid var(--border-subtle);">
          <div>
            <span class="eyebrow">Week 2 · Data Governance &amp; Privacy</span>
            <h2>40-Speaker Consent Ledger &amp; probe.py Manifest Generator</h2>
          </div>
          <div class="flex-row">
            <button type="button" class="btn-sm btn-primary" id="pr-export-csv">Export pilot.csv</button>
            <button type="button" class="btn-sm btn-ghost" id="pr-close">Close ESC</button>
          </div>
        </div>
        <div id="pr-body" style="padding:16px 18px;overflow-y:auto;display:flex;flex-direction:column;gap:14px;"></div>
      </div>
    `;
    document.body.appendChild(el);
    this.backdrop = el;
    el.addEventListener('click', (e) => { if (e.target === el) this.close(); });
    el.querySelector('#pr-close')?.addEventListener('click', () => this.close());
    el.querySelector('#pr-export-csv')?.addEventListener('click', () => this._exportManifestCsv());
  }

  open() {
    this.backdrop.hidden = false;
    this.render();
  }

  close() {
    this.backdrop.hidden = true;
  }

  _exportManifestCsv() {
    const header = 'id,file,boxes,gate,loss_ms,speaker_id,split,family';
    const rows = [header];
    SCRIPT_FAMILIES.forEach((fam, fi) => {
      const [b, g] = NUMBER_PAIRS[fi % NUMBER_PAIRS.length];
      rows.push(`sample-${fi + 1},spk_${fi + 1}_${fam.family}.wav,${b},${g},450-650|2050-2250,SPK_${String(fi + 1).padStart(2, '0')},${fam.splitHint},${fam.family}`);
    });
    const blob = new Blob([rows.join('\n') + '\n'], { type: 'text/csv;charset=utf-8' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'halfsecond_pilot_manifest.csv';
    a.click();
    showToast('Exported probe.py-compatible pilot manifest CSV.', 'info', 2500);
  }

  render() {
    const body = this.backdrop.querySelector('#pr-body');
    const nPart = this.speakers.filter((s) => s.participation).length;
    const nTrain = this.speakers.filter((s) => s.training).length;
    const nRedist = this.speakers.filter((s) => s.redistribution).length;

    const rowsHtml = this.speakers.map((s, i) => `
      <tr>
        <td class="mono">${s.id}</td>
        <td><span class="tag ${s.role === 'test' ? 'mint' : s.role === 'dev' ? 'amber' : 'cyan'}">${s.role.toUpperCase()}</span></td>
        <td style="text-align:center;"><input type="checkbox" data-sp="${i}" data-flag="participation" ${s.participation ? 'checked' : ''} /></td>
        <td style="text-align:center;"><input type="checkbox" data-sp="${i}" data-flag="training" ${s.training ? 'checked' : ''} /></td>
        <td style="text-align:center;"><input type="checkbox" data-sp="${i}" data-flag="redistribution" ${s.redistribution ? 'checked' : ''} /></td>
      </tr>
    `).join('');

    const deckHtml = SCRIPT_FAMILIES.map((fam, i) => {
      const [b, g] = NUMBER_PAIRS[i % NUMBER_PAIRS.length];
      return `
        <div class="ref-card">
          <div class="flex-between"><span class="mono tiny cyan">${fam.family}</span><span class="tag ${fam.splitHint === 'test' ? 'mint' : fam.splitHint === 'dev' ? 'amber' : ''}">${fam.splitHint}</span></div>
          <p class="tiny secondary">“${fam.template.replace('{B}', String(b)).replace('{G}', String(g))}”</p>
        </div>
      `;
    }).join('');

    body.innerHTML = `
      <div class="callout-bar amber tiny">
        <strong>Privacy Invariant:</strong> Fictional codes only. Separate consent for participation, training, and public redistribution. Keep identity key and raw audio outside Git.
      </div>
      <div class="grid-3">
        <div class="kpi-tile"><span class="kpi-label">Participation</span><span class="kpi-val">${nPart}/40</span></div>
        <div class="kpi-tile"><span class="kpi-label">Training OK</span><span class="kpi-val cyan">${nTrain}/40</span></div>
        <div class="kpi-tile"><span class="kpi-label">Public Redist OK</span><span class="kpi-val accent">${nRedist}/40</span></div>
      </div>
      <div class="glass-card">
        <span class="card-title">Balanced Phrasing Families (Disjoint Across Splits)</span>
        <div class="grid-3">${deckHtml}</div>
      </div>
      <div class="glass-card" style="max-height:280px;overflow-y:auto;">
        <table>
          <thead><tr><th>Anonymous ID</th><th>Split (24/6/10)</th><th style="text-align:center;">Participate</th><th style="text-align:center;">Train</th><th style="text-align:center;">Redistribute</th></tr></thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>
    `;

    body.querySelectorAll('[data-sp]').forEach((cb) => {
      cb.addEventListener('change', () => {
        const sp = this.speakers[Number(cb.dataset.sp)];
        sp[cb.dataset.flag] = cb.checked;
        this.render();
      });
    });
  }
}
