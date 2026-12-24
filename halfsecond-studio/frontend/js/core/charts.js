/**
 * HalfSecond Studio — Crisp Pure-SVG Scientific Charting Engine (Zero Dependencies)
 *
 * Includes:
 *  - renderHorizontalBars      — Policy exact match & Blueprint comparisons
 *  - renderSeedTrajectory      — 10-seed consistency multi-line chart (seeds 42–51)
 *  - renderBootstrapHistogram  — 2,000-resample paired speaker CI histogram with zero line
 *  - renderSpeakerForest       — Per-speaker paired differences dot/bar plot
 *  - renderParetoCurve         — Threshold sweep exact match vs mean extra ms / replay rate
 *  - renderCalibrationDiagram  — ECE reliability curve vs ideal diagonal
 *  - renderAttentionHeatmap    — Interactive 2D Transformer head attention matrix
 *  - renderAblationChart       — Signed delta pp waterfall vs full model
 *  - renderByteStackBars       — RFC 7587 equal-codec payload + protocol byte bars
 *  - renderLatencyHistogram    — RTT p50 / p95 / p99 added wall-time distribution
 *  - renderTrainingCurves      — PyTorch AdamW loss & dev exact-match curves
 */

function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

export function renderHorizontalBars(items, opts = {}) {
  const w = opts.width || 360;
  const rowH = opts.rowH || 28;
  const h = Math.max(40, items.length * rowH + 16);
  const maxVal = opts.maxVal || Math.max(0.01, ...items.map((d) => d.value));
  const labelW = opts.labelW || 132;
  const barW = w - labelW - 58;

  const decimals = opts.decimals ?? 1;
  const rows = items.map((d, i) => {
    const y = 10 + i * rowH;
    const bw = Math.max(2, (Math.max(0, d.value) / maxVal) * barW);
    const valTxt = opts.fmt ? opts.fmt(d.value) : `${(d.value * 100).toFixed(decimals)}%`;
    return `
      <text x="${labelW - 8}" y="${y + 15}" text-anchor="end" font-size="11" fill="${d.highlight ? '#8ef4cf' : '#c4d7db'}" font-weight="${d.highlight ? 700 : 500}">${esc(d.label)}</text>
      <rect x="${labelW}" y="${y + 5}" width="${barW}" height="13" rx="4" fill="rgba(147,176,184,0.14)" />
      <rect x="${labelW}" y="${y + 5}" width="${bw.toFixed(1)}" height="13" rx="4" fill="${d.color || '#8ef4cf'}" opacity="${d.highlight ? 1 : 0.85}" />
      <text x="${labelW + barW + 8}" y="${y + 15}" font-family="ui-monospace,monospace" font-size="10.5" fill="#f2f5f3" font-weight="600">${esc(valTxt)}</text>
    `;
  }).join('');

  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(opts.ariaLabel || 'Bar chart')}">${rows}</svg>`;
}

export function renderSeedTrajectory(seeds = [], keys = ['learned', 'loss_x_uncertainty', 'largest_loss', 'least_confident']) {
  if (!seeds.length) return '<p class="muted tiny">No seed data loaded.</p>';
  const w = 380, h = 175, padL = 38, padR = 14, padT = 16, padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const colors = { learned: '#8ef4cf', loss_x_uncertainty: '#f59e0b', largest_loss: '#38bdf8', least_confident: '#a78bfa' };

  const allVals = seeds.flatMap((s) => keys.map((k) => s[k] * 100));
  const lo = Math.floor((Math.min(...allVals) - 2) / 2) * 2;
  const hi = Math.ceil((Math.max(...allVals) + 2) / 2) * 2;
  const xPos = (i) => padL + (i / Math.max(1, seeds.length - 1)) * plotW;
  const yPos = (v) => padT + plotH - ((v - lo) / Math.max(1, hi - lo)) * plotH;

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const v = lo + (i / 4) * (hi - lo);
    const y = yPos(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="rgba(147,176,184,0.14)" stroke-dasharray="3 3" />`;
    grid += `<text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">${v.toFixed(0)}%</text>`;
  }

  const lines = keys.map((k) => {
    const pts = seeds.map((s, i) => `${xPos(i).toFixed(1)},${yPos(s[k] * 100).toFixed(1)}`).join(' ');
    const dots = seeds.map((s, i) => `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(s[k] * 100).toFixed(1)}" r="${k === 'learned' ? 3 : 2.1}" fill="${colors[k]}" />`).join('');
    return `<polyline fill="none" stroke="${colors[k]}" stroke-width="${k === 'learned' ? 2.4 : 1.5}" points="${pts}" />${dots}`;
  }).join('');

  const xLabels = seeds.map((s, i) => `<text x="${xPos(i).toFixed(1)}" y="${h - 8}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">${s.seed}</text>`).join('');
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Multi-seed trajectory">${grid}${lines}${xLabels}</svg>`;
}

export function renderBootstrapHistogram(boot) {
  if (!boot || !boot.histogram_bins?.length) return '<p class="muted tiny">Run bootstrap to inspect 95% CI.</p>';
  const w = 380, h = 158, padL = 22, padR = 12, padT = 18, padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const bins = boot.histogram_bins;
  const counts = boot.histogram_counts;
  const lo = Math.min(bins[0], boot.ci_low_pp, -0.5);
  const hi = Math.max(bins[bins.length - 1], boot.ci_high_pp, 0.5);
  const maxC = Math.max(1, ...counts);
  const xPos = (v) => padL + ((v - lo) / Math.max(0.1, hi - lo)) * plotW;
  const bw = Math.max(3, (plotW / bins.length) - 2);

  const bars = bins.map((b, i) => {
    const bh = (counts[i] / maxC) * plotH;
    const inCi = b >= boot.ci_low_pp && b <= boot.ci_high_pp;
    const col = boot.crosses_zero ? (inCi ? '#f59e0b' : 'rgba(245,158,11,0.3)') : (inCi ? '#8ef4cf' : 'rgba(142,244,207,0.28)');
    return `<rect x="${(xPos(b) - bw * 0.5).toFixed(1)}" y="${(padT + plotH - bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${col}" />`;
  }).join('');

  const zx = xPos(0);
  const ciL = xPos(boot.ci_low_pp);
  const ciH = xPos(boot.ci_high_pp);
  return `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Paired speaker bootstrap distribution">
      ${bars}
      <line x1="${zx.toFixed(1)}" y1="${padT}" x2="${zx.toFixed(1)}" y2="${padT + plotH}" stroke="#ff5a67" stroke-width="1.6" stroke-dasharray="4 3" />
      <text x="${zx.toFixed(1)}" y="${padT - 5}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="9" fill="#ff5a67">0 pp</text>
      <line x1="${ciL.toFixed(1)}" y1="${padT + plotH + 4}" x2="${ciH.toFixed(1)}" y2="${padT + plotH + 4}" stroke="#f2f5f3" stroke-width="2.5" />
      <text x="${ciL.toFixed(1)}" y="${h - 4}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="9" fill="#c4d7db">${boot.ci_low_pp.toFixed(2)}</text>
      <text x="${ciH.toFixed(1)}" y="${h - 4}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="9" fill="#c4d7db">${boot.ci_high_pp.toFixed(2)}</text>
    </svg>`;
}

export function renderSpeakerForest(speakers = []) {
  if (!speakers.length) return '';
  const w = 360, rowH = 19, padL = 42, padR = 48;
  const h = speakers.length * rowH + 22;
  const maxAbs = Math.max(2.5, ...speakers.map((s) => Math.abs(s.diff_pp)));
  const zeroX = padL + (w - padL - padR) * 0.5;
  const scale = ((w - padL - padR) * 0.48) / maxAbs;

  const rows = speakers.map((s, i) => {
    const y = 12 + i * rowH;
    const x = zeroX + s.diff_pp * scale;
    const col = s.diff_pp >= 0 ? '#8ef4cf' : '#ff5a67';
    return `
      <text x="${padL - 6}" y="${y + 4}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9.5" fill="#c4d7db">${esc(s.speaker_id)}</text>
      <line x1="${zeroX}" y1="${y}" x2="${x.toFixed(1)}" y2="${y}" stroke="${col}" stroke-width="3" stroke-linecap="round" />
      <circle cx="${x.toFixed(1)}" cy="${y}" r="3.2" fill="${col}" />
      <text x="${w - 6}" y="${y + 4}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9.5" fill="${col}">${s.diff_pp >= 0 ? '+' : ''}${s.diff_pp.toFixed(2)} pp</text>
    `;
  }).join('');
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Per-speaker difference plot"><line x1="${zeroX}" y1="4" x2="${zeroX}" y2="${h - 10}" stroke="rgba(255,255,255,0.2)" stroke-dasharray="3 3" />${rows}</svg>`;
}

export function renderParetoCurve(pareto) {
  if (!pareto || !pareto.curves) return '<p class="muted tiny">Pareto curves require live backend.</p>';
  const w = 380, h = 165, padL = 40, padR = 14, padT = 14, padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const colors = { learned: '#8ef4cf', loss_x_uncertainty: '#f59e0b', largest_loss: '#38bdf8' };

  const allY = Object.values(pareto.curves).flat().map((p) => p.exact_match * 100);
  const lo = Math.floor(Math.min(...allY) - 2);
  const hi = Math.ceil(Math.max(...allY) + 2);
  const xPos = (ms) => padL + (ms / 500) * plotW;
  const yPos = (acc) => padT + plotH - ((acc - lo) / Math.max(1, hi - lo)) * plotH;

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const v = lo + (i / 4) * (hi - lo);
    const y = yPos(v);
    grid += `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="rgba(147,176,184,0.14)" stroke-dasharray="3 3" />`;
    grid += `<text x="${padL - 5}" y="${y + 3}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">${v.toFixed(0)}%</text>`;
  }

  const lines = Object.entries(pareto.curves).map(([k, pts]) => {
    const sorted = [...pts].sort((a, b) => a.mean_extra_ms - b.mean_extra_ms);
    const d = sorted.map((p) => `${xPos(p.mean_extra_ms).toFixed(1)},${yPos(p.exact_match * 100).toFixed(1)}`).join(' ');
    return `<polyline fill="none" stroke="${colors[k] || '#fff'}" stroke-width="${k === 'learned' ? 2.4 : 1.6}" points="${d}" />`;
  }).join('');

  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Pareto curve">${grid}${lines}<text x="${padL}" y="${h - 6}" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">0 ms</text><text x="${w - padR}" y="${h - 6}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">500 ms (100% replay)</text></svg>`;
}

export function renderCalibrationDiagram(bins = []) {
  const w = 280, h = 152, padL = 32, padR = 12, padT = 12, padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const x = (v) => padL + v * plotW;
  const y = (v) => padT + (1 - v) * plotH;
  const valid = bins.filter((b) => b.count > 0);
  const pts = valid.map((b) => `${x(b.confidence).toFixed(1)},${y(b.accuracy).toFixed(1)}`).join(' ');
  const dots = valid.map((b) => `<circle cx="${x(b.confidence).toFixed(1)}" cy="${y(b.accuracy).toFixed(1)}" r="3.5" fill="#8ef4cf" />`).join('');
  return `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Calibration reliability curve">
      <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="rgba(255,255,255,0.28)" stroke-dasharray="4 3" />
      <polyline fill="none" stroke="#8ef4cf" stroke-width="2" points="${pts}" />
      ${dots}
      <text x="${padL}" y="${h - 5}" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">0.0</text>
      <text x="${w - padR}" y="${h - 5}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">Conf 1.0</text>
      <text x="${padL - 5}" y="${padT + 8}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">Acc</text>
    </svg>`;
}

export function renderAttentionHeatmap(flat = [], labels = []) {
  const n = Math.round(Math.sqrt(flat.length)) || 12;
  if (flat.length !== n * n) return '<p class="muted tiny">Inspect model to load attention head.</p>';
  const cell = 18;
  const padL = 38;
  const padT = 18;
  const w = padL + n * cell + 6;
  const h = padT + n * cell + 28;
  const maxW = Math.max(0.05, ...flat);
  let rects = '';
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      const val = flat[r * n + c];
      const norm = Math.min(1, val / maxW);
      const fill = `rgba(142, 244, 207, ${(0.06 + norm * 0.88).toFixed(2)})`;
      rects += `<rect x="${padL + c * cell}" y="${padT + r * cell}" width="${cell - 1.5}" height="${cell - 1.5}" rx="2" fill="${fill}"><title>${esc(labels[r] || r)} → ${esc(labels[c] || c)}: ${(val * 100).toFixed(1)}%</title></rect>`;
    }
    if (r % 2 === 0) {
      rects += `<text x="${padL - 4}" y="${padT + r * cell + 12}" text-anchor="end" font-family="ui-monospace,monospace" font-size="8" fill="#86a3ac">${esc(labels[r] || r)}</text>`;
    }
  }
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Attention matrix heatmap">${rects}</svg>`;
}

const SHORT_BYTE_LABELS = {
  initial_opus: 'Opus Initial Stream',
  opus_selective_500ms: 'Opus + HalfSecond',
  opus_fec: 'Opus + In-band FEC',
  opus_full_resend: 'Opus Full Resend',
  pcm16_500ms_trap: 'Raw 500ms PCM16!',
  pcm16_full_turn: 'Raw 6s PCM16 Turn',
};

export function renderByteStackBars(profiles = []) {
  if (!profiles.length) return '';
  const w = 390, rowH = 30;
  const h = profiles.length * rowH + 14;
  const maxB = Math.max(1000, ...profiles.map((p) => p.total_bytes));
  const labelW = 140;
  const barW = w - labelW - 64;
  const rows = profiles.map((p, i) => {
    const y = 8 + i * rowH;
    const initW = ((p.initial_payload_bytes + p.initial_header_bytes) / maxB) * barW;
    const repW = ((p.repair_payload_bytes + p.repair_protocol_bytes) / maxB) * barW;
    const isTrap = p.id === 'pcm16_500ms_trap';
    const shortLbl = SHORT_BYTE_LABELS[p.id] || p.label.slice(0, 22);
    return `
      <text x="${labelW - 6}" y="${y + 15}" text-anchor="end" font-size="10.5" font-weight="${isTrap || p.id === 'opus_selective_500ms' ? 700 : 500}" fill="${isTrap ? '#fde68a' : p.id === 'opus_selective_500ms' ? '#8ef4cf' : '#c4d7db'}">${esc(shortLbl)}</text>
      <rect x="${labelW}" y="${y + 6}" width="${barW}" height="12" rx="3" fill="rgba(147,176,184,0.12)" />
      <rect x="${labelW}" y="${y + 6}" width="${initW.toFixed(1)}" height="12" rx="3" fill="#38bdf8" />
      ${repW > 0 ? `<rect x="${(labelW + initW).toFixed(1)}" y="${y + 6}" width="${repW.toFixed(1)}" height="12" rx="3" fill="${isTrap ? '#f59e0b' : '#8ef4cf'}" />` : ''}
      <text x="${labelW + barW + 6}" y="${y + 15}" font-family="ui-monospace,monospace" font-size="9.5" fill="#f2f5f3">${Math.round(p.total_bytes / 1000 * 10) / 10}k B</text>
    `;
  }).join('');
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="RFC 7587 byte comparison">${rows}</svg>`;
}

export function renderHistogram(bins = [], counts = [], color = '#38bdf8', unit = 'ms') {
  if (!bins.length) return '';
  const w = 360, h = 112, padL = 12, padR = 12, padT = 10, padB = 20;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxC = Math.max(1, ...counts);
  const bw = Math.max(3, plotW / bins.length - 2);
  const bars = counts.map((c, i) => {
    const bh = (c / maxC) * plotH;
    return `<rect x="${(padL + i * (plotW / bins.length)).toFixed(1)}" y="${(padT + plotH - bh).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${color}" opacity="0.86" />`;
  }).join('');
  return `<svg viewBox="0 0 ${w} ${h}">${bars}<text x="${padL}" y="${h - 4}" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">${bins[0]} ${unit}</text><text x="${w - padR}" y="${h - 4}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">${bins[bins.length - 1]} ${unit}</text></svg>`;
}

export function renderTrainingCurves(history = []) {
  if (!history.length) return '';
  const w = 360, h = 128, padL = 34, padR = 12, padT = 12, padB = 20;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxL = Math.max(0.5, ...history.map((e) => Math.max(e.train_loss, e.dev_loss)));
  const x = (i) => padL + (i / Math.max(1, history.length - 1)) * plotW;
  const yL = (v) => padT + plotH - (v / maxL) * plotH;
  const yA = (v) => padT + plotH - v * plotH;

  const trPts = history.map((e, i) => `${x(i).toFixed(1)},${yL(e.train_loss).toFixed(1)}`).join(' ');
  const dvPts = history.map((e, i) => `${x(i).toFixed(1)},${yL(e.dev_loss).toFixed(1)}`).join(' ');
  const emPts = history.map((e, i) => `${x(i).toFixed(1)},${yA(e.dev_exact_match).toFixed(1)}`).join(' ');
  return `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="PyTorch training curves">
      <polyline fill="none" stroke="#a78bfa" stroke-width="2" points="${trPts}" />
      <polyline fill="none" stroke="#f59e0b" stroke-width="1.6" stroke-dasharray="4 2" points="${dvPts}" />
      <polyline fill="none" stroke="#8ef4cf" stroke-width="2.2" points="${emPts}" />
      <text x="${padL}" y="${h - 4}" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">Epoch 1</text>
      <text x="${w - padR}" y="${h - 4}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">Epoch ${history.length}</text>
    </svg>`;
}
