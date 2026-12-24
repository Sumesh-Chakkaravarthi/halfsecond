/**
 * HalfSecond Studio — Advanced Pure-SVG Scientific Charts
 * Extends charts.js with:
 *  - renderFlipMatrixHeatmap    (3×3 Wav2Vec2 → Whisper signed-gain label shifts)
 *  - renderMarkovStateRibbon    (Gilbert–Elliott GOOD / BAD burst sequence)
 *  - renderWaveformOverlay      (Dual original vs concealed vs 500 ms splice trace)
 *  - renderFsddRotationMatrix   (6-speaker 2/2/1/1 disjoint rotation Gantt)
 *  - renderRiskCoverageCurve    (Abstention coverage vs selective error rate)
 */

function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

export function renderFlipMatrixHeatmap(matrix = [], labels = ['−1', '0', '+1']) {
  if (!matrix.length) return '<p class="tiny muted">Run transfer check to render flip matrix.</p>';
  const size = 3;
  const cell = 64;
  const padL = 74;
  const padT = 26;
  const w = padL + size * cell + 14;
  const h = padT + size * cell + 34;
  const total = Math.max(1, matrix.flat().reduce((a, b) => a + b, 0));
  const maxV = Math.max(1, ...matrix.flat());

  let cells = '';
  for (let r = 0; r < size; r++) {
    cells += `<text x="${padL - 8}" y="${padT + r * cell + cell * 0.55}" text-anchor="end" font-family="ui-monospace,monospace" font-size="10" fill="#c4d7db">${esc(labels[r])}</text>`;
    for (let c = 0; c < size; c++) {
      const val = matrix[r][c];
      const diag = r === c;
      const intensity = Math.min(1, val / maxV);
      const fill = diag
        ? `rgba(142,244,207,${(0.14 + intensity * 0.62).toFixed(2)})`
        : `rgba(245,158,11,${(0.08 + intensity * 0.55).toFixed(2)})`;
      const x = padL + c * cell;
      const y = padT + r * cell;
      cells += `
        <rect x="${x + 2}" y="${y + 2}" width="${cell - 4}" height="${cell - 4}" rx="6" fill="${fill}" stroke="rgba(255,255,255,0.08)" />
        <text x="${x + cell * 0.5}" y="${y + cell * 0.48}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="13" font-weight="700" fill="#f2f5f3">${val}</text>
        <text x="${x + cell * 0.5}" y="${y + cell * 0.72}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="9" fill="#c4d7db">${((val / total) * 100).toFixed(1)}%</text>
      `;
    }
  }
  const colHdr = labels.map((l, c) => `<text x="${padL + c * cell + cell * 0.5}" y="${padT - 8}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="9.5" fill="#93b0b8">${esc(l)}</text>`).join('');
  return `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Wav2Vec2 vs Whisper signed-gain flip matrix">
      ${colHdr}${cells}
      <text x="${padL + size * cell * 0.5}" y="${h - 8}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">Whisper Target Label (Rows = Wav2Vec2)</text>
    </svg>
  `;
}

export function renderMarkovStateRibbon(states = []) {
  if (!states.length) return '';
  const w = 360, h = 42;
  const bw = w / states.length;
  const rects = states.map((st, i) => {
    const col = st === 1 ? '#f59e0b' : 'rgba(142,244,207,0.34)';
    return `<rect x="${(i * bw).toFixed(2)}" y="${st === 1 ? 6 : 16}" width="${Math.max(1, bw - 0.3).toFixed(2)}" height="${st === 1 ? 22 : 12}" fill="${col}" />`;
  }).join('');
  return `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Gilbert-Elliott Markov packet loss state ribbon">
      ${rects}
      <text x="2" y="40" font-family="ui-monospace,monospace" font-size="8.5" fill="#86a3ac">GOOD (mint) · BAD burst state (amber) · ${states.length} × 20 ms frames</text>
    </svg>
  `;
}

export function renderWaveformOverlay(envOrig = [], envCmp = [], lossMask = [], spliceStartFrac = 0.14, spliceWidthFrac = 0.15) {
  if (!envOrig.length) return '';
  const w = 380, h = 92, mid = h * 0.5;
  const n = envOrig.length;
  const pathHalf = (env, sign) => env.map((v, i) => `${i === 0 ? 'M' : 'L'}${((i / (n - 1)) * w).toFixed(1)},${(mid + sign * v * (mid - 8)).toFixed(1)}`).join(' ');
  const lossBars = lossMask.map((l, i) => (l > 0.2 ? `<rect x="${((i / n) * w).toFixed(1)}" y="4" width="${Math.max(2, w / n).toFixed(1)}" height="${h - 8}" fill="rgba(245,158,11,0.16)" />` : '')).join('');
  const sx = spliceStartFrac * w;
  const sw = spliceWidthFrac * w;
  return `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Waveform overlay with 500 ms splice">
      ${lossBars}
      <rect x="${sx.toFixed(1)}" y="2" width="${sw.toFixed(1)}" height="${h - 4}" fill="rgba(142,244,207,0.12)" stroke="#8ef4cf" stroke-width="1.2" />
      <path d="${pathHalf(envOrig, -1)}" fill="none" stroke="rgba(56,189,248,0.55)" stroke-width="1.2" />
      <path d="${pathHalf(envOrig, 1)}" fill="none" stroke="rgba(56,189,248,0.55)" stroke-width="1.2" />
      <path d="${pathHalf(envCmp, -1)}" fill="none" stroke="#8ef4cf" stroke-width="1.4" />
      <path d="${pathHalf(envCmp, 1)}" fill="none" stroke="#8ef4cf" stroke-width="1.4" />
    </svg>
  `;
}

export function renderFsddRotationMatrix(folds = []) {
  const speakers = ['george', 'jackson', 'lucas', 'nicolas', 'theo', 'yweweler'];
  const w = 380, rowH = 22, padL = 56, padT = 22;
  const colW = (w - padL - 10) / 6;
  const h = padT + 6 * rowH + 22;
  const roleColors = { asr: '#38bdf8', policy: '#a78bfa', dev: '#f59e0b', test: '#8ef4cf' };
  const roleShort = { asr: 'ASR', policy: 'SEL', dev: 'DEV', test: 'TEST' };

  const hdr = speakers.map((s, c) => `<text x="${padL + c * colW + colW * 0.5}" y="14" text-anchor="middle" font-family="ui-monospace,monospace" font-size="8.5" fill="#86a3ac">${s.slice(0, 4).toUpperCase()}</text>`).join('');
  const body = (folds.length ? folds : [0, 1, 2, 3, 4, 5].map((f) => {
    const rot = [...speakers.slice(f), ...speakers.slice(0, f)];
    return { fold: f, roles: { asr: rot.slice(0, 2), policy: rot.slice(2, 4), dev: rot.slice(4, 5), test: rot.slice(5) } };
  })).map((fd, r) => {
    const y = padT + r * rowH;
    const cells = speakers.map((sp, c) => {
      let role = 'asr';
      for (const rk of ['asr', 'policy', 'dev', 'test']) {
        if (fd.roles[rk]?.includes(sp)) { role = rk; break; }
      }
      const x = padL + c * colW;
      return `
        <rect x="${x + 2}" y="${y + 2}" width="${colW - 4}" height="${rowH - 4}" rx="4" fill="${roleColors[role]}" opacity="${role === 'test' ? 0.92 : 0.42}" />
        <text x="${x + colW * 0.5}" y="${y + 14}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="8.5" font-weight="700" fill="#06151c">${roleShort[role]}</text>
      `;
    }).join('');
    return `<text x="${padL - 8}" y="${y + 14}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9.5" fill="#c4d7db">Fold ${fd.fold}</text>${cells}`;
  }).join('');

  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="FSDD 6-fold 2/2/1/1 speaker rotation">${hdr}${body}</svg>`;
}

export function renderRiskCoverageCurve(pts = []) {
  if (!pts.length) return '';
  const w = 360, h = 140, padL = 36, padR = 12, padT = 12, padB = 22;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const sorted = [...pts].sort((a, b) => a.coverage - b.coverage);
  const maxErr = Math.max(0.15, ...sorted.map((p) => p.selective_error_rate));
  const x = (c) => padL + c * plotW;
  const y = (e) => padT + plotH - (e / maxErr) * plotH;
  const d = sorted.map((p) => `${x(p.coverage).toFixed(1)},${y(p.selective_error_rate).toFixed(1)}`).join(' ');
  return `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Selective risk-coverage curve">
      <polyline fill="none" stroke="#8ef4cf" stroke-width="2.1" points="${d}" />
      <text x="${padL}" y="${h - 4}" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">Cov 0%</text>
      <text x="${w - padR}" y="${h - 4}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">100%</text>
      <text x="${padL - 5}" y="${padT + 8}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">${(maxErr * 100).toFixed(0)}%</text>
    </svg>
  `;
}
