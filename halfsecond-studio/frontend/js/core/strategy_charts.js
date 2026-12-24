/**
 * HalfSecond Studio — Multi-Turn Strategy Trade-off SVG Scatter Charts
 * Plots Accuracy vs p95 Latency and Accuracy vs Total Bytes/Turn (RFC 7587).
 */

function esc(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

const STRAT_COLORS = {
  none: '#64748b',
  opus_fec: '#38bdf8',
  halfsecond: '#8ef4cf',
  full_resend: '#a78bfa',
  confirm_only: '#f59e0b',
};

export function renderStrategyScatter(strategies = [], xKey = 'p95_latency_ms', xLabel = 'p95 Latency (ms)', unit = 'ms') {
  if (!strategies.length) return '';
  const w = 390, h = 210, padL = 46, padR = 24, padT = 20, padB = 34;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  const xs = strategies.map((s) => s[xKey]);
  const ys = strategies.map((s) => s.exact_match * 100);
  const xMin = Math.min(...xs) * 0.85;
  const xMax = Math.max(...xs) * 1.08 + 1;
  const yMin = Math.max(0, Math.floor(Math.min(...ys) - 6));
  const yMax = Math.min(100, Math.ceil(Math.max(...ys) + 4));

  const xPos = (v) => padL + ((v - xMin) / Math.max(1, xMax - xMin)) * plotW;
  const yPos = (v) => padT + plotH - ((v - yMin) / Math.max(1, yMax - yMin)) * plotH;

  let grid = '';
  for (let i = 0; i <= 4; i++) {
    const yv = yMin + (i / 4) * (yMax - yMin);
    const yy = yPos(yv);
    grid += `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${w - padR}" y2="${yy.toFixed(1)}" stroke="rgba(147,176,184,0.14)" stroke-dasharray="3 3" />`;
    grid += `<text x="${padL - 6}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" font-family="ui-monospace,monospace" font-size="9" fill="#86a3ac">${yv.toFixed(0)}%</text>`;
  }

  const pts = strategies.map((s) => {
    const cx = xPos(s[xKey]);
    const cy = yPos(s.exact_match * 100);
    const col = STRAT_COLORS[s.id] || '#fff';
    const isHero = s.id === 'halfsecond';
    const r = isHero ? 8.5 : 6.2;
    const shortName = s.id === 'halfsecond' ? 'HalfSecond'
      : s.id === 'confirm_only' ? 'Confirm'
        : s.id === 'opus_fec' ? 'Opus+FEC'
          : s.id === 'full_resend' ? 'Full Resend'
            : 'No Recovery';
    const anchor = cx > w * 0.72 ? 'end' : 'start';
    const dx = anchor === 'end' ? -10 : 10;
    return `
      <g>
        ${isHero ? `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="14" fill="${col}" opacity="0.16" />` : ''}
        <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r}" fill="${col}" stroke="#06151c" stroke-width="1.5">
          <title>${esc(s.strategy)}: ${(s.exact_match * 100).toFixed(1)}% · ${s[xKey]} ${unit}</title>
        </circle>
        <text x="${(cx + dx).toFixed(1)}" y="${(cy + 3.5).toFixed(1)}" text-anchor="${anchor}" font-family="ui-monospace,monospace" font-size="9.5" font-weight="${isHero ? 700 : 500}" fill="${col}">${shortName}</text>
      </g>
    `;
  }).join('');

  return `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(xLabel)} trade-off scatter">
      ${grid}
      <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="rgba(147,176,184,0.28)" />
      <text x="${padL + plotW * 0.5}" y="${h - 8}" text-anchor="middle" font-family="ui-monospace,monospace" font-size="9.5" fill="#93b0b8">${esc(xLabel)}</text>
      <text x="${padL}" y="${h - 8}" font-family="ui-monospace,monospace" font-size="8.5" fill="#6b8892">${Math.round(xMin)} ${unit}</text>
      <text x="${w - padR}" y="${h - 8}" text-anchor="end" font-family="ui-monospace,monospace" font-size="8.5" fill="#6b8892">${Math.round(xMax)} ${unit}</text>
      ${pts}
    </svg>
  `;
}

export function renderLatencyComparisonBars(strategies = []) {
  if (!strategies.length) return '';
  const w = 390, rowH = 26, h = strategies.length * rowH + 16;
  const maxL = Math.max(100, ...strategies.map((s) => s.p95_latency_ms));
  const labelW = 112;
  const barW = w - labelW - 64;

  const rows = strategies.map((s, i) => {
    const y = 10 + i * rowH;
    const p50w = Math.max(2, (s.p50_latency_ms / maxL) * barW);
    const p95w = Math.max(2, (s.p95_latency_ms / maxL) * barW);
    const col = STRAT_COLORS[s.id] || '#38bdf8';
    const shortName = s.id === 'halfsecond' ? 'HalfSecond'
      : s.id === 'confirm_only' ? 'Confirm-only'
        : s.id === 'opus_fec' ? 'Opus + FEC'
          : s.id === 'full_resend' ? 'Full Resend'
            : 'No Recovery';
    return `
      <text x="${labelW - 8}" y="${y + 14}" text-anchor="end" font-size="10.5" fill="${s.id === 'halfsecond' ? '#8ef4cf' : '#c4d7db'}">${shortName}</text>
      <rect x="${labelW}" y="${y + 5}" width="${barW}" height="12" rx="3" fill="rgba(147,176,184,0.12)" />
      <rect x="${labelW}" y="${y + 5}" width="${p95w.toFixed(1)}" height="12" rx="3" fill="${col}" opacity="0.34" />
      <rect x="${labelW}" y="${y + 5}" width="${p50w.toFixed(1)}" height="12" rx="3" fill="${col}" opacity="0.92" />
      <text x="${labelW + barW + 6}" y="${y + 14}" font-family="ui-monospace,monospace" font-size="9.5" fill="#f2f5f3">${Math.round(s.p95_latency_ms)} ms</text>
    `;
  }).join('');
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="p50 and p95 latency bars">${rows}</svg>`;
}
