/**
 * HalfSecond Studio — Reproducible Research Artifact Exporters
 * Generates downloadable PROTOCOL.md, DATA_CARD.md, LaTeX tables, and CSV exports
 * strictly stamped with evidence provenance (SIMULATED vs REAL).
 */

function downloadText(filename, content, mime = 'text/plain;charset=utf-8') {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function buildLatexPolicyTable(meta, mode = 'forced') {
  const rows = ['random', 'largest_loss', 'least_confident', 'loss_x_uncertainty', 'uncertain_damaged', 'learned']
    .map((k) => {
      const p = meta[mode][k];
      const lbl = (meta.policy_labels[k] || k).replace('×', '$\\times$');
      const bold = k === 'learned';
      const acc = `${(p.exact_match * 100).toFixed(2)}\\%`;
      return `  ${bold ? `\\textbf{${lbl}}` : lbl} & ${bold ? `\\textbf{${acc}}` : acc} & ${p.fixed} & ${p.broken} & ${p.mean_extra_ms.toFixed(1)} \\\\`;
    })
    .join('\n');

  return `% HalfSecond Studio Export — ${meta.evidence_level} (Seed ${meta.seed})
% Do NOT place simulated figures on a resume as real-speech evidence.
\\begin{table}[h]
\\centering
\\caption{Equal-budget (${mode}) comparison on ${meta.total_fields} questions (${meta.total_calls} calls).}
\\begin{tabular}{lrrrr}
\\toprule
Policy & Exact Match & Fixed & Broken & Extra ms \\\\
\\midrule
  No replay & ${(meta.before * 100).toFixed(2)}\\% & 0 & 0 & 0.0 \\\\
${rows}
  Oracle (skip) & ${(meta.oracle_optional * 100).toFixed(2)}\\% & -- & -- & -- \\\\
\\bottomrule
\\end{tabular}
\\end{table}
`;
}

export function buildProtocolMarkdown(meta) {
  return `# HalfSecond — Pre-Registered One-Page Protocol

- **Evidence Level**: \`${meta.evidence_level}\`
- **Primary Metric**: Exact match of requested structured field (including leading zeros)
- **Window Budget**: Single 500 ms source-audio request (100 ms stride candidates)
- **Operating Utility**: \`exact_match − ${meta.cost_per_request} × replay_rate\`
- **Splits**: 24 train / 6 dev / 10 sealed test consenting adult speakers (SHA-256 locked before recording)
- **Strongest Simple Baseline**: Field-overlap × loss fraction × token uncertainty (with declared fallback)
- **Statistical Test**: 2,000 paired speaker cluster bootstrap resamples, 95% CI, retaining both questions per call
- **Success Rule**: ≥ +2.0 pp over strongest baseline, 95% CI > 0, no increase in −1 harmful changes, equal-codec bytes accounted
- **Honesty Clause**: If the 95% CI crosses zero, report the result as **inconclusive**.
`;
}

export function buildDataCardMarkdown() {
  return `# HalfSecond — Data Card Template

## Cohorts (Keep Strictly Separate)
1. **Controlled Pilot (FSDD, CC BY-SA 4.0)**: External 3,000 clips (6 speakers × 50/digit). 6-fold 2/2/1/1 rotation. Repeated measurements within speakers ≠ independent people.
2. **Natural Speech Benchmark**: Target 40 consenting adults × 20 fictional utterances = 800 clips (16 kHz mono PCM16). Separate consent toggles for participation, training, and redistribution.
3. **Tamil–English Extension**: Separately scored bilingual diagnostic cohort with multilingual ASR. No accent generalization claims from a small sample.

## Privacy & Git Hygiene
- Fictional order/gate codes only.
- Anonymous speaker IDs (\`SPK_01\` … \`SPK_40\`).
- Keep identity key and raw unconsented audio **outside Git**.
- Second annotator audits ≥ 20% plus all disputed examples; spoken value wins over misread script.
`;
}

export function exportLatexTable(meta, mode = 'forced') {
  downloadText(`halfsecond_table_${mode}_seed${meta.seed}.tex`, buildLatexPolicyTable(meta, mode));
}

export function exportProtocolDoc(meta) {
  downloadText('HALFSECOND_PROTOCOL.md', buildProtocolMarkdown(meta), 'text/markdown;charset=utf-8');
}

export function exportDataCardDoc() {
  downloadText('HALFSECOND_DATA_CARD.md', buildDataCardMarkdown(), 'text/markdown;charset=utf-8');
}
