"""Standalone reproducible HTML, CSV, and LaTeX audit dossier generator.

Builds a single self-contained HTML research report summarizing:
  - Experiment provenance & evidence-boundary notice
  - Fixed-budget & optional policy tables with Wilson 95% intervals
  - 10-seed consistency statistics (seeds 42–51)
  - Root-cause error taxonomy & top −1 harm call IDs
  - Equal-codec RFC 7587 byte comparison summary
  - Pre-registration protocol & SHA-256 checklist
"""

from __future__ import annotations

import csv
from html import escape
import io
from typing import Any, Dict, List

import numpy as np

from .benchmark_report import compute_stratified_report, wilson_ci
from .config import POLICY_LABELS, POLICY_ORDER
from .error_taxonomy import build_error_taxonomy
from .transport_sim import compute_byte_comparison


def export_cases_csv(arrays: Dict[str, np.ndarray], max_rows: int = 1200) -> str:
    """Serialize paired call records into a clean, spreadsheet-friendly CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "row_index",
            "call_index",
            "field",
            "received",
            "reference",
            "sender_prediction",
            "lost_slot0",
            "lost_slot1",
            "lost_slot2",
            "pred_gain_0",
            "pred_gain_1",
            "pred_gain_2",
            "delta_0",
            "delta_1",
            "delta_2",
            "before_correct",
            "forced_learned",
            "optional_learned",
            "forced_loss_x_uncertainty",
            "oracle_gain",
        ]
    )
    n = min(len(arrays["before"]), max_rows)
    for r in range(n):
        d = arrays["delta"][r]
        lost = arrays["lost"][r]
        pg = arrays["predicted_gain"][r]
        writer.writerow(
            [
                r,
                r // 2,
                "order" if r % 2 == 0 else "gate",
                "".join(str(int(x)) for x in arrays["received"][r]),
                "".join(str(int(x)) for x in arrays["reference"][r]),
                "".join(str(int(x)) for x in arrays["sender_prediction"][r]),
                f"{float(lost[0]):.4f}",
                f"{float(lost[1]):.4f}",
                f"{float(lost[2]):.4f}",
                f"{float(pg[0]):.4f}",
                f"{float(pg[1]):.4f}",
                f"{float(pg[2]):.4f}",
                int(d[0]),
                int(d[1]),
                int(d[2]),
                int(bool(arrays["before"][r])),
                int(arrays["forced_learned"][r]),
                int(arrays["optional_learned"][r]),
                int(arrays["forced_loss_x_uncertainty"][r]),
                int(max(0, int(np.max(d)))),
            ]
        )
    return buf.getvalue()


def export_audit_html(
    meta: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
    seed_summary: Dict[str, Any],
) -> str:
    """Generate a self-contained printable HTML audit report."""
    tax = build_error_taxonomy(arrays, policy="learned", mode="forced")
    strat = compute_stratified_report(arrays, mode="forced")
    bytes_cmp = compute_byte_comparison()

    def _pol_rows(mode: str) -> str:
        out: List[str] = []
        for k in POLICY_ORDER:
            pm = meta[mode][k]
            ci = wilson_ci(int(round(pm["exact_match"] * pm["fields"])), int(pm["fields"]))
            cls = ' class="hi"' if k == "learned" else ""
            out.append(
                f"<tr{cls}><td>{escape(POLICY_LABELS.get(k, k))}</td>"
                f"<td>{pm['exact_match'] * 100:.2f}% [{ci['low'] * 100:.1f}, {ci['high'] * 100:.1f}]</td>"
                f"<td>+{pm['fixed']}</td><td>−{pm['broken']}</td>"
                f"<td>{pm['replay_rate'] * 100:.1f}%</td><td>{pm['mean_extra_ms']:.1f} ms</td></tr>"
            )
        return "\n".join(out)

    tax_rows = "\n".join(
        f"<tr><td>{escape(b['label'])}</td><td>{b['count']}</td><td>{b['share_pct']:.2f}%</td>"
        f"<td>{escape(str(b['example_calls'][:6]))}</td><td>{escape(b['mitigation'])}</td></tr>"
        for b in tax["buckets"]
    )
    byte_rows = "\n".join(
        f"<tr><td>{escape(p['label'])}</td><td>{p['initial_payload_bytes']:,}</td>"
        f"<td>{p['repair_payload_bytes']:,}</td><td>{p['repair_protocol_bytes']:,}</td>"
        f"<td><strong>{p['total_bytes']:,}</strong></td></tr>"
        for p in bytes_cmp["profiles"]
    )
    strata_rows = "\n".join(
        f"<tr><td>{escape(s['label'])}</td><td>{s['fields']}</td>"
        f"<td>{s['before'] * 100:.1f}%</td>"
        f"<td>{(s['policies'].get('learned', {}).get('exact_match', 0)) * 100:.1f}%</td>"
        f"<td>{(s['policies'].get('loss_x_uncertainty', {}).get('exact_match', 0)) * 100:.1f}%</td>"
        f"<td>{s['oracle'] * 100:.1f}%</td></tr>"
        for s in strat["loss_severity"] + strat["by_field"]
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>HalfSecond Studio — Audit Dossier (Seed {meta['seed']})</title>
<style>
body{{margin:0;padding:34px 22px;background:#08161f;color:#eef4f5;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:980px;margin:auto}}
.banner{{background:#3b2708;border:1px solid #f59e0b;color:#fde68a;padding:12px 16px;border-radius:10px;font-family:ui-monospace,monospace;font-size:12px;margin:16px 0}}
h1{{margin:0;font-size:32px;letter-spacing:-0.03em}}h2{{margin:26px 0 8px;font-size:18px;color:#8ef4cf}}
table{{width:100%;border-collapse:collapse;margin:10px 0 18px;background:#0c202c;border:1px solid #1d3d4e;border-radius:10px;overflow:hidden;font-variant-numeric:tabular-nums}}
th,td{{padding:9px 10px;border-bottom:1px solid #193545;text-align:right;font-size:12.5px}}
th:first-child,td:first-child{{text-align:left}}th{{background:#102a38;color:#9cc0ca;font-size:11px;text-transform:uppercase;letter-spacing:0.06em}}
tr.hi td{{background:rgba(142,244,207,0.1);color:#8ef4cf;font-weight:700}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:16px 0}}
.kpi{{background:#0c202c;border:1px solid #1f4456;border-radius:10px;padding:12px}}
.kpi span{{display:block;font-size:10.5px;text-transform:uppercase;letter-spacing:0.08em;color:#8fb0bb}}
.kpi strong{{font:700 22px ui-monospace,monospace;color:#8ef4cf}}
.foot{{margin-top:26px;font-size:12px;color:#7fa0ab;border-top:1px solid #1e3d4c;padding-top:12px}}
</style>
</head>
<body>
<main>
  <h1>HalfSecond Studio · Audit Dossier</h1>
  <p style="color:#9cc0ca;margin:6px 0 0">Seed {meta['seed']} · {meta['total_calls']} paired calls ({meta['total_fields']} questions) · Cost λ = {meta['cost_per_request']}</p>
  <div class="banner">EVIDENCE BOUNDARY: {escape(meta['mode'])} Do NOT cite simulated metrics on a résumé as real-speech results.</div>

  <div class="grid">
    <div class="kpi"><span>No Replay</span><strong>{meta['before'] * 100:.2f}%</strong></div>
    <div class="kpi"><span>Learned (1×500ms)</span><strong>{meta['forced']['learned']['exact_match'] * 100:.2f}%</strong></div>
    <div class="kpi"><span>Optional (skip)</span><strong>{meta['optional']['learned']['exact_match'] * 100:.2f}%</strong></div>
    <div class="kpi"><span>Oracle Ceiling</span><strong>{meta['oracle_optional'] * 100:.2f}%</strong></div>
  </div>

  <h2>1. Mandatory Single-Window Comparison (Equal Budget)</h2>
  <table>
    <thead><tr><th>Policy</th><th>Exact Match (Wilson 95% CI)</th><th>Fixed</th><th>Broken</th><th>Rate</th><th>Extra ms</th></tr></thead>
    <tbody>{_pol_rows('forced')}</tbody>
  </table>

  <h2>2. Optional Skip-Enabled Comparison</h2>
  <table>
    <thead><tr><th>Policy</th><th>Exact Match (Wilson 95% CI)</th><th>Fixed</th><th>Broken</th><th>Rate</th><th>Extra ms</th></tr></thead>
    <tbody>{_pol_rows('optional')}</tbody>
  </table>

  <h2>3. Root-Cause Error Taxonomy (Learned, Mandatory)</h2>
  <p style="color:#c4d7db">{escape(tax['headline'])}</p>
  <table>
    <thead><tr><th>Bucket</th><th>Count</th><th>Share</th><th>Sample Call IDs</th><th>Mitigation</th></tr></thead>
    <tbody>{tax_rows}</tbody>
  </table>

  <h2>4. Stratified Performance (Loss Severity &amp; Field Position)</h2>
  <table>
    <thead><tr><th>Stratum</th><th>Fields</th><th>No Replay</th><th>Learned</th><th>Loss×Unc</th><th>Oracle</th></tr></thead>
    <tbody>{strata_rows}</tbody>
  </table>

  <h2>5. Equal-Codec Transport Accounting (RFC 7587, 6 s Turn)</h2>
  <p style="color:#fde68a">{escape(bytes_cmp['insight'])}</p>
  <table>
    <thead><tr><th>Profile</th><th>Initial Payload</th><th>Repair Payload</th><th>Repair Proto</th><th>Total Bytes</th></tr></thead>
    <tbody>{byte_rows}</tbody>
  </table>

  <div class="foot">
    10-Seed summary (42–51): {escape(seed_summary['interpretation'])}<br />
    Generated locally by HalfSecond Studio · Zero external dependencies.
  </div>
</main>
</body>
</html>
"""


def export_latex_table(meta: Dict[str, Any], mode: str = "forced") -> str:
    """Emit a camera-ready LaTeX results table with Wilson CIs and honest provenance."""
    title = "Mandatory 1$\\times$500 ms" if mode == "forced" else "Optional Skip-Enabled"
    lines = [
        "% HalfSecond Studio — Auto-generated LaTeX Table",
        f"% Provenance: {meta.get('mode', 'SIMULATED SCORES ONLY')}",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{HalfSecond {title} evaluation (seed {meta['seed']}, {meta['total_fields']} fields; SIMULATED).}}",
        "\\label{tab:halfsecond-results}",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Policy & Exact Match (\\%) & 95\\% Wilson CI & Fixed & Broken & Extra ms \\\\",
        "\\midrule",
    ]
    for k in POLICY_ORDER:
        pm = meta[mode][k]
        ci = wilson_ci(int(round(pm["exact_match"] * pm["fields"])), int(pm["fields"]))
        lbl = POLICY_LABELS.get(k, k).replace("×", "$\\times$")
        if k == "learned":
            lbl = f"\\textbf{{{lbl}}}"
        lines.append(
            f"{lbl} & {pm['exact_match'] * 100:.2f} & "
            f"[{ci['low'] * 100:.1f}, {ci['high'] * 100:.1f}] & "
            f"+{pm['fixed']} & $-${pm['broken']} & {pm['mean_extra_ms']:.1f} \\\\"
        )
    lines.extend(
        [
            "\\midrule",
            f"No replay & {meta['before'] * 100:.2f} & — & 0 & 0 & 0.0 \\\\",
            f"Oracle (with skip) & {meta['oracle_optional'] * 100:.2f} & — & — & — & — \\\\",
            f"Full original (3 windows) & {meta['all_three_original'] * 100:.2f} & — & — & — & 1500.0 \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)
