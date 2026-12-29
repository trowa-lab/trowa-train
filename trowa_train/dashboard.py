"""Zero-dependency local web dashboard for trowa_train logs.

Usage:
    python -m trowa_train.dashboard --logdir runs/default --port 7860
"""

from __future__ import annotations

import argparse
import html
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def render_dashboard_html(log_dir: str | Path) -> str:
    root = Path(log_dir)
    metrics = _read_jsonl(root / "metrics.jsonl")
    alerts = _read_jsonl(root / "alerts.jsonl")
    golden = _read_jsonl(root / "golden_diffs.jsonl")
    worst_path = root / "worst_cases.json"
    worst = json.loads(worst_path.read_text(encoding="utf-8")).get("worst_cases", []) if worst_path.is_file() else []

    status = "HEALTHY"
    if any(a.get("severity") == "CRITICAL" for a in alerts):
        status = "CRITICAL"
    elif any(a.get("code") == "PLATEAU" for a in alerts):
        status = "STALLED"
    elif alerts:
        status = "WARNING"

    color = {"HEALTHY": "#22c55e", "WARNING": "#f59e0b", "STALLED": "#eab308", "CRITICAL": "#ef4444"}[status]
    latest = metrics[-1] if metrics else {}
    alert_rows = "".join(
        f"<tr><td>{a.get('step','')}</td><td>{html.escape(str(a.get('severity','')))}</td>"
        f"<td>{html.escape(str(a.get('code','')))}</td><td>{html.escape(str(a.get('message','')))}</td></tr>"
        for a in reversed(alerts[-25:])
    ) or "<tr><td colspan='4'>No active alerts</td></tr>"
    worst_rows = "".join(
        f"<tr><td>{html.escape(str(w.get('input',''))[:120])}</td>"
        f"<td>{html.escape(str(w.get('target',''))[:80])}</td>"
        f"<td>{html.escape(str(w.get('pred',''))[:80])}</td>"
        f"<td>{w.get('loss','')}</td></tr>"
        for w in worst
    ) or "<tr><td colspan='4'>No worst-case records yet</td></tr>"
    last_golden = golden[-1]["examples"] if golden else []
    golden_rows = "".join(
        f"<tr><td>{html.escape(str(g.get('input',''))[:120])}</td>"
        f"<td>{html.escape(str(g.get('target',''))[:80])}</td>"
        f"<td>{html.escape(str(g.get('prev_pred',''))[:80])}</td>"
        f"<td>{html.escape(str(g.get('pred',''))[:80])}</td></tr>"
        for g in last_golden
    ) or "<tr><td colspan='4'>No golden diffs yet</td></tr>"
    metrics_json = json.dumps(metrics)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><title>Trowa Lab Training Dashboard</title>
<style>
body{{background:#0d1117;color:#e6edf3;font-family:system-ui,sans-serif;margin:0;padding:24px}}
h1,h2{{margin:0 0 12px}}.badge{{padding:4px 12px;border-radius:99px;font-weight:600;background:{color};color:#000}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:16px 0}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px}}
table{{width:100%;border-collapse:collapse;background:#161b22;margin:8px 0 24px}}
th,td{{border:1px solid #30363d;padding:8px;text-align:left;font-size:13px}}
svg{{width:100%;height:180px;background:#161b22;border:1px solid #30363d;border-radius:8px}}
</style>
</head>
<body>
<h1>Trowa Lab Dashboard <span class="badge">{status}</span></h1>
<div class="grid">
  <div class="card"><b>Step</b><br>{latest.get('step', '—')}</div>
  <div class="card"><b>Train Loss</b><br>{latest.get('train_loss', '—')}</div>
  <div class="card"><b>Val Loss</b><br>{latest.get('val_loss', '—')}</div>
  <div class="card"><b>LR</b><br>{latest.get('lr', '—')}</div>
  <div class="card"><b>Samples/sec</b><br>{latest.get('samples_per_sec', '—')}</div>
  <div class="card"><b>VRAM (MB)</b><br>{latest.get('vram_mb', '—')}</div>
</div>
<h2>Metric Curves (Train vs Val Loss)</h2>
<svg id="chart" viewBox="0 0 800 180"></svg>
<h2>Live Alerts</h2>
<table><tr><th>Step</th><th>Severity</th><th>Code</th><th>Message</th></tr>{alert_rows}</table>
<h2>Worst-Loss Cases</h2>
<table><tr><th>Input</th><th>Target</th><th>Prediction</th><th>Loss</th></tr>{worst_rows}</table>
<h2>Golden Set Diffs</h2>
<table><tr><th>Input</th><th>Target</th><th>Prev Best</th><th>Current</th></tr>{golden_rows}</table>
<script>
const data={metrics_json};
const svg=document.getElementById('chart');
function plot(key,color){{
  const pts=data.filter(d=>typeof d[key]==='number'&&isFinite(d[key]));
  if(pts.length<2)return;
  const xs=pts.map(d=>d.step),ys=pts.map(d=>d[key]);
  const xmin=Math.min(...xs),xmax=Math.max(...xs)||1,ymin=Math.min(...ys),ymax=Math.max(...ys)||1;
  const poly=pts.map(d=>`${{20+(d.step-xmin)/(xmax-xmin||1)*760}},${{160-(d[key]-ymin)/(ymax-ymin||1)*140}}`).join(' ');
  const el=document.createElementNS('http://www.w3.org/2000/svg','polyline');
  el.setAttribute('fill','none');el.setAttribute('stroke',color);el.setAttribute('stroke-width','2');el.setAttribute('points',poly);
  svg.appendChild(el);
}}
plot('train_loss','#38bdf8');plot('val_loss','#f59e0b');
</script>
</body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Trowa Lab training dashboard.")
    parser.add_argument("--logdir", default="runs/default")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    log_dir = args.logdir

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = render_dashboard_html(log_dir).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *a: Any) -> None:
            return

    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Serving Trowa Lab dashboard for {log_dir} at http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
