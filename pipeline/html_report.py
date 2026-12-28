"""Builds one HTML file with the explanation, every results chart and the tables.

The file needs no internet connection: the font and the chart library are inside it. Its
"Save all diagrams" button makes the PNG files in the browser and puts them in one zip."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import pandas as pd
from plotly.offline import get_plotlyjs

from config.theme import LIGHT_VARS
from pipeline.explain import closest_sentence, stability_by_cluster
from utils.charts import cluster_color, cluster_name

_FONT = Path(__file__).resolve().parents[1] / "static" / "schibsted-grotesk.woff2"
_e = lambda value: html.escape(str(value))  # noqa: E731

_CSS = """
*{box-sizing:border-box} body{margin:0;background:#fff;color:var(--ink);font:16px/1.6 'Schibsted Grotesk','Segoe UI',system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:48px 24px 72px} h1{font-size:2.2rem;line-height:1.15;margin:0 0 6px}
h2{font-size:1.45rem;margin:52px 0 10px;padding-top:20px;border-top:1px solid var(--line)} h3{font-size:1.08rem;margin:0}
p{margin:6px 0;max-width:72ch} .soft{color:var(--soft)} .lead{font-size:1.2rem;font-weight:650;margin-top:26px}
.scores{display:flex;flex-wrap:wrap;gap:14px 40px;margin:18px 0} .scores div{border-left:3px solid var(--accent);padding-left:12px}
.scores b{display:block;font-size:1.5rem;line-height:1.3} .group{display:grid;grid-template-columns:230px 1fr;gap:6px 28px;padding:16px 0;border-top:1px solid var(--line)}
.group:first-of-type{border-top:0} .dot{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:8px}
ul{margin:0;padding-left:20px} li{margin:3px 0} .care{background:var(--warn-wash);border-radius:6px;padding:14px 18px;margin:14px 0}
figure{position:relative;margin:30px 0;break-inside:avoid} figcaption{max-width:72ch;color:var(--soft);margin:0 8px 4px}
button{font:600 1rem 'Schibsted Grotesk',system-ui,sans-serif;border-radius:6px;padding:9px 16px;cursor:pointer;border:1px solid var(--line);background:#fff;color:var(--ink)}
button.main{background:var(--accent);border-color:var(--accent);color:#fff} button:focus-visible{outline:2px solid var(--accent-text);outline-offset:2px}
.tools{margin:20px 0;display:flex;gap:10px;flex-wrap:wrap} .save{position:absolute;right:8px;top:2px;z-index:2;font-size:.9rem;padding:5px 12px}
.wide{overflow-x:auto} table{border-collapse:collapse;width:100%;margin:12px 0} th,td{text-align:left;padding:8px 14px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}
td.n,th.n{text-align:right}
@media(max-width:640px){.group{grid-template-columns:1fr}} @media print{button{display:none} main{padding:0} h2{break-after:avoid}}
"""

_JS = """
const size = el => ({width: 1000, height: Math.max(el.clientHeight, 340)});
const png = el => Plotly.toImage(el, {format: 'png', scale: 2, ...size(el)});
function save(url, name) { const a = document.createElement('a'); a.href = url; a.download = name; document.body.append(a); a.click(); a.remove(); }
FIGS.forEach(f => {
  const el = document.getElementById(f.id);
  Plotly.newPlot(el, f.fig.data, f.fig.layout, {responsive: true, displayModeBar: false});
  document.getElementById('save-' + f.id).onclick = async () => save(await png(el), f.file);
});
const table = Array.from({length: 256}, (_, n) => { for (let k = 0; k < 8; k++) n = n & 1 ? 0xEDB88320 ^ (n >>> 1) : n >>> 1; return n >>> 0; });
const crc = b => { let c = 0xFFFFFFFF; for (const x of b) c = table[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; };
function zip(files) {                       // PNG is already compressed, so files are stored as they are
  const parts = [], index = []; let at = 0;
  const head = (sig, fields) => { const v = new DataView(new ArrayBuffer(4 + fields.reduce((s, f) => s + f[0], 0))); v.setUint32(0, sig, true); let p = 4;
    for (const [n, x] of fields) { n === 2 ? v.setUint16(p, x, true) : v.setUint32(p, x, true); p += n; } return new Uint8Array(v.buffer); };
  for (const {name, bytes} of files) {
    const n = new TextEncoder().encode(name), c = crc(bytes), L = bytes.length;
    const common = [[2, 20], [2, 0], [2, 0], [2, 0], [2, 33], [4, c], [4, L], [4, L], [2, n.length], [2, 0]];
    const local = head(0x04034b50, common);
    parts.push(local, n, bytes);
    index.push(head(0x02014b50, [[2, 20], ...common, [2, 0], [2, 0], [2, 0], [4, 0], [4, at]]), n);
    at += local.length + n.length + L;
  }
  const len = index.reduce((s, p) => s + p.length, 0);
  return new Blob([...parts, ...index, head(0x06054b50, [[2, 0], [2, 0], [2, files.length], [2, files.length], [4, len], [4, at], [2, 0]])], {type: 'application/zip'});
}
document.getElementById('all').onclick = async e => {
  const b = e.currentTarget, was = b.textContent; b.disabled = true; b.textContent = 'Preparing diagrams…';
  try {
    const files = [];
    for (const f of FIGS) {
      const raw = atob((await png(document.getElementById(f.id))).split(',')[1]);
      files.push({name: f.file, bytes: Uint8Array.from(raw, c => c.charCodeAt(0))});
    }
    const url = URL.createObjectURL(zip(files)); save(url, 'cluster_diagrams.zip'); setTimeout(() => URL.revokeObjectURL(url), 10000);
  } finally { b.disabled = false; b.textContent = was; }
};
document.getElementById('print').onclick = () => window.print();
"""


def _table(df: pd.DataFrame) -> str:
    head = "".join(f'<th class="n">{_e(c)}</th>' if i else f"<th>{_e(c)}</th>" for i, c in enumerate(df.columns))
    body = "".join("<tr>" + "".join(f'<td class="n">{_e(v)}</td>' if i else f"<td>{_e(v)}</td>" for i, v in enumerate(row)) + "</tr>"
                   for row in df.itertuples(index=False))
    return f'<div class="wide"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def build_html_report(result: dict, metrics: dict, model_name: str, charts: list, means: pd.DataFrame | None) -> str:
    """charts: list of (file name without ending, figure, note)."""
    root = "".join(f"--{k}:{v};" for k, v in LIGHT_VARS.items())
    font = base64.b64encode(_FONT.read_bytes()).decode()
    figs, figures = [], []
    for i, (name, fig, note) in enumerate(charts, 1):
        figs.append({"id": f"fig{i}", "file": f"{i:02d}_{name}.png", "fig": json.loads(fig.to_json())})
        figures.append(f'<figure><button class="save" id="save-fig{i}">Download PNG</button><div id="fig{i}"></div>'
                       f"<figcaption>{_e(note)}</figcaption></figure>")
    # A column name containing "<" must not be read as a tag inside the script.
    data = json.dumps(figs).replace("<", "\\u003c")
    n = metrics.get("Clusters", 0)
    scores = "".join(f"<div>{_e(k)}<b>{_e(v)}</b></div>" for k, v in metrics.items() if k != "Clusters")
    groups = "".join(
        f'<div class="group"><div><h3><span class="dot" style="background:{cluster_color(c["label"])}"></span>{cluster_name(c["label"])}</h3>'
        f'<div>{_e(c["name"])}</div><div class="soft">{c["size"]:,} rows ({c["share"]:.0%})</div></div>'
        f'<ul>{"".join(f"<li>{_e(p)}</li>" for p in c["points"])}</ul></div>' for c in result["clusters"])
    care = "".join(f"<li>{_e(t)}</li>" for t in result["cautions"])
    care = f'<h2>What to be careful about</h2><div class="care"><ul>{care}</ul></div>' if care else ""
    recipe = "".join(f"<tr><th>{_e(a)}</th><td>{_e(b)}</td></tr>" for a, b in result["recipe"])
    title, text = result["verdict"]
    closest = closest_sentence(result["closest"])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Clustering report</title>
<style>@font-face{{font-family:'Schibsted Grotesk';font-weight:400 900;src:url(data:font/woff2;base64,{font}) format('woff2')}}
:root{{{root}}}{_CSS}</style></head><body><main>
<h1>Clustering report</h1><p class="soft">Made with ML Clustering Studio on {pd.Timestamp.now():%d %B %Y}</p>
<p class="lead">{_e(model_name)} found {n} cluster{'' if n == 1 else 's'}. {_e(title)}.</p><p>{_e(text)}</p>
<div class="scores">{scores}</div>
<div class="tools"><button class="main" id="all">Save all diagrams</button><button id="print">Print or save as PDF</button></div>
<h2>What each cluster is like</h2>{groups or '<p>No clusters to describe.</p>'}{f'<p>{_e(closest)}</p>' if closest else ''}
<h2>Do the groups come back?</h2><p><b>{_e(result['stability'][0])}.</b> {_e(result['stability'][1])}</p>
<p>{_e(stability_by_cluster(result['stability_share']))}</p>
{care}
<h2>Diagrams</h2>{''.join(figures)}
{'<h2>Mean values by cluster</h2>' + _table(means) if means is not None else ''}
<h2>How this result was made</h2><div class="wide"><table><tbody>{recipe}</tbody></table></div>
</main><script>{get_plotlyjs()}</script><script>const FIGS={data};{_JS}</script></body></html>"""
