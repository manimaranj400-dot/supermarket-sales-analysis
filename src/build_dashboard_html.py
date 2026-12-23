"""Build standalone zero-dependency HTML/SVG dashboard for Supermarket Sales Analysis."""

from __future__ import annotations

import json
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PATH = os.path.join(BASE_DIR, "data", "processed", "supermarket_sales_cleaned.csv")
MODELS_PATH = os.path.join(BASE_DIR, "models", "model_results.json")
WEIGHTS_PATH = os.path.join(BASE_DIR, "models", "trained_weights.json")
OUT_HTML = os.path.join(BASE_DIR, "dashboard", "supermarket_dashboard.html")


def build_html_dashboard() -> str:
    df = pd.read_csv(CLEAN_PATH)
    models = json.load(open(MODELS_PATH, encoding="utf-8"))
    weights = json.load(open(WEIGHTS_PATH, encoding="utf-8"))
    records = df[["City", "Customer type", "Gender", "Product line", "Quantity", "Total", "gross income", "Month", "MonthName", "Payment", "Rating", "IsHighValue"]].to_dict(orient="records")
    payload = json.dumps({"records": records, "models": models, "weights": weights}, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Supermarket Sales Analysis Dashboard</title>
<style>
  :root {{
    --bg: #0B1412; --card: #12211E; --border: #223832;
    --text: #F0FDF9; --muted: #94B3A9;
    --em: #10B981; --teal: #14B8A6; --amber: #F59E0B; --blue: #38BDF8;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: var(--bg); color: var(--text); line-height: 1.45; }}
  .topbar {{ height: 4px; background: linear-gradient(90deg, #059669, #10B981, #F59E0B); }}
  .container {{ max-width: 1380px; margin: 0 auto; padding: 20px 26px 40px; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 16px; padding-bottom: 18px; border-bottom: 1px solid var(--border); }}
  .brand {{ display: flex; align-items: center; gap: 14px; }}
  .badge {{ background: #059669; color: #fff; font-weight: 900; letter-spacing: 1px; padding: 6px 12px; border-radius: 5px; font-size: 13px; }}
  h1 {{ font-size: 24px; font-weight: 800; }}
  .subtitle {{ color: var(--muted); font-size: 13px; margin-top: 2px; }}
  .tabs {{ display: flex; gap: 8px; }}
  .tab-btn {{ background: var(--card); border: 1px solid var(--border); color: var(--muted); padding: 8px 16px; border-radius: 7px; font-size: 13px; font-weight: 600; cursor: pointer; }}
  .tab-btn.active {{ background: #059669; color: #fff; border-color: #059669; }}
  .filters {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin: 18px 0; }}
  .fg label {{ display: block; font-size: 11px; text-transform: uppercase; letter-spacing: .7px; color: var(--muted); margin-bottom: 5px; font-weight: 700; }}
  select, input[type="number"] {{ width: 100%; background: #0B1412; border: 1px solid #2D4A42; color: var(--text); padding: 7px 10px; border-radius: 6px; font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 18px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-left: 4px solid var(--em); border-radius: 10px; padding: 14px 16px; }}
  .kpi.blue {{ border-left-color: var(--blue); }}
  .kpi.amber {{ border-left-color: var(--amber); }}
  .kpi.teal {{ border-left-color: var(--teal); }}
  .kpi-lbl {{ font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .7px; font-weight: 700; }}
  .kpi-val {{ font-size: 27px; font-weight: 800; margin: 4px 0 2px; }}
  .kpi-sub {{ font-size: 12px; color: #648279; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.3fr 1fr; gap: 14px; margin-bottom: 14px; }}
  .grid-eq {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px; }}
  .panel h2 {{ font-size: 15px; font-weight: 700; margin-bottom: 4px; }}
  .panel .psub {{ font-size: 12px; color: var(--muted); margin-bottom: 12px; }}
  .bar-row {{ display: grid; grid-template-columns: 165px 1fr 78px; align-items: center; gap: 10px; margin-bottom: 9px; font-size: 12px; }}
  .bar-track {{ background: #1B302B; border-radius: 5px; height: 15px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 5px; background: var(--em); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .5px; }}
  .tab-sec {{ display: none; }}
  .tab-sec.active {{ display: block; }}
  .cm-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }}
  .cm-cell {{ border-radius: 8px; padding: 14px; text-align: center; }}
  .cm-num {{ font-size: 26px; font-weight: 800; }}
  .cm-lbl {{ font-size: 11px; color: #CBD5E1; text-transform: uppercase; }}
  .pred-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px; }}
  footer {{ margin-top: 20px; text-align: center; color: #648279; font-size: 12px; }}
</style>
</head>
<body>
<div class="topbar"></div>
<div class="container">
  <header>
    <div class="brand">
      <div class="badge">RETAIL</div>
      <div>
        <h1>Supermarket Sales Analysis Dashboard</h1>
        <div class="subtitle">Data Cleaning • Exploratory Analysis • Prediction Models • Live Basket Predictor</div>
      </div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" data-tab="overview">Sales Explorer</button>
      <button class="tab-btn" data-tab="models">Prediction Models</button>
      <button class="tab-btn" data-tab="predictor">Live Predictor</button>
    </div>
  </header>

  <section id="tab-overview" class="tab-sec active">
    <div class="filters">
      <div class="fg"><label>Branch City</label><select id="f-city"><option value="ALL">All Cities</option><option>Yangon</option><option>Mandalay</option><option>Naypyitaw</option></select></div>
      <div class="fg"><label>Customer Type</label><select id="f-cust"><option value="ALL">All Customers</option><option>Member</option><option>Normal</option></select></div>
      <div class="fg"><label>Payment Method</label><select id="f-pay"><option value="ALL">All Methods</option><option>Ewallet</option><option>Cash</option><option>Credit card</option></select></div>
      <div class="fg"><label>Product Line</label><select id="f-pl"><option value="ALL">All Product Lines</option></select></div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="kpi-lbl">Transactions</div><div class="kpi-val" id="k-tx">-</div><div class="kpi-sub" id="k-tx-sub">-</div></div>
      <div class="kpi"><div class="kpi-lbl">Total Revenue</div><div class="kpi-val" id="k-rev">-</div><div class="kpi-sub" id="k-prof">-</div></div>
      <div class="kpi blue"><div class="kpi-lbl">Avg Basket Value</div><div class="kpi-val" id="k-bask">-</div><div class="kpi-sub" id="k-hv">-</div></div>
      <div class="kpi amber"><div class="kpi-lbl">Units Sold</div><div class="kpi-val" id="k-units">-</div><div class="kpi-sub">Total items purchased</div></div>
      <div class="kpi teal"><div class="kpi-lbl">Avg Rating</div><div class="kpi-val" id="k-rate">-</div><div class="kpi-sub">Out of 10.0</div></div>
    </div>

    <div class="grid-2">
      <div class="panel"><h2>Monthly Revenue Trend (2025)</h2><div class="psub">Total revenue ($) across Jan–Dec</div><div id="c-month"></div></div>
      <div class="panel"><h2>Revenue by Branch (City)</h2><div class="psub">Sales contribution per store location</div><div id="c-city"></div></div>
    </div>
    <div class="grid-eq">
      <div class="panel"><h2>Revenue by Product Line</h2><div class="psub">Category sales totals (USD)</div><div id="c-pl"></div></div>
      <div class="panel"><h2>Revenue by Payment Method</h2><div class="psub">Channel share in current selection</div><div id="c-pay"></div></div>
    </div>
  </section>

  <section id="tab-models" class="tab-sec">
    <div style="height:16px;"></div>
    <div class="grid-eq">
      <div class="panel">
        <h2>Regression (Predict Transaction Total $)</h2>
        <div class="psub">80/20 Split • 15 pre-quantity features (no leakage)</div>
        <table id="t-reg"><thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>R²</th></tr></thead><tbody></tbody></table>
      </div>
      <div class="panel">
        <h2>Classification (High-Value Order ≥ $400)</h2>
        <div class="psub">Predicts large checkout baskets before scanning qty</div>
        <table id="t-cls"><thead><tr><th>Model</th><th>Acc</th><th>Prec</th><th>Rec</th><th>F1</th></tr></thead><tbody></tbody></table>
      </div>
    </div>
    <div class="grid-2">
      <div class="panel"><h2>Top Predictive Features (Ridge)</h2><div class="psub">Standardized impact on expected transaction total ($)</div><div id="c-feats"></div></div>
      <div class="panel"><h2>Confusion Matrix (Logistic Regression)</h2><div class="psub">Test set evaluation (n = 300)</div><div class="cm-grid" id="cm-box"></div></div>
    </div>
    <div class="panel">
      <h2>K-Means Basket Segments (k = 4)</h2>
      <div class="psub">Customer basket clustering by unit price, quantity, total & rating</div>
      <table id="t-clusters"><thead><tr><th>Segment</th><th>Count</th><th>Avg Total</th><th>Avg Price</th><th>Avg Qty</th><th>Rating</th><th>Member %</th><th>Top Product</th></tr></thead><tbody></tbody></table>
    </div>
  </section>

  <section id="tab-predictor" class="tab-sec">
    <div style="height:16px;"></div>
    <div class="panel">
      <h2>Live Basket Value & High-Value Order Predictor</h2>
      <div class="psub">Runs the trained Ridge Regression & Logistic Regression models directly in your browser</div>
      <div class="pred-grid">
        <div class="fg"><label>Unit Price ($)</label><input type="number" id="p-price" value="68" min="5" max="120"></div>
        <div class="fg"><label>Product Line</label><select id="p-pl"></select></div>
        <div class="fg"><label>Branch City</label><select id="p-city"><option>Yangon</option><option>Mandalay</option><option>Naypyitaw</option></select></div>
        <div class="fg"><label>Customer Type</label><select id="p-cust"><option>Member</option><option>Normal</option></select></div>
        <div class="fg"><label>Gender</label><select id="p-gen"><option>Female</option><option>Male</option></select></div>
        <div class="fg"><label>Payment Method</label><select id="p-pay"><option>Ewallet</option><option>Cash</option><option>Credit card</option></select></div>
        <div class="fg"><label>Store Hour (10–20)</label><input type="number" id="p-hour" value="14" min="10" max="20"></div>
        <div class="fg"><label>Weekend?</label><select id="p-wknd"><option value="1">Yes</option><option value="0">No</option></select></div>
        <div class="fg"><label>Q4 Holiday Season?</label><select id="p-q4"><option value="0">No</option><option value="1">Yes</option></select></div>
      </div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;">
        <div class="kpi"><div class="kpi-lbl">Predicted Bill Total</div><div class="kpi-val" id="pr-tot">-</div><div class="kpi-sub">Ridge Regression</div></div>
        <div class="kpi blue"><div class="kpi-lbl">High-Value Prob (≥$400)</div><div class="kpi-val" id="pr-prob">-</div><div class="kpi-sub">Logistic Classifier</div></div>
        <div class="kpi" id="pr-vcard"><div class="kpi-lbl">Verdict</div><div class="kpi-val" id="pr-verd" style="font-size:19px;padding-top:6px;">-</div><div class="kpi-sub">Threshold: 50%</div></div>
      </div>
    </div>
  </section>

  <footer>Supermarket Sales Analysis • Self-contained HTML Dashboard • Synthetic Sample Dataset (n=1,500)</footer>
</div>

<script>
const DATA = {payload};
const recs = DATA.records;
const pls = [...new Set(recs.map(r => r["Product line"]))].sort();
['f-pl','p-pl'].forEach(id => {{
  const el = document.getElementById(id);
  pls.forEach(p => {{ const o = document.createElement('option'); o.value = p; o.textContent = p; el.appendChild(o); }});
}});

function sumMap(arr, key) {{
  const m = {{}};
  arr.forEach(r => {{ m[r[key]] = (m[r[key]] || 0) + r.Total; }});
  return Object.entries(m).sort((a,b) => b[1]-a[1]);
}}

function renderBars(elId, pairs, color) {{
  const el = document.getElementById(elId);
  if (!pairs.length) {{ el.innerHTML = '<div style="color:#648279">No data</div>'; return; }}
  const mx = pairs[0][1];
  el.innerHTML = pairs.map(([k, v]) => `
    <div class="bar-row">
      <div style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="${{k}}">${{k}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{(v/mx*100).toFixed(1)}}%;background:${{color}}"></div></div>
      <div style="text-align:right;font-weight:700">$${{Math.round(v).toLocaleString('en-US')}}</div>
    </div>`).join('');
}}

function renderMonthSVG(arr) {{
  const names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const vals = names.map((_, i) => arr.filter(r => r.Month === i + 1).reduce((a,r) => a + r.Total, 0));
  const mx = Math.max(1000, ...vals) * 1.15;
  const W=660, H=245, L=52, R=16, T=16, B=28, pw=W-L-R, ph=H-T-B;
  const xp = i => L + pw * i / 11;
  const yp = v => T + ph - ph * v / mx;
  const d = vals.map((v,i) => `${{i===0?'M':'L'}}${{xp(i).toFixed(1)}},${{yp(v).toFixed(1)}}`).join(' ');
  let grid = '';
  for (let g=0; g<=4; g++) {{
    const val = mx*g/4, yy = yp(val);
    grid += `<line x1="${{L}}" y1="${{yy}}" x2="${{W-R}}" y2="${{yy}}" stroke="#223832"/>`;
    grid += `<text x="${{L-8}}" y="${{yy+4}}" fill="#94B3A9" font-size="10" text-anchor="end">$${{(val/1000).toFixed(0)}}K</text>`;
  }}
  const xlabels = names.map((n,i) => `<text x="${{xp(i)}}" y="${{H-8}}" fill="#94B3A9" font-size="10" text-anchor="middle">${{n}}</text>`).join('');
  const dots = vals.map((v,i) => `<circle cx="${{xp(i)}}" cy="${{yp(v)}}" r="3.5" fill="#10B981"><title>${{names[i]}}: $${{Math.round(v).toLocaleString('en-US')}}</title></circle>`).join('');
  document.getElementById('c-month').innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}" style="width:100%;height:auto;">${{grid}}<path d="${{d}}" fill="none" stroke="#10B981" stroke-width="2.8"/>${{dots}}${{xlabels}}</svg>`;
}}

function updateOverview() {{
  const c = document.getElementById('f-city').value;
  const cu = document.getElementById('f-cust').value;
  const py = document.getElementById('f-pay').value;
  const pl = document.getElementById('f-pl').value;
  const arr = recs.filter(r =>
    (c==='ALL'||r.City===c) && (cu==='ALL'||r["Customer type"]===cu) &&
    (py==='ALL'||r.Payment===py) && (pl==='ALL'||r["Product line"]===pl)
  );
  const n = arr.length;
  const rev = arr.reduce((a,r)=>a+r.Total, 0);
  const prof = arr.reduce((a,r)=>a+r["gross income"], 0);
  const units = arr.reduce((a,r)=>a+r.Quantity, 0);
  const avgR = n ? arr.reduce((a,r)=>a+r.Rating, 0)/n : 0;
  const hv = n ? arr.filter(r=>r.IsHighValue===1).length/n*100 : 0;
  document.getElementById('k-tx').textContent = n.toLocaleString('en-US');
  document.getElementById('k-tx-sub').textContent = `${{recs.length.toLocaleString('en-US')}} total`;
  document.getElementById('k-rev').textContent = `$${{Math.round(rev).toLocaleString('en-US')}}`;
  document.getElementById('k-prof').textContent = `Profit: $${{Math.round(prof).toLocaleString('en-US')}}`;
  document.getElementById('k-bask').textContent = `$${{n?(rev/n).toFixed(2):'0.00'}}`;
  document.getElementById('k-hv').textContent = `High-Value: ${{hv.toFixed(1)}}%`;
  document.getElementById('k-units').textContent = units.toLocaleString('en-US');
  document.getElementById('k-rate').textContent = `${{avgR.toFixed(2)}}`;
  renderMonthSVG(arr);
  renderBars('c-city', sumMap(arr, 'City'), '#10B981');
  renderBars('c-pl', sumMap(arr, 'Product line'), '#14B8A6');
  renderBars('c-pay', sumMap(arr, 'Payment'), '#F59E0B');
}}

function renderModelsTab() {{
  const m = DATA.models;
  document.querySelector('#t-reg tbody').innerHTML = m.regression.map(r =>
    `<tr><td><b>${{r.model}}</b></td><td>$${{r.rmse.toFixed(2)}}</td><td>$${{r.mae.toFixed(2)}}</td><td style="color:${{r.r2>0.3?'#10B981':'#94B3A9'}};font-weight:700">${{r.r2.toFixed(4)}}</td></tr>`
  ).join('');
  document.querySelector('#t-cls tbody').innerHTML = m.classification.map(r =>
    `<tr><td><b>${{r.model}}</b></td><td>${{r.accuracy.toFixed(3)}}</td><td>${{r.precision.toFixed(3)}}</td><td>${{r.recall.toFixed(3)}}</td><td style="color:#10B981;font-weight:700">${{r.f1.toFixed(3)}}</td></tr>`
  ).join('');
  const mx = Math.max(...m.top_features.map(f=>f.abs_weight));
  document.getElementById('c-feats').innerHTML = m.top_features.map(f =>
    `<div class="bar-row" style="grid-template-columns:185px 1fr 64px;">
      <div>${{f.feature}}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${{(f.abs_weight/mx*100).toFixed(1)}}%;background:${{f.weight>=0?'#10B981':'#F43F5E'}}"></div></div>
      <div style="text-align:right;font-weight:700;color:${{f.weight>=0?'#10B981':'#F43F5E'}}">${{f.weight>=0?'+':''}}${{f.weight.toFixed(1)}}</div>
    </div>`
  ).join('');
  const cm = m.classification[0].confusion_matrix;
  document.getElementById('cm-box').innerHTML = `
    <div class="cm-cell" style="background:#0C4A6E"><div class="cm-num">${{cm.tn}}</div><div class="cm-lbl">True Negative</div></div>
    <div class="cm-cell" style="background:#7F1D1D"><div class="cm-num">${{cm.fp}}</div><div class="cm-lbl">False Positive</div></div>
    <div class="cm-cell" style="background:#7F1D1D"><div class="cm-num">${{cm.fn}}</div><div class="cm-lbl">False Negative</div></div>
    <div class="cm-cell" style="background:#065F46"><div class="cm-num">${{cm.tp}}</div><div class="cm-lbl">True Positive</div></div>`;
  document.querySelector('#t-clusters tbody').innerHTML = m.clusters.map(c =>
    `<tr><td><b>${{c.name}}</b></td><td>${{c.count}}</td><td>$${{c.avg_total.toFixed(2)}}</td><td>$${{c.avg_unit_price.toFixed(2)}}</td><td>${{c.avg_qty}}</td><td>${{c.avg_rating}}</td><td>${{c.member_pct}}%</td><td>${{c.top_product}}</td></tr>`
  ).join('');
}}

function runPred() {{
  const w = DATA.weights;
  const price = Number(document.getElementById('p-price').value);
  const pl = document.getElementById('p-pl').value;
  const city = document.getElementById('p-city').value;
  const cust = document.getElementById('p-cust').value;
  const gen = document.getElementById('p-gen').value;
  const pay = document.getElementById('p-pay').value;
  const hour = Number(document.getElementById('p-hour').value);
  const wknd = Number(document.getElementById('p-wknd').value);
  const q4 = Number(document.getElementById('p-q4').value);
  const br = w.meta.branch_map[city] || 'A';
  const x = [price, cust==='Member'?1:0, gen==='Female'?1:0, br==='B'?1:0, br==='C'?1:0, pay==='Ewallet'?1:0, pay==='Cash'?1:0, wknd, q4, hour];
  w.meta.product_lines.slice(0,-1).forEach(p => x.push(pl===p?1:0));
  let tot = w.ridge_intercept, logit = w.logistic_intercept;
  for (let i=0;i<x.length;i++) {{
    const xs = (x[i]-w.scaler_mean[i])/w.scaler_std[i];
    tot += xs*w.ridge_weights[i]; logit += xs*w.logistic_weights[i];
  }}
  tot = Math.max(10, Math.min(1200, tot));
  const prob = 1/(1+Math.exp(-Math.max(-35, Math.min(35, logit))));
  const hv = prob >= 0.5;
  document.getElementById('pr-tot').textContent = `$${{tot.toFixed(2)}}`;
  document.getElementById('pr-prob').textContent = `${{(prob*100).toFixed(1)}}%`;
  document.getElementById('pr-verd').textContent = hv ? 'HIGH-VALUE (≥$400)' : 'STANDARD (<$400)';
  document.getElementById('pr-verd').style.color = hv ? '#10B981' : '#F59E0B';
  document.getElementById('pr-vcard').style.borderLeftColor = hv ? '#10B981' : '#F59E0B';
}}

['f-city','f-cust','f-pay','f-pl'].forEach(id => document.getElementById(id).addEventListener('change', updateOverview));
['p-price','p-pl','p-city','p-cust','p-gen','p-pay','p-hour','p-wknd','p-q4'].forEach(id => document.getElementById(id).addEventListener('input', runPred));
document.querySelectorAll('.tab-btn').forEach(btn => btn.addEventListener('click', () => {{
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));
  document.querySelectorAll('.tab-sec').forEach(s=>s.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('tab-'+btn.dataset.tab).classList.add('active');
}}));

updateOverview(); renderModelsTab(); runPred();
</script>
</body>
</html>"""
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    return OUT_HTML


def main() -> None:
    p = build_html_dashboard()
    print(f"Built standalone HTML dashboard: {p} ({os.path.getsize(p)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
