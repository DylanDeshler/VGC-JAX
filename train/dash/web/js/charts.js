// Chart helpers over ECharts (global `echarts`, vendored): theme tokens, run colours, x-axis mapping, EMA,
// small-multiple line panels (raw faint + EMA, resume markers, synced crosshair / zoom), sparklines, table toggle.

export const hasECharts = () => typeof window.echarts !== 'undefined';

export function tokens() {
  const cs = getComputedStyle(document.documentElement);
  const v = (n) => cs.getPropertyValue(n).trim();
  return {
    surface: v('--surface'), text: v('--text'), text2: v('--text-2'), grid: v('--grid'), axis: v('--axis'),
    ref: v('--ref'), series: [1, 2, 3, 4, 5, 6, 7, 8].map((i) => v(`--s${i}`)),
    rawAlpha: parseFloat(v('--raw-alpha')) || 0.25, bandAlpha: parseFloat(v('--band-alpha')) || 0.18,
    seq: [v('--seq-lo'), v('--seq-mid'), v('--seq-hi')], div: [v('--div-neg'), v('--div-mid'), v('--div-pos')],
  };
}

// Colour follows the run (stable hash of its id -> one of the 8 categorical slots), never its row position.
export function runSlot(id) {
  let h = 2166136261;
  for (const c of id) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); }
  return (h >>> 0) % 8;
}
export const runColor = (id) => tokens().series[runSlot(id)];

export function ema(values, s) {
  const out = new Array(values.length);
  let acc = 0, w = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (v != null && Number.isFinite(v)) { acc = s * acc + (1 - s) * v; w = s * w + (1 - s); }
    out[i] = w > 0 ? acc / w : null;
  }
  return out;
}

export function fmtNum(v, digits = 3) {
  if (v == null || !Number.isFinite(v)) return '–';
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e5 || a < 1e-3)) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toLocaleString(undefined, { maximumFractionDigits: 6 });
}

// ---- x axis: update / env steps / train hours / wall clock. Lines that lack the field (eval lines, Elo curve
// points) are placed by their update through the metric lines (linear interpolation).
export const X_LABEL = { update: 'update', env_steps: 'env steps', train_hours: 'train hours', wall: 'wall clock' };

export function makeX(mode, metrics) {
  const field = { update: 'update', env_steps: 'env_steps', train_hours: 'train_hours', wall: 'ts' }[mode];
  const pts = metrics.filter((r) => Number.isFinite(r.update) && Number.isFinite(r[field]))
    .map((r) => [r.update, mode === 'wall' ? r[field] * 1000 : r[field]]);
  function fromUpdate(u) {
    if (mode === 'update') return u;
    if (!pts.length || !Number.isFinite(u)) return null;
    let lo = 0, hi = pts.length - 1;
    if (u <= pts[0][0]) return pts[0][1];
    if (u >= pts[hi][0]) return pts[hi][1];
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (pts[m][0] <= u) lo = m; else hi = m; }
    const [u0, x0] = pts[lo], [u1, x1] = pts[hi];
    return u1 === u0 ? x0 : x0 + (x1 - x0) * (u - u0) / (u1 - u0);
  }
  function of(r) {
    if (mode === 'update') return r.update;
    const v = r[field];
    if (Number.isFinite(v)) return mode === 'wall' ? v * 1000 : v;
    return fromUpdate(r.update);
  }
  return { mode, of, fromUpdate, type: mode === 'wall' ? 'time' : 'value', label: X_LABEL[mode] };
}

// [[x, y]] of the records with a finite `key`; a [x, null] gap between sessions breaks the line (resume).
export function seriesRows(records, key, x) {
  const out = [];
  let seg = null;
  for (const r of records) {
    const y = r[key];
    if (y == null || !Number.isFinite(y)) continue;
    const xv = x.of(r);
    if (xv == null) continue;
    if (seg != null && r._seg !== seg) out.push([xv, null]);
    seg = r._seg;
    out.push([xv, y]);
  }
  return out;
}

// ---- chart registry (dispose on page change, resize on window resize)
const live = new Set();
export function disposeAll() {
  for (const c of live) c.dispose();
  live.clear();
}
window.addEventListener('resize', () => { for (const c of live) c.resize(); });

function init(el, group) {
  const c = window.echarts.init(el, null, { renderer: 'canvas' });
  if (group) { c.group = group; window.echarts.connect(group); }
  live.add(c);
  return c;
}

function baseOption(t, x, opts = {}) {
  const xFmt = x.type === 'time' ? undefined : (v) => fmtNum(v, 4);
  return {
    animation: false,
    textStyle: { fontFamily: 'system-ui, -apple-system, "Segoe UI", sans-serif' },
    grid: { left: 52, right: 14, top: opts.top ?? 10, bottom: opts.bottom ?? 24, containLabel: false },
    tooltip: {
      trigger: 'axis', confine: true, backgroundColor: t.surface, borderColor: t.axis, textStyle: { color: t.text, fontSize: 12 },
      axisPointer: { type: 'line', lineStyle: { color: t.text2, width: 1 } },
      formatter: (params) => {
        const ps = (Array.isArray(params) ? params : [params]).filter((p) => p.value?.[1] != null && !p.seriesName.startsWith('_'));
        if (!ps.length) return '';
        const xv = ps[0].value[0];
        const head = x.type === 'time' ? new Date(xv).toLocaleString() : `${x.label} ${fmtNum(xv, 6)}`;
        return `<div style="color:${t.text2}">${head}</div>` + ps.map((p) => `${opts.marker ? opts.marker(p) : p.marker}${p.seriesName} <b>${fmtNum(p.value[1], 4)}</b>`).join('<br>');
      },
    },
    axisPointer: { link: [{ xAxisIndex: 'all' }] },
    xAxis: {
      type: x.type, min: 'dataMin', max: 'dataMax', axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false },
      axisLabel: { color: t.text2, fontSize: 11, hideOverlap: true, formatter: xFmt }, splitLine: { show: false },
      name: opts.xName ? x.label : '', nameLocation: 'end', nameGap: 4, nameTextStyle: { color: t.text2, fontSize: 11, verticalAlign: 'top', padding: [8, 0, 0, 0] },
    },
    yAxis: {
      type: opts.yLog ? 'log' : 'value', scale: true, axisLine: { show: false }, axisTick: { show: false },
      axisLabel: { color: t.text2, fontSize: 11, formatter: (v) => fmtNum(v, 3) },
      splitLine: { lineStyle: { color: t.grid, width: 1 } }, name: opts.yName || '', nameTextStyle: { color: t.text2, fontSize: 11 },
    },
    dataZoom: [{ type: 'inside', xAxisIndex: 0, filterMode: 'none' }],
  };
}

// Tooltip line swatch as the line is drawn: kind 'raw' = thin and faint (--raw-alpha), 'ema' = thick and solid,
// 'plain' = a raw line drawn alone (smoothing off: thin, solid).
export function lineSwatch(color, kind, t = tokens()) {
  const [w, a] = { raw: [1, t.rawAlpha], ema: [3, 1] }[kind] || [2, 1];
  return `<span style="display:inline-block;width:16px;height:0;border-top:${w}px solid ${color};opacity:${a};` +
    'vertical-align:middle;margin-right:5px"></span>';
}

// Evaluation markers: faint dotted verticals (thinned to at most `max` so dense eval schedules stay readable).
export function thin(xs, max = 40) {
  if (xs.length <= max) return xs;
  const step = Math.ceil(xs.length / max);
  return xs.filter((_, i) => i % step === 0 || i === xs.length - 1);
}

// markLine items: resume markers (thin solid verticals), eval markers (faint dotted verticals) and reference levels
// (dashed horizontals), each styled.
function markItems(t, resumeXs, refLines, evalXs = []) {
  return [
    ...thin(evalXs).map((x) => ({ xAxis: x, lineStyle: { color: t.text2, width: 1, type: 'dotted', opacity: 0.35 },
      label: { show: false } })),
    ...resumeXs.map((x) => ({ xAxis: x, lineStyle: { color: t.text2, width: 1, type: 'solid', opacity: 0.6 },
      label: { formatter: 'resume', color: t.text2, fontSize: 10, position: 'insideEndTop' } })),
    ...refLines.map((r) => ({ yAxis: r.y, lineStyle: { color: t.ref, type: r.dotted ? 'dotted' : 'dashed', width: 1.2 },
      label: { formatter: r.label, color: t.text2, fontSize: 10, position: r.labelPos || 'insideEndTop' } })),
  ];
}

// A small-multiple panel. series: [{name, rows: [[x, y], ...], color}] (one series = run colour, raw faint + EMA;
// legends: ui.js rawEmaKey / metricPanel draw the raw swatch thin + faint and the EMA swatch thick + solid);
// refLines: [{y, label}] dashed horizontal references; resumeXs: x of each resume.
export function linePanel(el, { series, smoothing, x, group, refLines = [], resumeXs = [], evalXs = [], yLog = false, xName = false, yMin, yMax }) {
  const t = tokens();
  const c = init(el, group);
  const rawIdx = new Set();                 // tooltip swatches: raw thin + faint, EMA thick + solid (as drawn)
  const opt = baseOption(t, x, { yLog, xName, marker: (p) => lineSwatch(p.color, smoothing > 0 ? (rawIdx.has(p.seriesIndex) ? 'raw' : 'ema') : 'plain', t) });
  if (yMin != null) opt.yAxis.min = yMin;
  if (yMax != null) opt.yAxis.max = yMax;
  opt.series = [];
  series.forEach((s, i) => {
    rawIdx.add(opt.series.length);
    const ys = s.rows.map((p) => p[1]);
    const sm = ema(ys, smoothing);
    const multi = series.length > 1;
    opt.series.push({
      name: multi ? `${s.name} (raw)` : 'raw', type: 'line', data: s.rows, showSymbol: false, symbol: 'none',
      sampling: 'lttb', lineStyle: { width: 1, opacity: smoothing > 0 ? t.rawAlpha : 1 }, color: s.color,
      emphasis: { disabled: true }, z: 1,
    });
    if (smoothing > 0) {
      opt.series.push({
        name: multi ? s.name : 'EMA', type: 'line', data: s.rows.map((p, j) => [p[0], p[1] == null ? null : sm[j]]), showSymbol: false,
        symbol: 'none', sampling: 'lttb', lineStyle: { width: 2 }, color: s.color, emphasis: { disabled: true }, z: 2,
      });
    }
    if (i === 0) {
      const items = markItems(t, resumeXs, refLines, evalXs);
      if (items.length) opt.series[opt.series.length - 1].markLine = { silent: true, symbol: 'none', animation: false, data: items };
    }
  });
  if (refLines.length && !yLog) {
    // an invisible series at the reference levels keeps them inside ECharts' own (tidy) y extent
    const x0 = series.flatMap((sr) => sr.rows.map((p) => p[0])).find((v) => v != null);
    if (x0 != null) {
      opt.series.push({ name: '_ref', type: 'line', data: refLines.map((r) => [x0, r.y]), symbol: 'none',
        lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false }, z: 0 });
    }
  }
  c.setOption(opt);
  return c;
}

// Elo hero: snapshot ratings from the latest fit with a ±1.96 SE band, dashed bot reference lines,
// stale train_log eval/elo values faint, resume markers.
export function eloHero(el, { curve, x, color, bots, stale = [], resumeXs = [], group }) {
  const t = tokens();
  const c = init(el, group);
  const opt = baseOption(t, x, { top: 16, bottom: 26 });
  const pts = curve.map((p) => ({ x: x.fromUpdate(p.update), ...p })).filter((p) => p.x != null);
  const half = (p) => 1.96 * (p.se ?? 0);
  opt.tooltip.formatter = (params) => {
    const i = params[0]?.dataIndex;
    const sn = params.find((p) => p.seriesName === 'snapshot');
    if (!sn) return '';
    const p = pts[sn.dataIndex ?? i];
    return `update ${p.update}<br>Elo <b>${fmtNum(p.elo, 4)}</b> ± ${fmtNum(1.96 * (p.se ?? 0), 3)} (95%)`;
  };
  opt.series = [
    // the SE band as one polygon (upper edge forward, lower edge back); a custom series, as ECharts stacking on a
    // value x axis would stack x
    { name: '±1.96 SE', type: 'custom', silent: true, tooltip: { show: false }, clip: true, z: 1,
      data: pts.map((p) => [p.x, p.elo + half(p), p.elo - half(p)]), encode: { x: 0, y: [1, 2] },
      renderItem: (params, api) => {
        if (params.dataIndex !== 0 || pts.length < 2) return null;
        const up = pts.map((p) => api.coord([p.x, p.elo + half(p)]));
        const dn = pts.map((p) => api.coord([p.x, p.elo - half(p)])).reverse();
        return { type: 'polygon', shape: { points: up.concat(dn) }, style: { fill: color, opacity: t.bandAlpha } };
      } },
    { name: 'snapshot', type: 'line', data: pts.map((p) => [p.x, p.elo]), color, lineStyle: { width: 2 }, symbol: 'circle',
      symbolSize: 8, itemStyle: { borderColor: t.surface, borderWidth: 2 }, z: 3 },
  ];
  if (stale.length) {
    opt.series.push({ name: 'eval/elo when logged (stale)', type: 'scatter', data: stale.map((s) => [x.of(s), s['eval/elo']]),
      symbolSize: 6, itemStyle: { color: t.text2, opacity: 0.35 }, silent: true, tooltip: { show: false }, z: 1 });
  }
  const marks = markItems(t, resumeXs, Object.entries(bots || {}).map(([name, b]) => (
    { y: b.elo, label: `${name} bot ${fmtNum(b.elo, 4)}`, dotted: name === 'random', labelPos: 'insideStartTop' })));
  if (marks.length) opt.series[1].markLine = { silent: true, symbol: 'none', animation: false, data: marks };
  const lv = Object.values(bots || {}).map((b) => b.elo);
  if (lv.length && pts.length) {   // bot levels inside the y extent (invisible series; the band's custom series counts)
    opt.series.push({ name: '_ref', type: 'line', data: lv.map((y) => [pts[0].x, y]), symbol: 'none',
      lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false }, z: 0 });
  }
  c.setOption(opt);
  return c;
}

// Sparkline as inline SVG (runs table): no axes, last point dotted.
export function sparkSVG(values, color, w = 110, h = 28) {
  const pts = values.filter((p) => Number.isFinite(p[0]) && Number.isFinite(p[1]));
  if (pts.length < 2) return `<span class="muted small">–</span>`;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (v) => 2 + (w - 4) * (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0));
  const sy = (v) => h - 3 - (h - 6) * (y1 === y0 ? 0.5 : (v - y0) / (y1 - y0));
  const d = pts.map((p) => `${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(' ');
  const [lx, ly] = [sx(xs[xs.length - 1]), sy(ys[ys.length - 1])];
  return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="trend">` +
    `<polyline points="${d}" fill="none" stroke="${color}" stroke-width="1.5" stroke-linejoin="round"/>` +
    `<circle cx="${lx}" cy="${ly}" r="2.5" fill="${color}"/></svg>`;
}

// Mini chart for the overview sparkline grid (ECharts so hover still works; shares the page's crosshair group).
export function sparkPanel(el, { rows, color, smoothing, x, group }) {
  const t = tokens();
  const c = init(el, group);
  const ys = ema(rows.map((p) => p[1]), smoothing);
  c.setOption({
    animation: false, grid: { left: 2, right: 2, top: 4, bottom: 4 },
    tooltip: { trigger: 'axis', confine: true, backgroundColor: t.surface, borderColor: t.axis, textStyle: { color: t.text, fontSize: 11 },
      axisPointer: { type: 'line', lineStyle: { color: t.text2 } },
      formatter: (ps) => (Array.isArray(ps) ? ps : [ps]).filter((p) => p.value?.[1] != null)
        .map((p) => `${lineSwatch(color, smoothing > 0 ? (p.seriesIndex === 0 ? 'raw' : 'ema') : 'plain', t)}${p.seriesName} <b>${fmtNum(p.value[1], 4)}</b>`).join('<br>') },
    xAxis: { type: x.type, show: false, min: 'dataMin', max: 'dataMax' },
    yAxis: { type: 'value', show: false, scale: true },
    series: [
      { name: 'raw', type: 'line', data: rows, symbol: 'none', sampling: 'lttb', color, lineStyle: { width: 1, opacity: smoothing > 0 ? t.rawAlpha : 1 } },
      ...(smoothing > 0 ? [{ name: 'EMA', type: 'line', data: rows.map((p, i) => [p[0], p[1] == null ? null : ys[i]]), symbol: 'none', sampling: 'lttb', color, lineStyle: { width: 2 } }] : []),
    ],
  });
  return c;
}

// Table view of a panel's series (accessibility / exact values): the last `n` rows.
export function tableHTML(series, x, n = 200) {
  const xs = new Map();
  series.forEach((s, i) => s.rows.forEach(([xv, y]) => { if (!xs.has(xv)) xs.set(xv, []); xs.get(xv)[i] = y; }));
  const keys = [...xs.keys()].sort((a, b) => a - b).slice(-n).reverse();
  const fx = (v) => (x.type === 'time' ? new Date(v).toLocaleString() : fmtNum(v, 6));
  const head = `<tr><th>${x.label}</th>${series.map((s) => `<th>${s.name}</th>`).join('')}</tr>`;
  const body = keys.map((k) => `<tr><td>${fx(k)}</td>${series.map((_, i) => `<td>${fmtNum(xs.get(k)[i], 5)}</td>`).join('')}</tr>`).join('');
  return `<div class="data-wrap"><table class="data">${head}${body}</table></div>`;
}

// ---------------------------------------------------------------------------------------------------- P2 charts
const tipBase = (t) => ({ confine: true, backgroundColor: t.surface, borderColor: t.axis, textStyle: { color: t.text, fontSize: 12 } });
const axisCommon = (t) => ({ axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false },
  axisLabel: { color: t.text2, fontSize: 11, hideOverlap: true }, nameTextStyle: { color: t.text2, fontSize: 11 } });

// Lines with a shaded interval per series (e.g. win rate ± Wilson 95% CI). series: [{name, color, pts: [{x, y, lo, hi}]}].
// Bands are one polygon per series (custom series), like the Elo SE band.
export function bandPanel(el, { series, x, group, refLines = [], resumeXs = [], evalXs = [], yMin, yMax, digits = 3 }) {
  const t = tokens();
  const c = init(el, group);
  const opt = baseOption(t, x, {});
  if (yMin != null) opt.yAxis.min = yMin;
  if (yMax != null) opt.yAxis.max = yMax;
  opt.series = [];
  const byName = {};
  series.forEach((s, si) => {
    const pts = s.pts.filter((p) => p.x != null && p.y != null && Number.isFinite(p.y));
    byName[s.name] = pts;
    const bp = pts.filter((p) => p.lo != null && p.hi != null);
    opt.series.push({ name: `_band${si}`, type: 'custom', silent: true, tooltip: { show: false }, clip: true, z: 1,
      data: bp.map((p) => [p.x, p.hi, p.lo]), encode: { x: 0, y: [1, 2] },
      renderItem: (params, api) => {
        if (params.dataIndex !== 0 || bp.length < 2) return null;
        const up = bp.map((p) => api.coord([p.x, p.hi]));
        const dn = bp.map((p) => api.coord([p.x, p.lo])).reverse();
        return { type: 'polygon', shape: { points: up.concat(dn) }, style: { fill: s.color, opacity: t.bandAlpha } };
      } });
    opt.series.push({ name: s.name, type: 'line', data: pts.map((p) => [p.x, p.y]), color: s.color, lineStyle: { width: 2 },
      symbol: 'circle', symbolSize: 5, showSymbol: pts.length < 60, z: 3 });
  });
  opt.tooltip.formatter = (params) => {
    const ps = (Array.isArray(params) ? params : [params]).filter((p) => !p.seriesName.startsWith('_') && p.value?.[1] != null);
    if (!ps.length) return '';
    const head = x.type === 'time' ? new Date(ps[0].value[0]).toLocaleString() : `${x.label} ${fmtNum(ps[0].value[0], 6)}`;
    return `<div style="color:${t.text2}">${head}</div>` + ps.map((p) => {
      const q = byName[p.seriesName]?.[p.dataIndex];
      const ci = q && q.lo != null ? ` <span style="color:${t.text2}">[${fmtNum(q.lo, digits)}, ${fmtNum(q.hi, digits)}]</span>` : '';
      const n = q && q.n != null ? ` <span style="color:${t.text2}">n ${fmtNum(q.n, 4)}</span>` : '';
      return `${p.marker}${p.seriesName} <b>${fmtNum(p.value[1], digits)}</b>${ci}${n}`;
    }).join('<br>');
  };
  const items = markItems(t, resumeXs, refLines, evalXs);
  const first = opt.series.find((sr) => sr.type === 'line');
  if (items.length && first) first.markLine = { silent: true, symbol: 'none', animation: false, data: items };
  c.setOption(opt);
  return c;
}

// 100%-stacked area over x. layers: [{name, color, rows: [[x, y]]}] sharing x positions (rows aligned by index).
// Drawn as one polygon per layer between cumulative edges (custom series), plus invisible lines for the tooltip.
// Optional `normalize`: divide each x by the layer sum (else values are used as given, e.g. fractions).
export function stackedAreaPanel(el, { layers, x, group, resumeXs = [], evalXs = [], normalize = true }) {
  const t = tokens();
  const c = init(el, group);
  const opt = baseOption(t, x, {});
  opt.yAxis.min = 0;
  opt.yAxis.max = 1;
  opt.yAxis.scale = false;
  const n = layers[0]?.rows.length || 0;
  const xs = layers[0]?.rows.map((r) => r[0]) || [];
  const vals = layers.map((l) => l.rows.map((r) => (r[1] != null && Number.isFinite(r[1]) ? r[1] : 0)));
  const tot = xs.map((_, i) => vals.reduce((a, v) => a + v[i], 0));
  const frac = vals.map((v) => v.map((y, i) => (normalize ? (tot[i] > 0 ? y / tot[i] : 0) : y)));
  const cum = [];
  let acc = xs.map(() => 0);
  for (const f of frac) { const next = acc.map((a, i) => a + f[i]); cum.push([acc, next]); acc = next; }
  opt.series = [];
  layers.forEach((l, li) => {
    const [lo, hi] = cum[li];
    opt.series.push({ name: `_area${li}`, type: 'custom', silent: true, tooltip: { show: false }, clip: true, z: 1,
      data: xs.map((xv, i) => [xv, hi[i], lo[i]]), encode: { x: 0, y: [1, 2] },
      renderItem: (params, api) => {
        if (params.dataIndex !== 0 || n < 2) return null;
        const up = xs.map((xv, i) => api.coord([xv, hi[i]]));
        const dn = xs.map((xv, i) => api.coord([xv, lo[i]])).reverse();
        return { type: 'polygon', shape: { points: up.concat(dn) },
          style: { fill: l.color, opacity: 0.85, stroke: t.surface, lineWidth: 1 } };
      } });
    opt.series.push({ name: l.name, type: 'line', data: xs.map((xv, i) => [xv, frac[li][i]]), symbol: 'none',
      lineStyle: { opacity: 0 }, color: l.color, z: 0 });
  });
  opt.tooltip.formatter = (params) => {
    const ps = (Array.isArray(params) ? params : [params]).filter((p) => !p.seriesName.startsWith('_') && p.value?.[1] != null);
    if (!ps.length) return '';
    const head = x.type === 'time' ? new Date(ps[0].value[0]).toLocaleString() : `${x.label} ${fmtNum(ps[0].value[0], 6)}`;
    return `<div style="color:${t.text2}">${head}</div>` + ps.slice().reverse().map((p) =>
      `<span style="display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;background:${p.color}"></span>${p.seriesName} <b>${(100 * p.value[1]).toFixed(1)}%</b>`).join('<br>');
  };
  opt.yAxis.axisLabel.formatter = (v) => `${Math.round(v * 100)}%`;
  const items = markItems(t, resumeXs, [], evalXs);
  if (items.length) opt.series[0].markLine = { silent: true, symbol: 'none', animation: false, data: items };
  c.setOption(opt);
  return c;
}

// Heatmap on category axes. cells: [[xi, yi, value, extra?]]; ramp 'div' (diverging, centred on `mid`) or 'seq'.
// tip(cell) -> HTML. xLabels / yLabels: category names.
export function heatmapPanel(el, { xLabels, yLabels, cells, ramp = 'div', min = 0, max = 1, tip, xName = '', yName = '', fmt = (v) => fmtNum(v, 3), yInverse = false, rampText = null }) {
  const t = tokens();
  const c = init(el, null);
  const colors = ramp === 'div' ? t.div : t.seq;
  c.setOption({
    animation: false,
    textStyle: { fontFamily: 'system-ui, -apple-system, "Segoe UI", sans-serif' },
    grid: { left: 70, right: 14, top: 8, bottom: 62 },
    tooltip: { ...tipBase(t), formatter: (p) => (tip ? tip(p.data) : `${xLabels[p.data[0]]} · ${yLabels[p.data[1]]}: <b>${fmt(p.data[2])}</b>`) },
    xAxis: { type: 'category', data: xLabels, ...axisCommon(t), name: xName, nameLocation: 'middle', nameGap: 22, splitArea: { show: false } },
    yAxis: { type: 'category', data: yLabels, inverse: yInverse, ...axisCommon(t), name: yName, nameLocation: 'middle', nameGap: 56, splitArea: { show: false } },
    visualMap: { type: 'continuous', min, max, dimension: 2, orient: 'horizontal', left: 'center', bottom: 0, itemHeight: 140, itemWidth: 10,
      calculable: false, inRange: { color: colors }, ...(rampText ? { text: rampText, showLabel: true } : {}), textStyle: { color: t.text2, fontSize: 11 }, formatter: (v) => fmt(v) },
    series: [{ type: 'heatmap', data: cells, itemStyle: { borderColor: t.surface, borderWidth: cells.length > 2000 ? 0 : 1 },
      emphasis: { itemStyle: { borderColor: t.text, borderWidth: 1 } }, progressive: 0 }],
  });
  return c;
}

// Generic chart from a full ECharts option builder: build(t) -> option (theme tokens passed in). Registered for
// dispose / resize like the others.
export function customPanel(el, build, group = null) {
  const t = tokens();
  const c = init(el, group);
  c.setOption({ animation: false, textStyle: { fontFamily: 'system-ui, -apple-system, "Segoe UI", sans-serif' }, ...build(t, { tipBase: tipBase(t), axis: axisCommon(t) }) });
  return c;
}
