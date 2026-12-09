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
        return `<div style="color:${t.text2}">${head}</div>` + ps.map((p) => `${p.marker}${p.seriesName} <b>${fmtNum(p.value[1], 4)}</b>`).join('<br>');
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

// markLine items: resume markers (thin solid verticals) and reference levels (dashed horizontals), each styled.
function markItems(t, resumeXs, refLines) {
  return [
    ...resumeXs.map((x) => ({ xAxis: x, lineStyle: { color: t.text2, width: 1, type: 'solid', opacity: 0.6 },
      label: { formatter: 'resume', color: t.text2, fontSize: 10, position: 'insideEndTop' } })),
    ...refLines.map((r) => ({ yAxis: r.y, lineStyle: { color: t.ref, type: r.dotted ? 'dotted' : 'dashed', width: 1.2 },
      label: { formatter: r.label, color: t.text2, fontSize: 10, position: r.labelPos || 'insideEndTop' } })),
  ];
}

// A small-multiple panel. series: [{name, rows: [[x, y], ...], color}] (one series = run colour, raw faint + EMA);
// refLines: [{y, label}] dashed horizontal references; resumeXs: x of each resume.
export function linePanel(el, { series, smoothing, x, group, refLines = [], resumeXs = [], yLog = false, xName = false }) {
  const t = tokens();
  const c = init(el, group);
  const opt = baseOption(t, x, { yLog, xName });
  opt.series = [];
  series.forEach((s, i) => {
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
      const items = markItems(t, resumeXs, refLines);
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
      axisPointer: { type: 'line', lineStyle: { color: t.text2 } }, valueFormatter: (v) => fmtNum(v, 4) },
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
