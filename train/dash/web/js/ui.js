// Shared UI bits: escaping, status pills and alert rows (colour + icon + label), panels, formatting.
import { fmtNum, linePanel, seriesRows, tableHTML } from './charts.js';

export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

const T = '︎'; // text presentation (no emoji glyphs)
const STATUS = {
  live: ['▶' + T, 'live'], compiling: ['⚙' + T, 'compiling'], evaluating: ['◎' + T, 'evaluating'],
  stalled: ['⚠' + T, 'stalled'], finished: ['✓' + T, 'finished'], crashed: ['✕' + T, 'crashed'],
  unknown: ['?', 'unknown'],
};
const LEVEL = { red: ['✕' + T, 'critical'], amber: ['⚠' + T, 'warning'], info: ['ℹ' + T, 'info'] };

export function statusPill(st) {
  const s = st?.status || 'unknown';
  const [ico, label] = STATUS[s] || STATUS.unknown;
  return `<span class="pill st-${esc(s)}" title="${esc(st?.reason || '')}"><span class="ico" aria-hidden="true">${ico}</span>${label}</span>`;
}

export function alertRow(a, withDetail = true) {
  const [ico, label] = LEVEL[a.level] || LEVEL.info;
  return `<div class="row lv-${esc(a.level)}"><b><span aria-hidden="true">${ico}</span> ${label}: ${esc(a.title)}</b>` +
    (withDetail ? `<span class="muted">${esc(a.detail)}${a.update != null ? ` (update ${a.update})` : ''}</span>` : '') + '</div>';
}

export function ago(sec) {
  if (sec == null || !Number.isFinite(sec)) return '–';
  if (sec < 90) return `${Math.round(sec)} s`;
  if (sec < 5400) return `${Math.round(sec / 60)} min`;
  if (sec < 48 * 3600) return `${(sec / 3600).toFixed(1)} h`;
  return `${(sec / 86400).toFixed(1)} d`;
}

export const pct = (f) => (f == null || !Number.isFinite(f) ? '–' : `${Math.round(100 * f)}%`);

export function tile(k, v, s = '') {
  return `<div class="card tile"><div class="k">${esc(k)}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
}

// A titled small-multiple card; returns {el, chartEl}. The "table" button toggles a data table (exact values).
export function panelCard(parent, title, latest = '') {
  const el = document.createElement('div');
  el.className = 'card panel';
  el.innerHTML = `<div class="ptitle"><span>${esc(title)}</span><span><span class="latest">${latest}</span> ` +
    `<button class="table-toggle" type="button" title="show values as a table">table</button></span></div><div class="chart"></div>`;
  parent.appendChild(el);
  return { el, chartEl: el.querySelector('.chart') };
}

export const NOT_LOGGED = 'not logged in this run';
export function notLogged(chartEl, what = '') {
  chartEl.style.height = 'auto';
  chartEl.innerHTML = `<p class="muted small notlogged">${NOT_LOGGED}${what ? ` (${esc(what)})` : ''}</p>`;
}

// Wire a card's "table" button to swap the chart for an HTML table (html() is built lazily on first toggle).
export function withTable(el, chartEl, html) {
  const btn = el.querySelector('.table-toggle');
  btn.addEventListener('click', () => {
    const tb = el.querySelector('.data-wrap');
    if (tb) { tb.remove(); chartEl.style.display = ''; btn.textContent = 'table'; return; }
    chartEl.insertAdjacentHTML('afterend', `<div class="data-wrap">${html()}</div>`);
    chartEl.style.display = 'none';
    btn.textContent = 'chart';
  });
}

// Plain HTML table: head = [labels], rows = [[cells]] (cells already formatted / escaped).
export function simpleTable(head, rows, cls = 'data') {
  return `<table class="${cls}"><tr>${head.map((h) => `<th>${esc(h)}</th>`).join('')}</tr>` +
    rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join('')}</tr>`).join('') + '</table>';
}

// A card with a title, an optional legend and a chart area; table(): HTML for the table toggle.
export function chartCard(parent, { title, latest = '', legend = null, table = null, height = null, wide = false }) {
  const { el, chartEl } = panelCard(parent, title, latest);
  if (wide) el.classList.add('wide');
  if (height) chartEl.style.height = `${height}px`;
  if (legend && legend.length) {
    const lg = document.createElement('div');
    lg.className = 'legend';
    lg.innerHTML = legend.map((l) => `<span><span class="sw ${l.kind || ''}" style="${l.kind === 'box' ? `background:${l.color}` : `border-color:${l.color}`}"></span>${esc(l.name)}</span>`).join('');
    el.insertBefore(lg, chartEl);
  }
  if (table) withTable(el, chartEl, table);
  else el.querySelector('.table-toggle').remove();
  return { el, chartEl };
}

// Key for panels that draw each series twice (charts.js linePanel / sparkPanel): the raw swatch is thin and faint like
// the raw line (--raw-alpha, per theme), the EMA swatch thick and solid like the smoothed line.
export function rawEmaKey(color, raw = 'raw (faint)', ema = 'EMA (solid)') {
  return `<span><span class="sw raw" style="border-color:${color}"></span>${esc(raw)}</span>` +
    `<span><span class="sw ema" style="border-color:${color}"></span>${esc(ema)}</span>`;
}

export const has = (rows, key) => rows.some((r) => r[key] != null);

// Panel of metric(s) from log rows: specs = [{key, name?, color}], plus optional reference lines.
export function metricPanel(parent, { title, specs, rows, x, ctx, refLines = [], yLog = false, yMin, yMax, evalMarks = true }) {
  const series = specs.map((s) => ({
    name: s.name || s.key, color: s.color,
    rows: seriesRows(rows, s.key, x),
  }));
  const last = series.length === 1 && series[0].rows.length ? fmtNum(series[0].rows[series[0].rows.length - 1][1], 4) : '';  // last row is never a gap
  const { el, chartEl } = panelCard(parent, title, last ? `latest ${last}` : '');
  if (!series.some((s) => s.rows.length)) {
    if (!specs.some((s) => rows.some((r) => s.key in r))) notLogged(chartEl);
    else chartEl.innerHTML = '<p class="muted small" style="padding:8px">no data</p>';
    return;
  }
  // legend: each series by colour (its EMA swatch: thick, solid) and the raw / EMA key (raw: thin, faint)
  const smooth = ctx.state.smoothing > 0;
  const lgHTML = series.length > 1
    ? series.map((s) => `<span><span class="sw ${smooth ? 'ema' : ''}" style="border-color:${s.color}"></span>${esc(s.name)}</span>`).join('') +
      (smooth ? `<span class="keysep">${rawEmaKey('var(--text-2)')}</span>` : '')
    : smooth ? rawEmaKey(series[0].color) : '';
  if (lgHTML) {
    const lg = document.createElement('div');
    lg.className = 'legend';
    lg.innerHTML = lgHTML;
    el.insertBefore(lg, chartEl);
  }
  linePanel(chartEl, { series, smoothing: ctx.state.smoothing, x, group: ctx.group, refLines, resumeXs: ctx.resumeXs,
    evalXs: evalMarks ? (ctx.evalXs || []) : [], yLog, yMin, yMax });
  const btn = el.querySelector('.table-toggle');
  btn.addEventListener('click', () => {
    let tb = el.querySelector('.data-wrap');
    if (tb) { tb.remove(); chartEl.style.display = ''; btn.textContent = 'table'; return; }
    chartEl.insertAdjacentHTML('afterend', tableHTML(series, x));
    chartEl.style.display = 'none';
    btn.textContent = 'chart';
  });
}
