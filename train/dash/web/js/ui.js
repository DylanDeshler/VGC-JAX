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

// Panel of metric(s) from log rows: specs = [{key, name?, color}], plus optional reference lines.
export function metricPanel(parent, { title, specs, rows, x, ctx, refLines = [], yLog = false }) {
  const series = specs.map((s) => ({
    name: s.name || s.key, color: s.color,
    rows: seriesRows(rows, s.key, x),
  }));
  const last = series.length === 1 && series[0].rows.length ? fmtNum(series[0].rows[series[0].rows.length - 1][1], 4) : '';  // last row is never a gap
  const { el, chartEl } = panelCard(parent, title, last ? `latest ${last}` : '');
  if (!series.some((s) => s.rows.length)) {
    chartEl.innerHTML = '<p class="muted small" style="padding:8px">no data</p>';
    return;
  }
  if (series.length > 1) {
    const lg = document.createElement('div');
    lg.className = 'legend';
    lg.innerHTML = series.map((s) => `<span><span class="sw" style="border-color:${s.color}"></span>${esc(s.name)}</span>`).join('');
    el.insertBefore(lg, chartEl);
  }
  linePanel(chartEl, { series, smoothing: ctx.state.smoothing, x, group: ctx.group, refLines, resumeXs: ctx.resumeXs, yLog });
  const btn = el.querySelector('.table-toggle');
  btn.addEventListener('click', () => {
    let tb = el.querySelector('.data-wrap');
    if (tb) { tb.remove(); chartEl.style.display = ''; btn.textContent = 'table'; return; }
    chartEl.insertAdjacentHTML('afterend', tableHTML(series, x));
    chartEl.style.display = 'none';
    btn.textContent = 'chart';
  });
}
