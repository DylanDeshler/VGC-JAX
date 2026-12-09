// League: hall-of-fame EMA win rates at a selected evaluation (+ PFSP weight strip), league heatmap over time,
// PFSP entropy vs log #filled, opponent assignment per group, mid-battle switches / battles vs HoF.
import { customPanel, fmtNum, heatmapPanel, runColor, tokens } from '../charts.js';
import { chartCard, esc, metricPanel, notLogged, simpleTable } from '../ui.js';
import { evalSelector, pageHead, pctFmt, section } from './common.js';

export const title = 'League';

const rerender = () => window.dispatchEvent(new HashChangeEvent('hashchange'));

function hofAt(parent, run, d) {
  const lg = d.league || {};
  const hu = lg.hof_update || [];
  const slots = hu.map((u, i) => ({ i, u, wr: lg.hof_winrate?.[i], g: lg.hof_games?.[i], p: lg.pfsp_p?.[i] })).filter((s) => s.u >= 0)
    .sort((a, b) => a.u - b.u);
  const cur = new Set((lg.opp_cur || []).filter((s) => s >= 0));
  const color = runColor(run.id);
  const t = tokens();
  const { chartEl } = chartCard(parent, {
    title: `hall of fame at update ${d.update}: learner EMA win rate per snapshot (top) and PFSP draw weight (bottom)` +
      (lg.pfsp_derived ? ' · weights derived from the EMA counts (not logged in this run)' : ''), wide: true, height: 330,
    legend: [{ name: 'EMA win rate (learner vs snapshot)', color, kind: 'box' }, { name: 'P(slot | snapshot drawn)', color: t.series[6], kind: 'box' }],
    table: () => simpleTable(['slot', 'snapshot', 'EMA win rate', 'EMA games', 'PFSP weight', 'current opponent of a group'],
      slots.map((s) => [s.i, `u${s.u}`, pctFmt(s.wr), fmtNum(s.g, 4), pctFmt(s.p, 2), cur.has(s.i) ? 'yes' : ''])),
  });
  if (!slots.length) { notLogged(chartEl, 'no league table in this diag'); return; }
  const cats = slots.map((s) => `u${s.u}`);
  customPanel(chartEl, (tk, h) => ({
    grid: [{ left: 52, right: 14, top: 10, height: '52%' }, { left: 52, right: 14, top: '68%', bottom: 44 }],
    tooltip: { ...h.tipBase, trigger: 'axis', axisPointer: { type: 'shadow' }, formatter: (ps) => {
      const s = slots[ps[0].dataIndex];
      return `<b>u${s.u}</b> (slot ${s.i})${cur.has(s.i) ? ' · current opponent of a group' : ''}<br>EMA win rate <b>${pctFmt(s.wr)}</b> over ${fmtNum(s.g, 4)} EMA games<br>PFSP weight <b>${pctFmt(s.p, 2)}</b>`;
    } },
    axisPointer: { link: [{ xAxisIndex: 'all' }] },
    xAxis: [{ type: 'category', data: cats, gridIndex: 0, ...h.axis, axisLabel: { show: false } },
      { type: 'category', data: cats, gridIndex: 1, ...h.axis, name: 'snapshot', nameLocation: 'middle', nameGap: 26 }],
    yAxis: [{ type: 'value', min: 0, max: 1, gridIndex: 0, ...h.axis, axisLine: { show: false }, splitLine: { lineStyle: { color: tk.grid } },
      axisLabel: { ...h.axis.axisLabel, formatter: (v) => `${Math.round(100 * v)}%` } },
    { type: 'value', min: 0, gridIndex: 1, ...h.axis, axisLine: { show: false }, splitLine: { lineStyle: { color: tk.grid } }, splitNumber: 2,
      axisLabel: { ...h.axis.axisLabel, formatter: (v) => `${Math.round(100 * v)}%` } }],
    series: [
      { name: 'EMA win rate', type: 'bar', xAxisIndex: 0, yAxisIndex: 0, data: slots.map((s) => s.wr), color, barMaxWidth: 28,
        itemStyle: { borderRadius: [4, 4, 0, 0] },
        markLine: { silent: true, symbol: 'none', data: [{ yAxis: 0.5, lineStyle: { color: tk.ref, type: 'dashed' }, label: { formatter: '0.5', color: tk.text2, fontSize: 10, position: 'insideEndTop' } }] } },
      { name: 'PFSP weight', type: 'bar', xAxisIndex: 1, yAxisIndex: 1, data: slots.map((s) => s.p), color: tk.series[6], barMaxWidth: 28,
        itemStyle: { borderRadius: [4, 4, 0, 0] } },
    ],
  }));
}

function assignment(parent, d, cfg) {
  const lg = d.league || {};
  const cur = lg.opp_cur || [];
  const el = document.createElement('div');
  el.className = 'card panel wide';
  const hu = lg.hof_update || [];
  const nLatest = cur.filter((s) => s < 0).length;
  el.innerHTML = `<div class="ptitle"><span>opponent of each env group at update ${d.update} (${cur.length} groups; ${nLatest} play the current policy;
    latest_frac ${esc(lg.latest_frac ?? cfg.latest_frac ?? '?')})</span></div>` +
    (cur.length ? `<div class="strip">${cur.map((s, g) => (s < 0 ? `<span class="chip latest" title="group ${g}">g${g}: current policy</span>`
      : `<span class="chip snap" title="group ${g}, slot ${s}">g${g}: u${hu[s] ?? '?'}</span>`)).join('')}</div>` : `<p class="muted small notlogged">not logged in this run</p>`);
  parent.appendChild(el);
}

function leagueHeatmap(parent, run) {
  const ds = run.diags.filter((d) => (d.league?.hof_update || []).length);
  const snaps = [...new Set(ds.flatMap((d) => d.league.hof_update.filter((u) => u >= 0)))].sort((a, b) => a - b);
  const xs = ds.map((d) => d.update);
  const cells = [];
  ds.forEach((d, xi) => d.league.hof_update.forEach((u, i) => {
    const wr = d.league.hof_winrate?.[i];
    if (u >= 0 && wr != null) cells.push([xi, snaps.indexOf(u), wr, d.league.hof_games?.[i]]);
  }));
  const { chartEl } = chartCard(parent, { title: 'league over time: learner EMA win rate vs each hall-of-fame snapshot (0.5 = even)', wide: true,
    height: Math.min(560, 150 + 12 * snaps.length),
    table: () => simpleTable(['eval update', 'snapshot', 'EMA win rate', 'EMA games'], cells.map(([xi, yi, v, g]) => [xs[xi], `u${snaps[yi]}`, pctFmt(v), fmtNum(g, 4)])) });
  if (!cells.length) { notLogged(chartEl, 'no league tables in the diagnostics'); return; }
  heatmapPanel(chartEl, { xLabels: xs.map(String), yLabels: snaps.map((u) => `u${u}`), cells, ramp: 'div', min: 0, max: 1, rampText: ['learner wins 1.0', 'snapshot wins 0.0'],
    xName: 'evaluation (update)', fmt: (v) => fmtNum(v, 2),
    tip: (c) => `eval at update ${xs[c[0]]} · <b>u${snaps[c[1]]}</b><br>EMA win rate <b>${pctFmt(c[2])}</b> over ${fmtNum(c[3], 4)} EMA games` });
}

function pfspEntropy(parent, run, x, ctx) {
  const ds = run.diags.filter((d) => d.league?.pfsp_entropy != null);
  const t = tokens();
  const rows = ds.map((d) => ({ x: x.fromUpdate(d.update), h: d.league.pfsp_entropy, hmax: d.league.n_filled > 0 ? Math.log(d.league.n_filled) : null, d }));
  const derived = ds.some((d) => d.league.pfsp_derived);
  const { chartEl } = chartCard(parent, { title: `PFSP weight entropy vs log(#filled slots) (nats; equal = uniform)${derived ? ' · derived' : ''}`,
    legend: [{ name: 'entropy of the PFSP weights', color: runColor(run.id) }, { name: 'log #filled (uniform)', color: t.ref }],
    table: () => simpleTable(['update', 'entropy', 'log #filled', '#filled'], rows.slice().reverse().map((r) => [r.d.update, fmtNum(r.h, 3), fmtNum(r.hmax, 3), r.d.league.n_filled])) });
  if (!rows.length) { notLogged(chartEl); return; }
  customPanel(chartEl, (tk, h) => ({
    grid: { left: 52, right: 14, top: 10, bottom: 24 },
    tooltip: { ...h.tipBase, trigger: 'axis', valueFormatter: (v) => fmtNum(v, 3) },
    xAxis: { type: x.type, min: 'dataMin', max: 'dataMax', ...h.axis, splitLine: { show: false }, axisLabel: { ...h.axis.axisLabel, formatter: x.type === 'time' ? undefined : (v) => fmtNum(v, 4) } },
    yAxis: { type: 'value', min: 0, ...h.axis, axisLine: { show: false }, splitLine: { lineStyle: { color: tk.grid } } },
    series: [{ name: 'entropy', type: 'line', data: rows.map((r) => [r.x, r.h]), color: runColor(run.id), lineStyle: { width: 2 }, symbolSize: 5 },
      { name: 'log #filled', type: 'line', step: 'end', data: rows.map((r) => [r.x, r.hmax]), color: tk.ref, lineStyle: { width: 1.2, type: 'dashed' }, symbol: 'none' }],
  }), ctx.group);
}

export function render(ctx) {
  const { main, run, x } = ctx;
  const m = run.metrics(), cfg = run.meta.config || {};
  main.innerHTML = pageHead(run, `League sampling ${esc(cfg.league_sampling ?? '?')} (power ${esc(cfg.pfsp_power ?? '?')}), hall of fame ${esc(cfg.hof_size ?? '?')}
    slots (a snapshot every ${esc(cfg.hof_every ?? '?')} updates), latest_frac ${esc(cfg.latest_frac ?? '?')}. EMA counts decay by league_decay per update.`);
  const top = section(main, 'Hall of fame at a selected evaluation', 'lg-hof');
  if (!run.diags.length) { top.innerHTML = '<p class="muted small">No diagnostics yet (written at each evaluation).</p>'; }
  else {
    const u = evalSelector(top.parentNode.insertBefore(document.createElement('div'), top), run, rerender);
    const d = run.diags.find((q) => q.update === u);
    hofAt(top, run, d);
    assignment(top, d, cfg);
  }
  leagueHeatmap(section(main, 'League over time', 'lg-heat'), run);
  const g = section(main, 'Sampling and league traffic', 'lg-ts');
  pfspEntropy(g, run, x, ctx);
  const color = runColor(run.id);
  metricPanel(g, { title: 'win rate vs hall of fame (training battles)', specs: [{ key: 'win_rate_vs_hof', color }], rows: m, x, ctx, refLines: [{ y: 0.5, label: '0.5' }] });
  metricPanel(g, { title: 'battles vs hall of fame per update', specs: [{ key: 'episodes_vs_hof', color }], rows: m, x, ctx });
  metricPanel(g, { title: 'mid-battle opponent switches per update', specs: [{ key: 'opp_midbattle_switches', color }], rows: m, x, ctx });
}
