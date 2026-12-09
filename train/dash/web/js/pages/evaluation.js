// Evaluation: Elo (latest fit vs the fit-history fan), matchup table with Wilson 95% CIs, win rate vs the bots over
// updates with CI bands, snapshot head-to-head heatmap, expected-vs-observed score, eval turns / finished fraction.
import { bandPanel, customPanel, fmtNum, heatmapPanel, runColor, tokens } from '../charts.js';
import { chartCard, esc, metricPanel, notLogged, simpleTable } from '../ui.js';
import { isSnap, oppColor, oppOrder, pageHead, pctFmt, section, withSnapshotMeans } from './common.js';

export const title = 'Evaluation';

const MAX_FAN = 30;          // earlier fits drawn in the fan
const MAX_H2H_SNAPS = 48;    // snapshots shown in the head-to-head heatmap (most recent)

function snapCurve(ratings) {
  return Object.entries(ratings || {}).filter(([k, v]) => isSnap(k) && Number.isFinite(v))
    .map(([k, v]) => [parseInt(k.slice(1), 10), v]).sort((a, b) => a[0] - b[0]);
}

function eloFan(parent, run, x) {
  const elo = run.elo, curve = elo.curve || [];
  const color = runColor(run.id);
  const fits = run.diags.filter((d) => Object.keys(d.elo || {}).some(isSnap)).slice(-MAX_FAN - 1, -1);
  const t = tokens();
  const { chartEl } = chartCard(parent, {
    title: 'Elo: latest fit (bold, ±1.96 SE) vs the fits made at earlier evaluations (faint, older fainter)', wide: true, height: 340,
    legend: [{ name: 'latest fit', color }, { name: '±1.96 SE', color, kind: 'box' }, { name: 'fit at an earlier eval', color: t.text2 }],
    table: () => simpleTable(['update', 'Elo (latest fit)', '± 1.96 SE', ...fits.slice(-3).map((f) => `fit @ u${f.update}`)],
      curve.slice().reverse().map((c) => [c.update, fmtNum(c.elo, 4), fmtNum(1.96 * (c.se ?? 0), 3),
        ...fits.slice(-3).map((f) => fmtNum(f.elo?.[`u${c.update}`], 4))])),
  });
  if (!curve.length) { chartEl.innerHTML = '<p class="muted small" style="padding:8px">No Elo fit yet.</p>'; return; }
  const pts = curve.map((p) => ({ x: x.fromUpdate(p.update), ...p })).filter((p) => p.x != null);
  const half = (p) => 1.96 * (p.se ?? 0);
  customPanel(chartEl, (tk, h) => ({
    grid: { left: 52, right: 14, top: 12, bottom: 26 },
    tooltip: { ...h.tipBase, trigger: 'axis', axisPointer: { type: 'line', lineStyle: { color: tk.text2 } },
      formatter: (ps) => {
        const p = ps.find((q) => q.seriesName === 'latest fit');
        if (!p) return '';
        const c = pts[p.dataIndex];
        const old = fits.slice(-3).map((f) => `fit @ u${f.update}: ${fmtNum(f.elo?.[`u${c.update}`], 4)}`).join('<br>');
        return `update ${c.update}<br>latest fit <b>${fmtNum(c.elo, 4)}</b> ± ${fmtNum(half(c), 3)}<br><span style="color:${tk.text2}">${old}</span>`;
      } },
    xAxis: { type: x.type, min: 'dataMin', max: 'dataMax', ...h.axis, splitLine: { show: false }, axisLabel: { ...h.axis.axisLabel, formatter: x.type === 'time' ? undefined : (v) => fmtNum(v, 4) } },
    yAxis: { type: 'value', scale: true, ...h.axis, axisLine: { show: false }, splitLine: { lineStyle: { color: tk.grid } } },
    dataZoom: [{ type: 'inside', filterMode: 'none' }],
    series: [
      ...fits.map((f, i) => ({ name: `_fit${f.update}`, type: 'line', silent: true, symbol: 'none', z: 1,
        data: snapCurve(f.elo).map(([u, v]) => [x.fromUpdate(u), v]),
        lineStyle: { width: 1, color: tk.text2, opacity: 0.12 + 0.45 * (i + 1) / fits.length } })),
      { name: '_band', type: 'custom', silent: true, z: 2, data: pts.map((p) => [p.x, p.elo + half(p), p.elo - half(p)]), encode: { x: 0, y: [1, 2] },
        renderItem: (params, api) => {
          if (params.dataIndex !== 0 || pts.length < 2) return null;
          const up = pts.map((p) => api.coord([p.x, p.elo + half(p)]));
          const dn = pts.map((p) => api.coord([p.x, p.elo - half(p)])).reverse();
          return { type: 'polygon', shape: { points: up.concat(dn) }, style: { fill: color, opacity: tk.bandAlpha } };
        } },
      { name: 'latest fit', type: 'line', data: pts.map((p) => [p.x, p.elo]), color, lineStyle: { width: 2 }, symbol: 'circle', symbolSize: 7,
        itemStyle: { borderColor: tk.surface, borderWidth: 2 }, z: 3,
        markLine: { silent: true, symbol: 'none', data: Object.entries(elo.bots || {}).map(([n, b]) => ({ yAxis: b.elo,
          lineStyle: { color: tk.ref, type: n === 'random' ? 'dotted' : 'dashed' }, label: { formatter: `${n} ${fmtNum(b.elo, 4)}`, color: tk.text2, fontSize: 10, position: 'insideStartTop' } })) } },
    ],
  }));
}

function ciBar(v, lo, hi) {
  if (v == null || !Number.isFinite(v)) return '';
  const l = lo ?? v, h = hi ?? v;
  return `<span class="cibar" title="95% CI ${pctFmt(lo)} – ${pctFmt(hi)}"><span class="half"></span>` +
    `<span class="ci" style="left:${100 * l}%;width:${Math.max(1, 100 * (h - l))}%"></span><span class="pt" style="left:calc(${100 * v}% - 1px)"></span></span>`;
}

function matchupTable(parent, run) {
  const rows = run.evalTable;
  const el = document.createElement('div');
  el.className = 'card tablecard wide';
  parent.appendChild(el);
  if (!rows.length) { el.innerHTML = '<p class="muted small">No evaluation yet.</p>'; return; }
  const u = Math.max(...rows.map((r) => r.update));
  const latest = rows.filter((r) => r.update === u).sort((a, b) => oppOrder(a.opp, b.opp));
  const ratings = run.elo.ratings || {}, me = ratings[`u${u}`];
  const exp = (o) => (Number.isFinite(me) && Number.isFinite(ratings[o]) ? 1 / (1 + 10 ** ((ratings[o] - me) / 400)) : null);
  const ci = (lo, hi) => (lo == null ? '<span class="muted">n not logged</span>' : `${pctFmt(lo)} – ${pctFmt(hi)}`);
  el.innerHTML = `<div class="ptitle small"><b>Matchups of snapshot u${u}</b> <span class="muted">(Wilson 95% intervals; score = win + draw / 2;
    expected = the latest Elo fit's prediction)</span></div>` + simpleTable(
    ['opponent', 'battles', 'win', '95% CI', '', 'draw', 'score', '95% CI', 'expected', 'turns', 'finished'],
    latest.map((r) => [esc(r.opp), r.n != null ? fmtNum(r.n, 4) : '–', pctFmt(r.win), ci(r.win_lo, r.win_hi), ciBar(r.win, r.win_lo, r.win_hi),
      pctFmt(r.draw), pctFmt(r.score), ci(r.score_lo, r.score_hi), pctFmt(exp(r.opp)), fmtNum(r.turns, 3),
      r.finished != null && r.finished < 0.98 ? `<b class="lv-amber">⚠︎ ${pctFmt(r.finished)}</b>` : pctFmt(r.finished)]), 'data matchups');
}

function winVsBots(parent, run, x, ctx) {
  const rows = run.evalTable;
  const opps = ['random', 'heuristic'];
  const series = opps.map((o) => ({ name: `vs ${o}`, color: oppColor(o),
    pts: rows.filter((r) => r.opp === o).map((r) => ({ x: x.fromUpdate(r.update), y: r.win, lo: r.win_lo, hi: r.win_hi, n: r.n })) }));
  const { chartEl } = chartCard(parent, { title: 'win rate vs the bots (band: Wilson 95% CI)',
    legend: series.map((s) => ({ name: s.name, color: s.color })),
    table: () => simpleTable(['update', ...opps.flatMap((o) => [`win vs ${o}`, '95% CI'])],
      [...new Set(rows.map((r) => r.update))].sort((a, b) => b - a).map((u) => [u, ...opps.flatMap((o) => {
        const r = rows.find((q) => q.update === u && q.opp === o);
        return r ? [pctFmt(r.win), r.win_lo != null ? `${pctFmt(r.win_lo)} – ${pctFmt(r.win_hi)}` : '–'] : ['–', '–'];
      })])) });
  if (!series.some((s) => s.pts.length)) { notLogged(chartEl, 'no bot evaluations'); return; }
  bandPanel(chartEl, { series, x, group: ctx.group, yMin: 0, yMax: 1, resumeXs: ctx.resumeXs, refLines: [{ y: 0.5, label: '0.5' }] });
  // snapshot score: mean over the snapshots played at each eval, with the pooled Wilson CI
  const snaps = [...new Set(rows.map((r) => r.update))].sort((a, b) => a - b).map((u) => {
    const rs = rows.filter((r) => r.update === u && isSnap(r.opp) && Number.isFinite(r.score));
    if (!rs.length) return null;
    const n = rs.reduce((a, r) => a + (r.n || 0), 0), k = rs.reduce((a, r) => a + (r.n || 0) * r.score, 0);
    const y = n > 0 ? k / n : rs.reduce((a, r) => a + r.score, 0) / rs.length;
    const [lo, hi] = n > 0 ? wilson(k, n) : [null, null];
    return { x: x.fromUpdate(u), y, lo, hi, n: n || null };
  }).filter(Boolean);
  const c2 = chartCard(parent, { title: 'score vs earlier snapshots (pooled over the snapshots played; Wilson 95% CI)',
    table: () => simpleTable(['x', 'score', 'lo', 'hi', 'battles'], snaps.slice().reverse().map((p) => [fmtNum(p.x, 6), pctFmt(p.y), pctFmt(p.lo), pctFmt(p.hi), fmtNum(p.n, 4)])) });
  if (!snaps.length) { notLogged(c2.chartEl, 'no snapshot games yet'); return; }
  bandPanel(c2.chartEl, { series: [{ name: 'vs snapshots', color: oppColor('snapshots'), pts: snaps }], x, group: ctx.group, yMin: 0, yMax: 1,
    resumeXs: ctx.resumeXs, refLines: [{ y: 0.5, label: '0.5 (no progress)' }] });
}

// Wilson score interval (mirror of train/dash/loaders.py wilson, which is unit-tested).
function wilson(k, n, z = 1.96) {
  if (!(n > 0)) return [null, null];
  const p = Math.min(Math.max(k / n, 0), 1), den = 1 + z * z / n;
  const mid = (p + z * z / (2 * n)) / den, half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den;
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}

function h2hHeatmap(parent, run) {
  const h = run.elo.h2h || { players: [], cells: [] };
  const snaps = h.players.filter(isSnap);
  const keep = new Set([...h.players.filter((p) => !isSnap(p)), ...snaps.slice(-MAX_H2H_SNAPS)]);
  const players = h.players.filter((p) => keep.has(p));
  const idx = new Map(players.map((p, i) => [p, i]));
  const cells = h.cells.filter(([a, b]) => keep.has(h.players[a]) && keep.has(h.players[b]))
    .map(([a, b, s, n]) => [idx.get(h.players[b]), idx.get(h.players[a]), s, n]);
  const { chartEl } = chartCard(parent, {
    title: `head-to-head score (row vs column; 0.5 = even)${snaps.length > MAX_H2H_SNAPS ? ` · last ${MAX_H2H_SNAPS} snapshots` : ''}`, wide: true,
    height: Math.min(640, 140 + 14 * players.length),
    table: () => simpleTable(['row', 'column', 'score', 'games'], cells.map(([b, a, s, n]) => [esc(players[a]), esc(players[b]), pctFmt(s), fmtNum(n, 4)])),
  });
  if (!cells.length) { chartEl.innerHTML = '<p class="muted small" style="padding:8px">No rated games yet.</p>'; return; }
  heatmapPanel(chartEl, { xLabels: players, yLabels: players, cells, ramp: 'div', min: 0, max: 1, xName: 'opponent (column)', yInverse: true, rampText: ['row wins 1.0', 'row loses 0.0'],
    fmt: (v) => fmtNum(v, 2),
    tip: (d) => `<b>${esc(players[d[1]])}</b> vs ${esc(players[d[0]])}<br>score <b>${pctFmt(d[2])}</b> over ${fmtNum(d[3], 4)} games` });
}

function expObs(parent, run) {
  const pts = (run.elo.h2h?.points || []).filter((p) => p.expected != null);
  const t = tokens();
  const groups = [['vs bots', (p) => !isSnap(p.b), oppColor('heuristic')], ['vs snapshots', (p) => isSnap(p.b), oppColor('snapshots')]];
  const { chartEl } = chartCard(parent, { title: 'expected (latest Elo fit) vs observed score per pair; bars: Wilson 95% CI',
    legend: groups.map(([n, , c]) => ({ name: n, color: c, kind: 'box' })),
    table: () => simpleTable(['pair', 'games', 'expected', 'observed', '95% CI'], pts.map((p) => [`${esc(p.a)} vs ${esc(p.b)}`, fmtNum(p.games, 4),
      pctFmt(p.expected), pctFmt(p.observed), `${pctFmt(p.lo)} – ${pctFmt(p.hi)}`])) });
  if (!pts.length) { chartEl.innerHTML = '<p class="muted small" style="padding:8px">No rated pairs yet.</p>'; return; }
  const maxN = Math.max(...pts.map((p) => p.games));
  customPanel(chartEl, (tk, h) => ({
    grid: { left: 52, right: 14, top: 10, bottom: 34 },
    tooltip: { ...h.tipBase, trigger: 'item', formatter: (p) => {
      const q = p.data?.p;
      return q ? `<b>${esc(q.a)}</b> vs ${esc(q.b)}<br>expected ${pctFmt(q.expected)} · observed <b>${pctFmt(q.observed)}</b><br>95% CI ${pctFmt(q.lo)} – ${pctFmt(q.hi)} · ${fmtNum(q.games, 4)} games` : '';
    } },
    xAxis: { type: 'value', min: 0, max: 1, name: 'expected', nameLocation: 'middle', nameGap: 20, ...h.axis, splitLine: { show: false } },
    yAxis: { type: 'value', min: 0, max: 1, name: 'observed', ...h.axis, splitLine: { lineStyle: { color: tk.grid } } },
    series: [
      ...groups.map(([name, f, color]) => {
        const g = pts.filter(f);
        return [
          { name: `_ci${name}`, type: 'custom', silent: true, z: 1, data: g.map((p) => [p.expected, p.lo ?? p.observed, p.hi ?? p.observed]),
            renderItem: (params, api) => {
              const a = api.coord([api.value(0), api.value(1)]), b = api.coord([api.value(0), api.value(2)]);
              return { type: 'line', shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: color, lineWidth: 1, opacity: 0.5 } };
            } },
          { name, type: 'scatter', z: 2, data: g.map((p) => ({ value: [p.expected, p.observed], p })), color,
            symbolSize: (v, p) => 6 + 8 * Math.sqrt(p.data.p.games / maxN), itemStyle: { borderColor: tk.surface, borderWidth: 1.5 } },
        ];
      }).flat(),
      { name: '_diag', type: 'line', silent: true, data: [[0, 0], [1, 1]], symbol: 'none', lineStyle: { color: t.ref, type: 'dashed', width: 1 }, z: 0 },
    ],
  }));
}

export function render(ctx) {
  const { main, run, x } = ctx;
  main.innerHTML = pageHead(run);
  eloFan(section(main, 'Elo', 'ev-elo'), run, x);
  matchupTable(section(main, 'Latest matchups', 'ev-mt'), run);
  winVsBots(section(main, 'Win rate over training', 'ev-wr', 'Each point is one evaluation (raw, no smoothing).'), run, x, ctx);
  const hh = section(main, 'Snapshot league (elo/games.jsonl)', 'ev-h2h');
  h2hHeatmap(hh, run);
  expObs(hh, run);
  const ev = withSnapshotMeans(run.evals());
  const raw = { ...ctx, state: { ...ctx.state, smoothing: 0 } };
  const opps = [['random', 'random'], ['heuristic', 'heuristic'], ['snapshots', 'snapshots (mean)']];
  const g = section(main, 'Evaluation battles', 'ev-b');
  metricPanel(g, { title: 'eval battle length (turns)', rows: ev, x, ctx: raw, evalMarks: false,
    specs: opps.map(([k, n]) => ({ key: `eval/${k}/turns`, name: n, color: oppColor(k) })) });
  metricPanel(g, { title: 'eval finished fraction (battles ending within eval_steps)', rows: ev, x, ctx: raw, evalMarks: false, yMax: 1,
    specs: opps.map(([k, n]) => ({ key: `eval/${k}/finished`, name: n, color: oppColor(k) })), refLines: [{ y: 0.98, label: '0.98 alert' }] });
  metricPanel(g, { title: 'eval seconds', rows: ev, x, ctx: raw, evalMarks: false, specs: [{ key: 'eval_seconds', color: runColor(run.id) }] });
}
