// Behaviour: action mix, mega / ally-target rates, battle length + truncation, turn histogram over updates, end
// reasons, victory margin, win rate by team kind, entropy split, species usage / usage rank / lead pairs.
import { customPanel, ema, fmtNum, heatmapPanel, runColor, stackedAreaPanel, tokens } from '../charts.js';
import { chartCard, esc, metricPanel, notLogged, simpleTable } from '../ui.js';
import { evalSelector, pageHead, pctFmt, section } from './common.js';

export const title = 'Behaviour';

const rerender = () => window.dispatchEvent(new HashChangeEvent('hashchange'));
const TURN_BIN = 2;          // train/ppo.py TURN_BIN / TURN_NBINS: [0,2), ..., [38,40), [40, inf)
const MAX_COLS = 150;        // turn-histogram heatmap columns (log lines are summed into buckets)
const MAX_AREA_PTS = 1500;
const TOP_SPECIES = 30, BUMP_N = 8;

function bucketMean(rows, n) {
  if (rows.length <= n) return rows;
  const size = Math.ceil(rows.length / n), out = [];
  for (let i = 0; i < rows.length; i += size) {
    const ch = rows.slice(i, i + size);
    out.push([ch[ch.length - 1][0], ...ch[0].slice(1).map((_, j) => ch.reduce((a, r) => a + (r[j + 1] ?? 0), 0) / ch.length)]);
  }
  return out;
}

// 100%-stacked area of log keys (EMA-smoothed with the page slider), or "not logged".
function stackPanel(parent, { title, layers, rows, x, ctx, note = '' }) {
  const present = layers.filter((l) => rows.some((r) => Number.isFinite(r[l.key])));
  const rs = rows.filter((r) => present.some((l) => Number.isFinite(r[l.key])) && x.of(r) != null);
  let tab = rs.map((r) => [x.of(r), ...present.map((l) => (Number.isFinite(r[l.key]) ? r[l.key] : 0))]);
  const s = ctx.state.smoothing;
  if (s > 0 && tab.length) {
    const cols = present.map((_, j) => ema(tab.map((r) => r[j + 1]), s));
    tab = tab.map((r, i) => [r[0], ...cols.map((c) => c[i])]);
  }
  tab = bucketMean(tab, MAX_AREA_PTS);
  const { chartEl } = chartCard(parent, { title: title + note, legend: present.map((l) => ({ name: l.name, color: l.color, kind: 'box' })),
    table: () => simpleTable([x.label, ...present.map((l) => l.name)], tab.slice(-200).reverse().map((r) => [fmtNum(r[0], 6), ...r.slice(1).map((v) => pctFmt(v))])) });
  if (!present.length) { notLogged(chartEl); return; }
  stackedAreaPanel(chartEl, { layers: present.map((l, j) => ({ name: l.name, color: l.color, rows: tab.map((r) => [r[0], r[j + 1]]) })), x, group: ctx.group,
    resumeXs: ctx.resumeXs, evalXs: ctx.evalXs });
}

function turnHeatmap(parent, rows, x, cfg) {
  const rs = rows.filter((r) => Array.isArray(r['turns/hist']));
  const { chartEl } = chartCard(parent, { title: 'battle-length distribution over training (share of finished battles per turn bin)', wide: true, height: 300,
    table: () => simpleTable(['update', ...(rs[0]?.['turns/hist'] || []).map((_, i) => binLabel(i, rs[0]['turns/hist'].length))],
      rs.slice(-100).reverse().map((r) => [r.update, ...r['turns/hist'].map((v) => fmtNum(v, 4))])) });
  if (!rs.length) { notLogged(chartEl, 'turns/hist'); return; }
  const nb = rs[0]['turns/hist'].length;
  let top = 0;
  for (const r of rs) r['turns/hist'].forEach((v, i) => { if (v > 0) top = Math.max(top, i); });
  const size = Math.ceil(rs.length / MAX_COLS);
  const cols = [];
  for (let i = 0; i < rs.length; i += size) {
    const ch = rs.slice(i, i + size), h = new Array(nb).fill(0);
    ch.forEach((r) => r['turns/hist'].forEach((v, j) => { h[j] += v; }));
    cols.push({ u0: ch[0].update, u1: ch[ch.length - 1].update, h, n: h.reduce((a, b) => a + b, 0) });
  }
  const ny = Math.min(nb, top + 2);
  const cells = [];
  cols.forEach((c, xi) => c.h.slice(0, ny).forEach((v, yi) => cells.push([xi, yi, c.n > 0 ? v / c.n : 0, v, c.n])));
  const maxV = Math.max(...cells.map((c) => c[2]), 1e-9);
  const cap = cfg.max_turns ? ` (turn cap ${cfg.max_turns})` : '';
  heatmapPanel(chartEl, { xLabels: cols.map((c) => String(c.u1)), yLabels: [...Array(ny).keys()].map((i) => binLabel(i, nb)), cells, ramp: 'seq',
    min: 0, max: maxV, xName: `update${size > 1 ? ` (${size} log lines per column)` : ''}`, yName: `turns${cap}`, fmt: (v) => pctFmt(v, 0),
    tip: (c) => `updates ${cols[c[0]].u0}–${cols[c[0]].u1} · turns ${binLabel(c[1], nb)}<br><b>${pctFmt(c[2])}</b> of ${fmtNum(c[4], 4)} battles` });
}
const binLabel = (i, nb) => (i === nb - 1 ? `${i * TURN_BIN}+` : `${i * TURN_BIN}–${i * TURN_BIN + TURN_BIN - 1}`);

function marginHist(parent, rows) {
  const rs = rows.filter((r) => Array.isArray(r['margin/hist']));
  const n = Math.max(10, Math.round(rs.length * 0.1));
  const win = rs.slice(-n);
  const t = tokens();
  const sum = new Array(9).fill(0);
  win.forEach((r) => r['margin/hist'].forEach((v, i) => { sum[i] += v; }));
  const tot = sum.reduce((a, b) => a + b, 0);
  const labels = sum.map((_, i) => (i - 4 > 0 ? `+${i - 4}` : String(i - 4)));
  const range = win.length ? `updates ${win[0].update}–${win[win.length - 1].update}` : '';
  const { chartEl } = chartCard(parent, { title: `victory margin: learner minus opponent remaining mons${range ? ` (${range})` : ''}`,
    legend: [{ name: 'learner lost', color: t.div[0], kind: 'box' }, { name: 'even', color: t.axis, kind: 'box' }, { name: 'learner won', color: t.div[2], kind: 'box' }],
    table: () => simpleTable(['margin', 'battles', 'share'], sum.map((v, i) => [labels[i], fmtNum(v, 5), pctFmt(tot ? v / tot : null)])) });
  if (!rs.length) { notLogged(chartEl, 'margin/hist'); return; }
  customPanel(chartEl, (tk, h) => ({
    grid: { left: 52, right: 14, top: 10, bottom: 34 },
    tooltip: { ...h.tipBase, trigger: 'axis', axisPointer: { type: 'shadow' }, formatter: (ps) => `margin ${labels[ps[0].dataIndex]}: <b>${pctFmt(tot ? sum[ps[0].dataIndex] / tot : null)}</b> (${fmtNum(sum[ps[0].dataIndex], 5)} battles)` },
    xAxis: { type: 'category', data: labels, ...h.axis, name: 'remaining mons, learner − opponent', nameLocation: 'middle', nameGap: 22 },
    yAxis: { type: 'value', ...h.axis, axisLine: { show: false }, splitLine: { lineStyle: { color: tk.grid } }, axisLabel: { ...h.axis.axisLabel, formatter: (v) => `${Math.round(100 * v)}%` } },
    series: [{ type: 'bar', data: sum.map((v, i) => ({ value: tot ? v / tot : 0, itemStyle: { color: i < 4 ? tk.div[0] : i > 4 ? tk.div[2] : tk.axis, borderRadius: [4, 4, 0, 0] } })), barMaxWidth: 36 }],
  }));
}

function teamKind(parent, rows, x, ctx) {
  const kinds = [['meta', 0], ['mutated', 1], ['generated', 3]];
  const ser = tokens().series;
  // win rate is meaningless without battles: mask lines with 0 episodes of that kind
  const rs = rows.map((r) => {
    const o = { ...r };
    for (const [k] of kinds) if (!(r[`team/${k}/episodes`] > 0)) delete o[`team/${k}/win_rate`];
    return o;
  });
  metricPanel(parent, { title: 'win rate by the learner team\'s kind (training battles)', rows: rs, x, ctx, refLines: [{ y: 0.5, label: '0.5' }],
    specs: kinds.map(([k, i]) => ({ key: `team/${k}/win_rate`, name: k, color: ser[i] })) });
  metricPanel(parent, { title: 'finished battles per update by the learner team\'s kind', rows, x, ctx,
    specs: kinds.map(([k, i]) => ({ key: `team/${k}/episodes`, name: k, color: ser[i] })) });
}

function wilson(k, n, z = 1.96) {   // mirror of train/dash/loaders.py wilson (unit-tested there)
  if (!(n > 0)) return [null, null];
  const p = Math.min(Math.max(k / n, 0), 1), den = 1 + z * z / n;
  const mid = (p + z * z / (2 * n)) / den, half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den;
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}

function speciesBars(parent, run, usage) {
  const sp = (usage.species || []).slice().sort((a, b) => b.brought - a.brought).slice(0, TOP_SPECIES);
  const n = usage.episodes || 0;
  const color = runColor(run.id);
  const t = tokens();
  const rows = sp.map((s) => {
    const [lo, hi] = wilson(s.wins, s.brought);
    return { ...s, share: n ? s.brought / n : 0, bring: s.team ? s.brought / s.team : null, wr: s.brought ? s.wins / s.brought : null, lo, hi };
  });
  const { chartEl } = chartCard(parent, {
    title: `species brought by the learner, top ${TOP_SPECIES} (updates ${usage.since_update}–${usage.until_update}, ${fmtNum(n, 5)} battles): share of battles (left), win rate when brought ± Wilson 95% (right)`,
    wide: true, height: 120 + 18 * rows.length,
    legend: [{ name: 'brought in % of battles', color, kind: 'box' }, { name: 'win rate when brought', color: t.text }],
    table: () => simpleTable(['species', 'brought', 'share of battles', 'bring rate (brought / on team)', 'wins', 'win rate', '95% CI'],
      rows.map((r) => [esc(r.name), fmtNum(r.brought, 5), pctFmt(r.share), pctFmt(r.bring), fmtNum(r.wins, 5), pctFmt(r.wr), `${pctFmt(r.lo)} – ${pctFmt(r.hi)}`])),
  });
  if (!rows.length) { notLogged(chartEl, 'no species usage in this diag'); return; }
  const cats = rows.map((r) => r.name).reverse();
  const rv = rows.slice().reverse();
  customPanel(chartEl, (tk, h) => ({
    grid: [{ left: 120, width: '45%', top: 6, bottom: 30 }, { left: '62%', right: 16, top: 6, bottom: 30 }],
    tooltip: { ...h.tipBase, trigger: 'axis', axisPointer: { type: 'shadow' }, formatter: (ps) => {
      const r = rv[ps[0].dataIndex];
      return `<b>${esc(r.name)}</b><br>brought in <b>${pctFmt(r.share)}</b> of battles (${fmtNum(r.brought, 5)}), bring rate ${pctFmt(r.bring)}<br>win rate when brought <b>${pctFmt(r.wr)}</b> [${pctFmt(r.lo)}, ${pctFmt(r.hi)}]`;
    } },
    axisPointer: { link: [{ yAxisIndex: 'all' }] },
    yAxis: [{ type: 'category', data: cats, gridIndex: 0, ...h.axis, axisLabel: { ...h.axis.axisLabel, hideOverlap: false } },
      { type: 'category', data: cats, gridIndex: 1, ...h.axis, axisLabel: { show: false } }],
    xAxis: [{ type: 'value', gridIndex: 0, ...h.axis, splitLine: { lineStyle: { color: tk.grid } }, axisLabel: { ...h.axis.axisLabel, formatter: (v) => `${Math.round(100 * v)}%` } },
      { type: 'value', gridIndex: 1, min: 0, max: 1, ...h.axis, splitLine: { lineStyle: { color: tk.grid } }, axisLabel: { ...h.axis.axisLabel, formatter: (v) => `${Math.round(100 * v)}%` } }],
    series: [
      { type: 'bar', xAxisIndex: 0, yAxisIndex: 0, data: rv.map((r) => r.share), color, barMaxWidth: 12, itemStyle: { borderRadius: [0, 4, 4, 0] } },
      { name: '_ci', type: 'custom', xAxisIndex: 1, yAxisIndex: 1, silent: true, data: rv.map((r, i) => [r.lo ?? 0, r.hi ?? 0, i]),
        renderItem: (params, api) => {
          const a = api.coord([api.value(0), api.value(2)]), b = api.coord([api.value(1), api.value(2)]);
          return { type: 'line', shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: tk.text2, lineWidth: 2, opacity: 0.5 } };
        } },
      { type: 'scatter', xAxisIndex: 1, yAxisIndex: 1, data: rv.map((r) => r.wr), color: tk.text, symbolSize: 8, itemStyle: { borderColor: tk.surface, borderWidth: 1.5 },
        markLine: { silent: true, symbol: 'none', data: [{ xAxis: 0.5, lineStyle: { color: tk.ref, type: 'dashed' }, label: { formatter: '0.5', color: tk.text2, fontSize: 10 } }] } },
    ],
  }));
}

function bump(parent, run, u) {
  const ds = run.diags.filter((d) => d.usage?.species?.length);
  const at = ds.find((d) => d.update === u) || ds[ds.length - 1];
  const t = tokens();
  const names = at ? at.usage.species.slice(0, BUMP_N).map((s) => s.name) : [];
  const ranks = names.map((nm) => ds.map((d) => { const i = d.usage.species.findIndex((s) => s.name === nm); return [d.update, i < 0 ? null : i + 1]; }));
  const { chartEl } = chartCard(parent, { height: 300, title: `usage rank over evaluations (top ${BUMP_N} at update ${at?.update ?? '–'}; rank by battles brought, gaps = outside the top ${40})`,
    legend: names.map((nm, i) => ({ name: nm, color: t.series[i] })),
    table: () => simpleTable(['update', ...names], ds.slice().reverse().map((d, j) => [d.update, ...ranks.map((r) => r[ds.length - 1 - j][1] ?? '–')])) });
  if (!ds.length) { notLogged(chartEl, 'diag usage'); return; }
  customPanel(chartEl, (tk, h) => ({
    grid: { left: 40, right: 40, top: 10, bottom: 26 },
    tooltip: { ...h.tipBase, trigger: 'axis', formatter: (ps) => `update ${ps[0].value[0]}<br>` + ps.filter((p) => p.value[1] != null).sort((a, b) => a.value[1] - b.value[1]).map((p) => `${p.marker}#${p.value[1]} ${esc(p.seriesName)}`).join('<br>') },
    xAxis: { type: 'value', min: 'dataMin', max: 'dataMax', ...h.axis, splitLine: { show: false }, name: 'update', nameLocation: 'end', nameGap: 4 },
    yAxis: { type: 'value', inverse: true, min: 1, max: (v) => Math.max(v.max, BUMP_N), interval: 2, ...h.axis, axisLine: { show: false }, splitLine: { lineStyle: { color: tk.grid } } },
    series: names.map((nm, i) => ({ name: nm, type: 'line', data: ranks[i], color: tk.series[i], lineStyle: { width: 2 }, symbolSize: 6, connectNulls: false })),
  }));
}

function leadTable(parent, usage) {
  const el = document.createElement('div');
  el.className = 'card tablecard';
  parent.appendChild(el);
  const lp = usage.lead_pairs || [];
  const n = usage.episodes || 0;
  el.innerHTML = `<div class="ptitle small"><b>lead pairs</b> <span class="muted">(top ${lp.length} of ${usage.lead_pairs_distinct ?? '?'} distinct; share of ${fmtNum(n, 5)} battles; Wilson 95%)</span></div>` +
    (lp.length ? simpleTable(['lead pair', 'battles', 'share', 'win rate', '95% CI'], lp.map((p) => {
      const [lo, hi] = wilson(p.wins, p.n);
      return [`${esc(p.a)} + ${esc(p.b)}`, fmtNum(p.n, 5), pctFmt(n ? p.n / n : null), pctFmt(p.n ? p.wins / p.n : null), `${pctFmt(lo)} – ${pctFmt(hi)}`];
    }), 'data leads') : '<p class="muted small notlogged">not logged in this run</p>');
}

export async function render(ctx) {
  const { main, run, x } = ctx;
  const m = run.metrics(), cfg = run.meta.config || {};
  const color = runColor(run.id);
  const ser = tokens().series;
  main.innerHTML = pageHead(run, 'Training-battle statistics of the learner seat (vs the current policy and hall-of-fame snapshots), one value per log line. Dotted verticals: evaluations.');
  const a = section(main, 'Actions', 'bh-act');
  stackPanel(a, { title: 'slot-action mix (slots with a real choice; runs before 2026-12-10 include forced passes)', rows: m, x, ctx,
    layers: [{ key: 'act/move', name: 'move', color: ser[0] }, { key: 'act/switch', name: 'switch', color: ser[1] }, { key: 'act/pass', name: 'pass (chosen)', color: ser[4] }] });
  metricPanel(a, { title: 'voluntary switch: share of move-request slots with a legal switch that switched out (faint replacements excluded)', specs: [{ key: 'act/switch_voluntary', color }], rows: m, x, ctx, yMin: 0 });
  metricPanel(a, { title: 'forced pass: share of slots whose only legal action is pass (empty / fainted slot, the slot staying in during a switch)', specs: [{ key: 'act/forced_pass', color }], rows: m, x, ctx });
  metricPanel(a, { title: 'mega: share of slot actions', specs: [{ key: 'act/mega', color }], rows: m, x, ctx });
  metricPanel(a, { title: 'ally-targeted moves: share of slot actions', specs: [{ key: 'act/ally_target', color }], rows: m, x, ctx });
  metricPanel(a, { title: 'battles with a mega evolution', rows: m, x, ctx, yMin: 0,
    specs: [{ key: 'ep/mega_rate', name: 'learner', color: ser[0] }, { key: 'ep/mega_rate_opp', name: 'opponent', color: ser[1] }] });
  const e = section(main, 'Entropy', 'bh-ent', 'Normalised entropy = entropy / log #legal choices (1 = uniform over the legal actions).');
  metricPanel(e, { title: 'entropy: team preview vs battle decisions (nats)', rows: m, x, ctx,
    specs: [{ key: 'entropy_preview', name: 'preview', color: ser[2] }, { key: 'entropy_battle', name: 'battle', color: ser[0] }] });
  metricPanel(e, { title: 'normalised entropy', rows: m, x, ctx, yMin: 0,
    specs: [{ key: 'entropy_norm', name: 'all', color: ser[6] }, { key: 'entropy_norm_preview', name: 'preview', color: ser[2] }, { key: 'entropy_norm_battle', name: 'battle', color: ser[0] }] });
  const b = section(main, 'Battles', 'bh-bat');
  metricPanel(b, { title: 'battle length (turns, mean of finished battles)', specs: [{ key: 'ep_turns', color }], rows: m, x, ctx });
  metricPanel(b, { title: 'truncation rate (turn cap)', specs: [{ key: 'trunc_rate', color }], rows: m, x, ctx, yMin: 0, refLines: [{ y: 0.2, label: '0.2 alert' }] });
  turnHeatmap(b, m, x, cfg);
  stackPanel(b, { title: 'how battles end (share of finished battles)', rows: m, x, ctx,
    layers: [{ key: 'end/ko', name: 'KO', color: ser[0] }, { key: 'end/turn_cap', name: 'turn cap', color: ser[1] }, { key: 'end/tie', name: 'tie', color: ser[3] },
      { key: 'end/error', name: 'error', color: ser[7] }, { key: 'end/none', name: 'unknown (none)', color: ser[4] }] });
  marginHist(b, m);
  metricPanel(b, { title: 'winner\'s remaining mons (decisive battles)', specs: [{ key: 'margin/winner_left', color }], rows: m, x, ctx });
  teamKind(section(main, 'Team kind', 'bh-team'), m, x, ctx);
  const s = section(main, 'Species usage (learner seat, accumulated between evaluations)', 'bh-sp');
  const hasUsage = run.diags.some((d) => d.usage);
  if (!hasUsage) { s.innerHTML = '<div class="card panel wide"><p class="muted small notlogged">not logged in this run (diag usage arrives with the P2 trainer logging)</p></div>'; return; }
  const u = evalSelector(s.parentNode.insertBefore(document.createElement('div'), s), run, rerender, 'usage window ending at');
  let full = null;
  try { full = await run.diag(u); } catch (err) { console.warn(err); }
  if (!full?.usage) { s.innerHTML = '<div class="card panel wide"><p class="muted small notlogged">not logged in this diag</p></div>'; return; }
  speciesBars(s, run, full.usage);
  bump(s, run, u);
  leadTable(s, full.usage);
}
