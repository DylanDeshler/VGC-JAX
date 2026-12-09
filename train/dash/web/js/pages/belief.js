// Belief (Bo1 closed team sheets): posterior sharpness and the belief-update health counters over training.
// Calibration from the captured replays (/api/replay_belief): the posterior the learner's belief puts on the opponent's
// true skeleton vs turn, and the top skeleton's reliability (predicted max probability vs how often it is the truth).
import { getJSON } from '../api.js';
import { bandPanel, customPanel, fmtNum, runColor } from '../charts.js';
import { chartCard, esc, metricPanel, simpleTable } from '../ui.js';
import { pageHead, section } from './common.js';

export const title = 'Belief';

export async function render(ctx) {
  const { main, run, x } = ctx;
  const m = run.metrics(), cfg = run.meta.config || {};
  const color = runColor(run.id);
  const bo1 = cfg.bo1;
  main.innerHTML = pageHead(run, `Bo1 belief about the opponent's sheet (vgcjax/agent/belief.py), averaged over the rollout's observations.
    ${bo1 === false ? '<b>This run has --bo1=False (open team sheets): no belief is kept.</b>' : `bo1 ${esc(bo1 ?? '?')}, priors ${esc(cfg.priors ?? '?')}.`}`);
  const g = section(main, 'Belief aggregates', 'bl-agg');
  metricPanel(g, { title: 'posterior sharpness: mean max skeleton probability', specs: [{ key: 'belief/maxp', color }], rows: m, x, ctx, yMin: 0, yMax: 1 });
  metricPanel(g, { title: 'off-prior rate (evidence outside the set priors)', specs: [{ key: 'belief/off_prior', color }], rows: m, x, ctx, yMin: 0 });
  metricPanel(g, { title: 'dropped-update (overflow) rate', specs: [{ key: 'belief/overflow', color }], rows: m, x, ctx, yMin: 0 });
  metricPanel(g, { title: 'non-finite belief rate (should stay 0)', specs: [{ key: 'belief/nonfinite', color }], rows: m, x, ctx, yMin: 0 });
  main.insertAdjacentHTML('beforeend', '<h2>Calibration (from replays)</h2>');
  const cal = await getJSON(`/api/replay_belief?run=${encodeURIComponent(run.id)}`);
  if (!cal.battles) {
    main.insertAdjacentHTML('beforeend', `<div class="card placeholder"><b>No captured Bo1 battles yet.</b>
      <p class="muted small">Computed from the evaluation battles in <code>replays/</code> (written at each evaluation with
      <code>--replay_n</code> &gt; 0 on a Bo1 run): the probability the learner's belief puts on the opponent's true skeleton vs
      turn, and a reliability diagram of the top skeleton.</p></div>`);
    return;
  }
  const g2 = document.createElement('div');
  g2.className = 'grid';
  main.appendChild(g2);
  const pts = cal.turns.map((t, i) => [t, cal.p_true_mean[i], cal.p_true_q25[i], cal.p_true_q75[i], cal.n[i]]);
  const c1 = chartCard(g2, { title: `posterior on the true skeleton vs turn (${cal.battles} battles, learner's belief, all opponent sheets)`,
    legend: [{ name: 'mean', color }, { name: 'interquartile range', color, kind: 'box' }],
    table: () => simpleTable(['turn', 'mean', 'q25', 'q75', 'n'], pts.map((p) => [p[0], fmtNum(p[1], 3), fmtNum(p[2], 3), fmtNum(p[3], 3), p[4]])) });
  bandPanel(c1.chartEl, { series: [{ name: 'mean', color, pts: pts.map((p) => ({ x: p[0], y: p[1], lo: p[2], hi: p[3], n: p[4] })) }],
    x: { type: 'value', label: 'turn' }, yMin: 0, yMax: 1 });
  const cb = cal.calib.filter((c) => c.n > 0);
  const c2 = chartCard(g2, { title: 'reliability of the top skeleton (10 bins of its probability)',
    legend: [{ name: 'observed frequency it is the truth', color, kind: 'box' }, { name: 'perfect calibration', color: 'var(--ref)', kind: 'dash' }],
    table: () => simpleTable(['bin', 'mean predicted', 'observed', 'n'], cb.map((c) => [`${c.bin / 10}-${(c.bin + 1) / 10}`, fmtNum(c.conf, 3), fmtNum(c.acc, 3), c.n])) });
  customPanel(c2.chartEl, (t, h) => ({
    grid: { left: 44, right: 12, top: 10, bottom: 28 }, tooltip: { ...h.tipBase, trigger: 'item', formatter: (p) => `predicted ${fmtNum(p.value[0], 3)}<br>observed <b>${fmtNum(p.value[1], 3)}</b><br>n ${p.value[2]}` },
    xAxis: { type: 'value', min: 0, max: 1, name: 'predicted', nameLocation: 'end', ...h.axis, splitLine: { show: false } },
    yAxis: { type: 'value', min: 0, max: 1, ...h.axis, splitLine: { lineStyle: { color: t.grid } } },
    series: [
      { name: 'diag', type: 'line', data: [[0, 0], [1, 1]], symbol: 'none', lineStyle: { color: t.ref, type: 'dashed', width: 1 }, silent: true, tooltip: { show: false } },
      { name: 'observed', type: 'scatter', data: cb.map((c) => [c.conf, c.acc, c.n]), color, symbolSize: (v) => 6 + Math.min(10, Math.sqrt(v[2])), itemStyle: { borderColor: t.surface, borderWidth: 2 } },
    ],
  }));
}
