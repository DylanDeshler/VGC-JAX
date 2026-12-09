// System: throughput, GPU and host memory against their limits, evaluation cost.
import { runColor, tokens } from '../charts.js';
import { esc, metricPanel, statusPill } from '../ui.js';
import { banner } from './overview.js';

export const title = 'System';

const lastFinite = (rows, k) => { for (let i = rows.length - 1; i >= 0; i--) if (Number.isFinite(rows[i][k])) return rows[i][k]; return null; };

export function render(ctx) {
  const { main, run, x } = ctx;
  const m = run.metrics(), ev = run.evals();
  const color = runColor(run.id);
  const t = tokens();
  main.innerHTML = `<h1><span class="run-swatch" style="background:${color}"></span>${esc(run.id)} ${statusPill(run.meta.status)}</h1>
    ${banner(run.meta.alerts || [])}
    <h2>Throughput</h2><div class="grid" id="thr"></div>
    <h2>Memory (dashed: limit)</h2><div class="grid" id="mem"></div>
    <h2>Evaluation cost</h2><div class="grid" id="evc"></div>`;
  const thr = main.querySelector('#thr');
  metricPanel(thr, { title: 'battles / s', specs: [{ key: 'battles_per_sec', color }], rows: m, x, ctx });
  metricPanel(thr, { title: 'decisions / s', specs: [{ key: 'decisions_per_sec', color }], rows: m, x, ctx });
  metricPanel(thr, { title: 'env steps / s', specs: [{ key: 'env_steps_per_sec', color }], rows: m, x, ctx });
  metricPanel(thr, { title: 'seconds / update', specs: [{ key: 'sec_per_update', color }], rows: m, x, ctx });

  const mem = main.querySelector('#mem');
  const gpuLim = lastFinite(m, 'gpu/bytes_limit');
  metricPanel(mem, { title: 'GPU memory (GB)', rows: m, x, ctx,
    specs: [{ key: 'gpu/peak_bytes_in_use', name: 'peak in use', color: t.series[0] }, { key: 'gpu/bytes_in_use', name: 'in use', color: t.series[1] }],
    refLines: gpuLim != null ? [{ y: gpuLim, label: `limit ${gpuLim.toFixed(1)} GB` }] : [] });
  // host: used = total - available (all lines, eval lines included: eval peaks matter)
  const all = run.kept().filter((r) => Number.isFinite(r['host/mem_available_gb']) || Number.isFinite(r['host/rss_gb']))
    .map((r) => ({ ...r, 'host/used_gb': Number.isFinite(r['host/mem_total_gb']) ? r['host/mem_total_gb'] - r['host/mem_available_gb'] : null }));
  const hostTot = lastFinite(all, 'host/mem_total_gb');
  metricPanel(mem, { title: 'host memory (GB)', rows: all, x, ctx,
    specs: [{ key: 'host/used_gb', name: 'system used', color: t.series[0] }, { key: 'host/rss_gb', name: 'trainer RSS', color: t.series[1] },
      { key: 'host/hwm_gb', name: 'trainer peak RSS', color: t.series[2] }],
    refLines: hostTot != null ? [{ y: hostTot, label: `total ${hostTot.toFixed(1)} GB` }] : [] });
  if (!all.length) mem.insertAdjacentHTML('beforeend', '<p class="muted small">No host/* fields: the trainer reports host memory on Linux only (/proc).</p>');

  const evc = main.querySelector('#evc');
  metricPanel(evc, { title: 'eval seconds', specs: [{ key: 'eval_seconds', color }], rows: ev, x, ctx });
}
