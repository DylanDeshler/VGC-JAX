// Belief (Bo1 closed team sheets): posterior sharpness and the belief-update health counters over training.
// Replay-based calibration (true-skeleton posterior vs turn, reliability diagram) arrives with playback (P3).
import { runColor } from '../charts.js';
import { esc, metricPanel } from '../ui.js';
import { pageHead, section } from './common.js';

export const title = 'Belief';

export function render(ctx) {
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
  main.insertAdjacentHTML('beforeend', `<h2>Calibration (from replays)</h2>
    <div class="card placeholder"><b>Placeholder: needs replay capture (design 13, P3 playback).</b>
    <p class="muted small">Planned: probability the belief puts on the opponent's true skeleton vs turn, and a reliability diagram
    (predicted vs observed frequency) from the captured evaluation battles in <code>replays/</code>. The training log carries
    only the aggregates above; the true sheets needed for calibration are stored with each replay.</p></div>`);
}
