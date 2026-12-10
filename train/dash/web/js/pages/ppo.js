// PPO health: synced small multiples (one measure per panel, shared crosshair and zoom; no dual axes).
import { runColor, tokens } from '../charts.js';
import { esc, metricPanel, statusPill } from '../ui.js';
import { banner } from './overview.js';

export const title = 'PPO health';

const PANELS = [
  ['pg_loss', 'policy loss'], ['v_loss', 'value loss'], ['explained_var', 'explained variance'],
  ['entropy', 'entropy'], ['entropy_norm', 'normalised entropy (entropy / log #legal)'], ['kl_uniform', 'KL(uniform || π)'], ['approx_kl', 'approx KL', 'target_kl'],
  ['epochs_used', 'epochs used (target-KL early stop)', 'max_epochs'], ['clipfrac', 'clip fraction'], ['grad_norm', 'grad norm'],
  ['grad_clip_frac', 'grad-clip fraction (norm > max_grad_norm)'],
  ['adv_std', 'advantage std'], ['lr', 'learning rate'],
];
const NONFINITE = ['nonfinite/value', 'nonfinite/logp', 'nonfinite/reward', 'nonfinite/v_final', 'nonfinite/adv',
  'nonfinite/params', 'skipped_nonfinite_grad', 'belief/nonfinite'];

export function render(ctx) {
  const { main, run, x } = ctx;
  const m = run.metrics(), cfg = run.meta.config || {};
  const color = runColor(run.id);
  main.innerHTML = `<h1><span class="run-swatch" style="background:${color}"></span>${esc(run.id)} ${statusPill(run.meta.status)}</h1>
    ${banner(run.meta.alerts || [])}
    <p class="muted small">Each panel draws the raw value per log line (thin, faint) and its EMA (thick, solid; smoothing slider), keyed on the panel. Drag-zoom with the mouse wheel; the crosshair and zoom are shared by every panel.</p>
    <div class="grid" id="ppo"></div>`;
  const grid = main.querySelector('#ppo');
  for (const [key, name, ref] of PANELS) {
    const refLines = [];
    if (ref === 'target_kl' && cfg.target_kl > 0) refLines.push({ y: cfg.target_kl, label: `target_kl ${cfg.target_kl}` });
    if (ref === 'max_epochs' && cfg.max_epochs > 0) refLines.push({ y: cfg.max_epochs, label: `max_epochs ${cfg.max_epochs}` });
    metricPanel(grid, { title: name, specs: [{ key, color }], rows: m, x, ctx, refLines });
  }
  const present = NONFINITE.filter((k) => m.some((r) => k in r));
  const ser = tokens().series;
  metricPanel(grid, { title: 'non-finite counts (should stay 0)', rows: m, x, ctx,
    specs: present.map((k, i) => ({ key: k, name: k.replace('nonfinite/', ''), color: ser[i % 8] })) });
}
