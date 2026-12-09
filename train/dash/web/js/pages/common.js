// Shared bits of the run pages: header (run swatch, status, alert banner), opponent colours, eval-line helpers,
// the selected-evaluation control shared by League / Behaviour.
import { runColor, tokens } from '../charts.js';
import { esc, statusPill } from '../ui.js';
import { banner } from './overview.js';

export function pageHead(run, note = '') {
  const color = runColor(run.id);
  return `<h1><span class="run-swatch" style="background:${color}"></span>${esc(run.id)} ${statusPill(run.meta.status)}</h1>
    ${banner(run.meta.alerts || [])}${note ? `<p class="muted small">${note}</p>` : ''}`;
}

// Colour = opponent (stable slots): random, heuristic, snapshots (mean), checkpoints.
export function oppColor(name) {
  const s = tokens().series;
  if (name === 'random') return s[2];
  if (name === 'heuristic') return s[1];
  if (name === 'snapshots' || /^u\d+$/.test(name)) return s[6];
  return s[3];
}

export const isSnap = (name) => /^u\d+$/.test(name);
export function oppOrder(a, b) {
  const k = (n) => (n === 'random' ? [0, 0] : n === 'heuristic' ? [0, 1] : isSnap(n) ? [1, -parseInt(n.slice(1), 10)] : [2, 0]);
  const [x, y] = [k(a), k(b)];
  return x[0] - y[0] || x[1] - y[1] || String(a).localeCompare(String(b));
}

// Eval lines with derived 'eval/snapshots/<k>' = mean over the snapshot opponents of that line.
export function withSnapshotMeans(evals, keys = ['win', 'score', 'turns', 'finished']) {
  return evals.map((r) => {
    const out = { ...r };
    for (const k of keys) {
      const vs = Object.entries(r).filter(([kk, v]) => /^eval\/u\d+\//.test(kk) && kk.endsWith(`/${k}`) && Number.isFinite(v)).map(([, v]) => v);
      if (vs.length) out[`eval/snapshots/${k}`] = vs.reduce((a, b) => a + b, 0) / vs.length;
    }
    return out;
  });
}

// The evaluation (diag update) selected on League / Behaviour; persists across auto-refresh re-renders.
const selected = new Map();
export function evalSelector(container, run, onChange, label = 'evaluation') {
  const us = run.diags.map((d) => d.update);
  if (!us.length) return null;
  let u = selected.get(run.id);
  if (u == null || !us.includes(u)) u = us[us.length - 1];
  const wrap = document.createElement('div');
  wrap.className = 'pagectl';
  wrap.innerHTML = `<label>${esc(label)} <select>${us.slice().reverse().map((v) => `<option value="${v}" ${v === u ? 'selected' : ''}>update ${v}${v === us[us.length - 1] ? ' (latest)' : ''}</option>`).join('')}</select></label>`;
  container.appendChild(wrap);
  wrap.querySelector('select').addEventListener('change', (e) => { selected.set(run.id, +e.target.value); onChange(+e.target.value); });
  selected.set(run.id, u);
  return u;
}

export function section(main, title, id, note = '') {
  main.insertAdjacentHTML('beforeend', `<h2>${esc(title)}</h2>${note ? `<p class="muted small">${note}</p>` : ''}<div class="grid" id="${id}"></div>`);
  return main.querySelector(`#${id}`);
}

export const pctFmt = (v, d = 1) => (v == null || !Number.isFinite(v) ? '–' : `${(100 * v).toFixed(d)}%`);
