// Runs list: one row per run dir under --runs.
import { fmtNum, runColor, sparkSVG } from '../charts.js';
import { ago, alertRow, esc, pct, statusPill } from '../ui.js';

function meter(frac, label) {
  if (frac == null || !Number.isFinite(frac)) return '<span class="muted">–</span>';
  const w = Math.max(0, Math.min(1, frac)) * 100;
  return `<span class="meter" title="${esc(label)}"><span class="bar"><span style="width:${w.toFixed(0)}%"></span></span>${pct(frac)}</span>`;
}

export function render({ main, data }) {
  const runs = data.runs;
  if (!runs.length) {
    main.innerHTML = `<div class="card notice">No runs under <code>${esc(data.root)}</code> (a run is any directory with a
      <code>train_log.jsonl</code>).</div>`;
    return;
  }
  const rows = runs.map((r) => {
    const color = runColor(r.id);
    const href = `#/run/${encodeURIComponent(r.id)}/overview`;
    const upd = r.update != null ? `${r.update.toLocaleString()}${r.total_updates ? ` / ${r.total_updates.toLocaleString()}` : ''}` : '–';
    const hours = r.train_hours != null ? `${fmtNum(r.train_hours, 3)} h` : '–';
    const wall = r.wall_hours != null ? `<div class="muted small">session wall ${fmtNum(r.wall_hours, 3)} h</div>` : '';
    const elo = r.elo != null ? `${fmtNum(r.elo, 4)}<div class="muted small">± ${fmtNum(1.96 * (r.elo_se ?? 0), 3)} @ u${r.elo_update}</div>` : '–';
    const host = r.host_mem_frac != null ? `${meter(r.host_mem_frac, 'host memory used')}<div class="muted small">${fmtNum(r.host_avail_gb, 3)} GB free</div>` : '<span class="muted">–</span>';
    const gpu = meter(r.gpu_mem_frac, 'GPU peak / limit');
    const alerts = r.alerts.length ? `<div class="alert-list">${r.alerts.slice(0, 3).map((a) => alertRow(a, false)).join('')}` +
      `${r.alerts.length > 3 ? `<span class="muted">+${r.alerts.length - 3} more</span>` : ''}</div>` : '<span class="muted small">none</span>';
    const st = r.status;
    const age = st.hb_age ?? st.log_age;
    return `<tr>
      <td><a class="run-name" href="${href}"><span class="run-swatch" style="background:${color}"></span>${esc(r.id)}</a>
        <div class="muted small">${esc(r.recipe ?? '')} · ${esc(r.env ?? '')} · ${r.n_sessions} session${r.n_sessions === 1 ? '' : 's'}</div></td>
      <td>${statusPill(st)}<div class="muted small">${esc(st.phase ?? '')} · ${ago(age)} ago</div></td>
      <td class="num">${upd}</td>
      <td class="num">${hours}${wall}</td>
      <td class="num">${elo}</td>
      <td>${sparkSVG(r.elo_spark, color)}</td>
      <td class="num">${fmtNum(r.battles_per_sec, 3)}</td>
      <td>${host}</td>
      <td>${gpu}</td>
      <td>${alerts}</td>
    </tr>`;
  }).join('');
  main.innerHTML = `<h1>Runs</h1>
    <table class="runs">
      <thead><tr><th>run</th><th>status</th><th class="num">update</th><th class="num">train hours</th>
        <th class="num">Elo (latest fit)</th><th>Elo trend</th><th class="num">battles/s</th><th>host memory</th>
        <th>GPU memory</th><th>open alerts</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}
