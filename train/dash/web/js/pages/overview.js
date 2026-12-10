// Overview: alert banner, KPI tiles, Elo-vs-update hero (latest fit, ±1.96 SE, bot references), sparkline grid.
import { eloHero, fmtNum, runColor, seriesRows, sparkPanel, tokens } from '../charts.js';
import { alertRow, esc, rawEmaKey, statusPill, tile } from '../ui.js';

export const title = 'Overview';

const SPARKS = [
  ['pg_loss', 'policy loss'], ['v_loss', 'value loss'], ['entropy', 'entropy'], ['approx_kl', 'approx KL'],
  ['explained_var', 'explained variance'], ['clipfrac', 'clip fraction'], ['win_rate_vs_hof', 'win rate vs HoF'],
  ['ep_turns', 'battle length (turns)'], ['trunc_rate', 'truncation rate'], ['battles_per_sec', 'battles / s'],
  ['eval/random/win', 'eval win vs random', 'eval'], ['eval/heuristic/win', 'eval win vs heuristic', 'eval'],
];

const last = (rows, k) => { for (let i = rows.length - 1; i >= 0; i--) if (Number.isFinite(rows[i][k])) return rows[i]; return null; };

export function banner(alerts) {
  if (!alerts.length) return `<div class="card banner ok"><div class="row"><b><span aria-hidden="true">✓︎</span> no open alerts</b></div></div>`;
  return `<div class="card banner">${alerts.map((a) => alertRow(a)).join('')}</div>`;
}

export function render(ctx) {
  const { main, run, x, state } = ctx;
  const m = run.metrics(), ev = run.evals(), meta = run.meta, elo = run.elo, cfg = meta.config || {};
  const color = runColor(run.id);
  const lm = m[m.length - 1] || {};
  const curve = elo.curve || [];
  const lastElo = curve[curve.length - 1];
  const heur = elo.bots?.heuristic;
  const eRand = last(ev, 'eval/random/win'), eHeur = last(ev, 'eval/heuristic/win');
  const tiles = [
    tile('update', (meta.heartbeat?.update ?? lm.update ?? '–').toLocaleString(),
      `${cfg.total_updates ? `of ${cfg.total_updates.toLocaleString()} · ` : ''}${fmtNum(lm.env_steps, 3)} env steps`),
    tile('Elo (latest fit)', lastElo ? fmtNum(lastElo.elo, 4) : '–',
      lastElo ? `± ${fmtNum(1.96 * (lastElo.se ?? 0), 3)} @ u${lastElo.update}${heur ? ` · heuristic ${fmtNum(heur.elo, 4)}` : ''}` : 'no evaluation yet'),
    tile('eval win rate', eRand ? `${fmtNum(100 * eRand['eval/random/win'], 3)}%` : '–',
      `vs random${eHeur ? ` · ${fmtNum(100 * eHeur['eval/heuristic/win'], 3)}% vs heuristic` : ''}${eRand ? ` @ u${eRand.update}` : ''}`),
    tile('battles / s', fmtNum(lm.battles_per_sec, 3), `${fmtNum(lm.decisions_per_sec, 3)} decisions/s · ${fmtNum(lm.sec_per_update, 3)} s/update`),
    tile('train hours', fmtNum(lm.train_hours, 3), `this session wall ${fmtNum(lm.wall_hours, 3)} h`),
    tile('explained variance', fmtNum(lm.explained_var, 3), `entropy ${fmtNum(lm.entropy, 3)}`),
    tile('sessions', String(run.segments.length), `${(meta.sessions || []).length} in sessions.jsonl`),
  ].join('');
  main.innerHTML = `<h1><span class="run-swatch" style="background:${color}"></span>${esc(run.id)} ${statusPill(meta.status)}</h1>
    ${banner(meta.alerts || [])}
    <div class="tiles">${tiles}</div>
    <h2>Elo vs ${esc(x.label)} (latest Bradley-Terry fit; random bot = 0)</h2>
    <div class="card">
      <div class="legend" style="padding:6px 10px 0">
        <span><span class="sw" style="border-color:${color}"></span>snapshot rating</span>
        <span><span class="sw band" style="background:${color}"></span>±1.96 SE</span>
        <span><span class="sw dash" style="border-color:${tokens().ref}; border-top-style:dotted"></span>random bot</span>
        <span><span class="sw dash" style="border-color:${tokens().ref}"></span>heuristic bot</span>
        <span><span class="sw dot" style="background:${tokens().text2}"></span>eval/elo as logged at the time (stale: superseded by refits)</span>
      </div>
      <div class="hero" id="elo-hero"></div>
    </div>
    <h2>Recent trends</h2>
    <div class="legend">${state.smoothing > 0 ? `${rawEmaKey(color)}<span class="muted">eval panels: one point per evaluation, raw only</span>` : '<span class="muted">raw values (EMA smoothing is off)</span>'}</div>
    <div class="grid sparks" id="sparks"></div>`;
  const hero = main.querySelector('#elo-hero');
  if (curve.length) {
    eloHero(hero, { curve, x, color, bots: elo.bots, stale: ev.filter((r) => Number.isFinite(r['eval/elo'])), resumeXs: ctx.resumeXs });
  } else {
    hero.innerHTML = '<p class="muted" style="padding:12px">No Elo fit yet (elo/ratings.json appears after the first evaluation).</p>';
  }
  const grid = main.querySelector('#sparks');
  for (const [k, name, kind] of SPARKS) {
    const rows = seriesRows(kind === 'eval' ? ev : m, k, x);
    const el = document.createElement('div');
    el.className = 'card panel spark';
    const lv = rows.length ? fmtNum(rows[rows.length - 1][1], 4) : '–';
    el.innerHTML = `<div class="ptitle"><span>${esc(name)}</span><span class="latest">${lv}</span></div><div class="chart"></div>`;
    grid.appendChild(el);
    if (rows.length > 1) sparkPanel(el.querySelector('.chart'), { rows, color, smoothing: kind === 'eval' ? 0 : state.smoothing, x, group: ctx.group });
    else el.querySelector('.chart').innerHTML = '<span class="muted small">no data</span>';
  }
}
