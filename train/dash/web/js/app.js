// Router, global controls (x axis, EMA smoothing, auto-refresh, theme) and the page registry.
// Pages: #/ (runs) and #/run/<id>/<page>. To add a page (evaluation, league, behaviour, belief, compare, replays):
// write js/pages/<name>.js exporting {title, render(ctx)} (optional noAutoRefresh: skip auto-refresh re-renders) and
// register it in RUN_PAGES below.
import { getJSON, runData } from './api.js';
import { disposeAll, hasECharts, makeX } from './charts.js';
import { esc } from './ui.js';
import * as runsPage from './pages/runs.js';
import * as overview from './pages/overview.js';
import * as ppo from './pages/ppo.js';
import * as system from './pages/system.js';
import * as evaluation from './pages/evaluation.js';
import * as league from './pages/league.js';
import * as behaviour from './pages/behaviour.js';
import * as belief from './pages/belief.js';
import * as replays from './pages/replays.js';

const RUN_PAGES = { overview, ppo, evaluation, league, behaviour, belief, system, replays };

const store = window.localStorage;
const state = {
  x: store.getItem('dash.x') || 'update',
  smoothing: parseFloat(store.getItem('dash.ema') ?? '0.6'),
  refresh: parseInt(store.getItem('dash.refresh') ?? '15', 10),
  theme: new URLSearchParams(location.search).get('theme') || store.getItem('dash.theme') || 'auto',  // ?theme= for screenshots
};

const $ = (id) => document.getElementById(id);
const main = $('main');

function applyTheme() {
  if (state.theme === 'auto') delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = state.theme;
  $('ctl-theme').textContent = `theme: ${state.theme}`;
}

function route() {
  const h = location.hash.replace(/^#\/?/, '');
  const m = h.match(/^run\/([^/]+)(?:\/(\w+))?/);
  if (m) return { run: decodeURIComponent(m[1]), page: RUN_PAGES[m[2]] ? m[2] : 'overview' };
  return { run: null, page: 'runs' };
}

function renderTabs(r) {
  const tabs = $('tabs');
  const runs = `<a href="#/" class="${r.run ? '' : 'active'}">Runs</a>`;
  if (!r.run) { tabs.innerHTML = runs; return; }
  const id = encodeURIComponent(r.run);
  tabs.innerHTML = runs + Object.entries(RUN_PAGES)
    .map(([k, p]) => `<a href="#/run/${id}/${k}" class="${r.page === k ? 'active' : ''}">${esc(p.title)}</a>`).join('');
}

// Keep the user's zoom across re-renders (auto-refresh redraws the page).
let zoom = null;
function saveZoom() {
  const c = [...document.querySelectorAll('[_echarts_instance_]')].map((el) => window.echarts.getInstanceByDom(el))
    .find((ch) => ch && ch.getOption()?.dataZoom?.length);
  const dz = c?.getOption().dataZoom[0];
  zoom = dz && (dz.start > 0 || dz.end < 100) ? { start: dz.start, end: dz.end } : null;
}
function restoreZoom() {
  if (!zoom) return;
  const c = [...document.querySelectorAll('[_echarts_instance_]')].map((el) => window.echarts.getInstanceByDom(el))
    .find((ch) => ch && ch.getOption()?.dataZoom?.length);
  c?.dispatchAction({ type: 'dataZoom', start: zoom.start, end: zoom.end });   // connected charts follow
}

let rendering = false;
let lastRoute = '';
async function render(force = false) {
  if (rendering) return;
  rendering = true;
  try {
    const r = route();
    const key = `${r.run}|${r.page}`;
    if (key !== lastRoute) { zoom = null; lastRoute = key; } else if (hasECharts()) saveZoom();
    renderTabs(r);
    if (!hasECharts()) {
      main.innerHTML = `<div class="card notice"><b>ECharts is missing.</b> Run <code>uv run python train/dash/fetch_assets.py</code>
        (downloads the pinned echarts.min.js into train/dash/web/vendor/) and reload.</div>`;
      return;
    }
    if (!r.run) {
      const data = await getJSON('/api/runs');
      disposeAll();
      runsPage.render({ main, data, state });
      $('footer').textContent = `runs under ${data.root} · ${data.runs.length} found · ${new Date().toLocaleTimeString()}`;
      return;
    }
    const run = runData(r.run);
    if (!force && RUN_PAGES[r.page].noAutoRefresh && main.dataset.rendered === key) return;   // e.g. the replay viewer
    const grew = await run.refresh();
    if (!grew && !force && main.dataset.rendered === key) return;
    const metrics = run.metrics();
    const x = makeX(state.x, metrics);
    const kept = run.kept();
    const resumeXs = run.segments.filter((s) => s.index > 0).map((s) => kept.find((rec) => rec._seg === s.index))
      .filter(Boolean).map((rec) => x.of(rec)).filter((v) => v != null);
    const evalXs = [...new Set(run.evals().map((rec) => rec.update))].map((u) => x.fromUpdate(u)).filter((v) => v != null);
    disposeAll();
    main.innerHTML = '';
    await RUN_PAGES[r.page].render({ main, run, state, x, resumeXs, evalXs, group: `g-${r.page}` });
    main.dataset.rendered = key;
    restoreZoom();
    const st = run.meta?.status;
    $('footer').textContent = `${run.meta?.dir ?? ''} · ${run.records.length} log lines (${kept.length} after resume dedupe, ` +
      `${run.segments.length} session${run.segments.length === 1 ? '' : 's'}) · ${st?.reason ?? ''} · ${new Date().toLocaleTimeString()}`;
  } catch (e) {
    console.error(e);
    main.innerHTML = `<div class="card notice lv-red"><b>Error:</b> ${esc(e.message)}</div>`;
  } finally {
    rendering = false;
  }
}

let timer = null;
function schedule() {
  clearInterval(timer);
  if (state.refresh > 0) timer = setInterval(() => { if (!document.hidden) render(); }, state.refresh * 1000);
}

function init() {
  applyTheme();
  $('ctl-x').value = state.x;
  $('ctl-ema').value = state.smoothing;
  $('ctl-ema-out').textContent = state.smoothing.toFixed(2);
  $('ctl-refresh').value = String(state.refresh);
  $('ctl-x').addEventListener('change', (e) => { state.x = e.target.value; store.setItem('dash.x', state.x); zoom = null; render(true); });
  $('ctl-ema').addEventListener('input', (e) => { $('ctl-ema-out').textContent = (+e.target.value).toFixed(2); });
  $('ctl-ema').addEventListener('change', (e) => { state.smoothing = +e.target.value; store.setItem('dash.ema', state.smoothing); render(true); });
  $('ctl-refresh').addEventListener('change', (e) => { state.refresh = +e.target.value; store.setItem('dash.refresh', state.refresh); schedule(); });
  $('ctl-theme').addEventListener('click', () => {
    state.theme = { auto: 'light', light: 'dark', dark: 'auto' }[state.theme];
    store.setItem('dash.theme', state.theme);
    applyTheme();
    render(true);
  });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (state.theme === 'auto') render(true); });
  window.addEventListener('hashchange', () => render(true));
  render(true);
  schedule();
}

init();
