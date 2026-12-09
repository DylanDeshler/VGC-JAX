// coach router: #/ (battles), #/new, #/battle/<id> (transcript editor / manual entry), #/analysis/<id>.
import { api } from './api.js';
import { loadDex } from '/shared/js/battle_ui.js';
import * as home from './pages/home.js';
import * as newb from './pages/newbattle.js';
import * as editor from './pages/editor.js';
import * as analysis from './pages/analysis.js';

const store = window.localStorage;
let theme = new URLSearchParams(location.search).get('theme') || store.getItem('coach.theme') || 'auto';
const $ = (id) => document.getElementById(id);

function applyTheme() {
  if (theme === 'auto') delete document.documentElement.dataset.theme; else document.documentElement.dataset.theme = theme;
  $('ctl-theme').textContent = `theme: ${theme}`;
}
$('ctl-theme').addEventListener('click', () => {
  theme = { auto: 'light', light: 'dark', dark: 'auto' }[theme]; store.setItem('coach.theme', theme); applyTheme();
});

function route() {
  const h = location.hash.replace(/^#\/?/, '');
  let m = /^battle\/([\w-]+)/.exec(h); if (m) return { page: editor, id: m[1], tab: 'battle' };
  m = /^analysis\/([\w-]+)/.exec(h); if (m) return { page: analysis, id: m[1], tab: 'analysis' };
  if (h.startsWith('new')) return { page: newb, tab: 'new' };
  return { page: home, tab: 'home' };
}

function tabs(r) {
  const id = r.id;
  $('tabs').innerHTML = `<a href="#/" class="${r.tab === 'home' ? 'active' : ''}">Battles</a><a href="#/new" class="${r.tab === 'new' ? 'active' : ''}">New battle</a>` +
    (id ? `<a href="#/battle/${id}" class="${r.tab === 'battle' ? 'active' : ''}">Transcript</a><a href="#/analysis/${id}" class="${r.tab === 'analysis' ? 'active' : ''}">Analysis</a>` : '');
}

async function info() {
  try {
    const i = await api('/api/info');
    $('ckpt').textContent = i.ckpt ? `policy ${i.agent?.player || i.ckpt}${i.ready ? '' : i.loading ? ' (loading ...)' : i.error ? ' (error)' : ''}` : 'no policy (--ckpt)';
    if (!i.ready && i.loading) setTimeout(info, 3000);
  } catch (_) { /* offline */ }
}

async function render() {
  const r = route();
  tabs(r);
  const main = $('main');
  try { await r.page.render(main, r); } catch (e) { main.innerHTML = `<div class="card notice err">${String(e.message || e)}</div>`; console.error(e); }
}

applyTheme();
await loadDex();
window.addEventListener('hashchange', render);
info();
render();
