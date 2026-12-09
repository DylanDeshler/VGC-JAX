// Battles list.
import { api } from '../api.js';
import { esc } from '/shared/js/ui.js';

export async function render(main) {
  const rows = await api('/api/battles');
  const tr = rows.map((b) => `<tr><td><a class="run-name" href="#/battle/${b.id}">${esc(b.title)}</a></td><td>${esc(b.source || '')}</td>
    <td>${esc((b.format || '').toUpperCase())}</td><td class="num">${b.turns}</td><td>${esc(b.result || '')}</td>
    <td>${new Date((b.updated || 0) * 1000).toLocaleString()}</td><td><a href="#/analysis/${b.id}">analysis</a></td></tr>`).join('');
  main.innerHTML = `<h1>Battles <a class="btn" href="#/new">New battle</a></h1>
    ${rows.length ? `<table class="runs"><tr><th>battle</th><th>source</th><th>format</th><th class="num">turns</th><th>winner</th><th>updated</th><th></th></tr>${tr}</table>`
    : '<div class="card notice">No battles yet. <a href="#/new">Import a Showdown replay or enter a battle by hand.</a></div>'}`;
}
