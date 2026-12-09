// Small keyboard-friendly widgets: autocomplete input.
import { esc } from '/shared/js/ui.js';
import { sprite } from '/shared/js/battle_ui.js';

// autocomplete(el, {items: [{id, label, hint}], onPick(id), placeholder, sprites, value})
export function autocomplete(el, opt) {
  el.innerHTML = `<input type="search" placeholder="${esc(opt.placeholder || '')}" value="${esc(opt.value || '')}" autocomplete="off"><div class="list" hidden></div>`;
  const inp = el.querySelector('input');
  const list = el.querySelector('.list');
  let hits = [], hl = 0;
  const norm = (s) => String(s).toLowerCase().replace(/[^a-z0-9]/g, '');
  const draw = () => {
    const q = norm(inp.value);
    if (!q) { list.hidden = true; return; }
    const pre = [], mid = [];
    for (const it of opt.items) { const n = norm(it.label); if (n.startsWith(q)) pre.push(it); else if (n.includes(q)) mid.push(it); }
    hits = [...(opt.first || []).filter((it) => norm(it.label).includes(q)), ...pre, ...mid].filter((x, i, a) => a.findIndex((y) => y.id === x.id) === i).slice(0, 12);
    hl = 0;
    list.innerHTML = hits.map((it, i) => `<div data-i="${i}" class="${i === hl ? 'hl' : ''}">${opt.sprites ? sprite(it.id, false, 'tiny') : ''}<span>${esc(it.label)}</span>${it.hint ? `<span class="muted small">${esc(it.hint)}</span>` : ''}</div>`).join('');
    list.hidden = !hits.length;
    list.querySelectorAll('div').forEach((d) => d.addEventListener('mousedown', (e) => { e.preventDefault(); pick(+d.dataset.i); }));
  };
  const pick = (i) => { const it = hits[i]; if (!it) return; inp.value = opt.keep ? it.label : ''; list.hidden = true; opt.onPick(it.id); };
  inp.addEventListener('input', draw);
  inp.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { hl = Math.min(hl + 1, hits.length - 1); e.preventDefault(); }
    else if (e.key === 'ArrowUp') { hl = Math.max(hl - 1, 0); e.preventDefault(); }
    else if (e.key === 'Enter') { e.preventDefault(); e.stopPropagation(); pick(hl); return; }
    else if (e.key === 'Escape') { list.hidden = true; return; } else return;
    list.querySelectorAll('div').forEach((d, i) => d.classList.toggle('hl', i === hl));
  });
  inp.addEventListener('blur', () => setTimeout(() => { list.hidden = true; }, 150));
  return inp;
}
