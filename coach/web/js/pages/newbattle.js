// New battle: route A (Showdown replay URL / pasted log) or route B (manual guided entry: setup).
import { api, coachDex } from '../api.js';
import { esc } from '/shared/js/ui.js';
import { sprite, spName } from '/shared/js/battle_ui.js';
import { autocomplete } from './widgets.js';

const store = window.localStorage;
const S = { route: store.getItem('coach.route') || 'manual', sets: [], opp: [], bring: [], leads: [], oppLeads: [], format: 'bo1' };

export async function render(main) {
  const dex = await coachDex();
  main.innerHTML = `<h1>New battle</h1>
    <div class="tabs2"><button data-r="manual" class="${S.route === 'manual' ? 'on' : ''}">Enter by hand (Champions)</button>
    <button data-r="showdown" class="${S.route === 'showdown' ? 'on' : ''}">Import a Showdown replay</button></div>
    <div class="two">
      <div class="card pad col"><b>Your team</b><span class="small muted">Paste your team (PokePaste / Showdown export; Stat Points in the EVs or SPs line). Kept in this browser for next time.</span>
        <textarea id="paste" placeholder="Incineroar @ Sitrus Berry&#10;Ability: Intimidate&#10;EVs: 32 HP / 14 Def / 20 SpD&#10;Careful Nature&#10;- Fake Out&#10;...">${esc(store.getItem('coach.paste') || '')}</textarea>
        <div id="teamview" class="small"></div></div>
      <div class="card pad col" id="routebox"></div>
    </div>`;
  main.querySelectorAll('.tabs2 button').forEach((b) => b.addEventListener('click', () => { S.route = b.dataset.r; store.setItem('coach.route', S.route); render(main); }));
  const pasteEl = main.querySelector('#paste');
  const parse = async () => {
    store.setItem('coach.paste', pasteEl.value);
    if (!pasteEl.value.trim()) { S.sets = []; main.querySelector('#teamview').innerHTML = ''; drawRoute(); return; }
    const r = await api('/api/team/parse', { paste: pasteEl.value });
    S.sets = r.sets;
    S.bring = S.bring.filter((i) => i < S.sets.length); S.leads = S.leads.filter((i) => S.bring.includes(i));
    main.querySelector('#teamview').innerHTML = `${r.sets.map((s) => `<span class="chip">${esc(spName(s.species))}</span>`).join(' ')}
      ${[...r.warnings, ...r.errors].map((w) => `<div class="warn">⚠︎ ${esc(w)}</div>`).join('')}`;
    drawRoute();
  };
  let tm = null;
  pasteEl.addEventListener('input', () => { clearTimeout(tm); tm = setTimeout(parse, 300); });
  const box = main.querySelector('#routebox');
  function drawRoute() { if (S.route === 'showdown') drawShowdown(box); else drawManual(box, dex); }
  await parse();
}

function drawShowdown(box) {
  box.innerHTML = `<b>Showdown replay</b>
    <label class="col small">Replay URL (fetched once from replay.pokemonshowdown.com, nothing else is sent)
      <input type="url" id="url" placeholder="https://replay.pokemonshowdown.com/gen9championsvgc2026regmd-1234567890"></label>
    <label class="col small">... or paste the battle log (the replay's "Download" / log text)
      <textarea id="logtext" style="min-height:120px"></textarea></label>
    <div class="row"><label class="small">your Showdown name <input type="text" id="me" value="${esc(store.getItem('coach.me') || '')}"></label>
      <label class="small">or side <select id="side"><option value="">by name</option><option value="p1">p1</option><option value="p2">p2</option></select></label></div>
    <div class="row"><button class="primary" id="go">Import</button><span id="msg" class="small"></span></div>`;
  box.querySelector('#go').addEventListener('click', async () => {
    const msg = box.querySelector('#msg');
    msg.className = 'small muted'; msg.textContent = 'importing ...';
    const me = box.querySelector('#me').value.trim();
    store.setItem('coach.me', me);
    try {
      const r = await api('/api/import/showdown', { url: box.querySelector('#url').value.trim() || null, text: box.querySelector('#logtext').value,
        paste: document.getElementById('paste').value, me, side: box.querySelector('#side').value || null });
      location.hash = `#/battle/${r.transcript.id}`;
    } catch (e) { msg.className = 'small err'; msg.textContent = e.message; }
  });
}

function drawManual(box, dex) {
  const legal = Object.keys(dex.species).filter((k) => !dex.species[k].battle_forme);
  const own = S.sets.map((s, i) => {
    const b = S.bring.includes(i), l = S.leads.includes(i);
    return `<div class="pick ${b ? 'on' : ''}" data-i="${i}" tabindex="0" title="click: bring / unbring; shift+click or L: lead">${sprite(s.species, false, 'small')}
      <span>${esc(spName(s.species))}</span><span class="tag">${l ? `lead ${S.leads.indexOf(i) + 1}` : b ? 'brought' : '&nbsp;'}</span></div>`;
  }).join('');
  const opp = S.opp.map((sp, i) => `<div class="pick ${S.oppLeads.includes(i) ? 'on' : ''}" data-o="${i}" tabindex="0" title="click: lead toggle; x: remove">${sprite(sp, false, 'small')}
      <span>${esc(spName(sp))}</span><span class="tag">${S.oppLeads.includes(i) ? `lead ${S.oppLeads.indexOf(i) + 1}` : '&nbsp;'}</span></div>`).join('');
  box.innerHTML = `<b>Manual entry: setup</b>
    <div class="row small"><label>format <select id="fmt"><option value="bo1" ${S.format === 'bo1' ? 'selected' : ''}>Bo1 (closed sheets)</option><option value="bo3" ${S.format === 'bo3' ? 'selected' : ''}>Bo3 (open team sheets)</option></select></label>
      <label>title <input type="text" id="title" placeholder="e.g. ranked game vs Kingambit TR"></label></div>
    <div class="small muted">Opponent's team preview: type a species and press Enter (6).</div>
    <div class="row"><div class="ac" id="oppac"></div><button id="oppclear" class="small">clear</button></div>
    <div class="picks" id="opp">${opp || '<span class="muted small">no species yet</span>'}</div>
    <div id="sheetbox" style="display:${S.format === 'bo3' ? 'block' : 'none'}"><span class="small muted">Opponent's open team sheet (optional, paste)</span><textarea id="opppaste" style="min-height:90px">${esc(S.oppPaste || '')}</textarea></div>
    <div class="small muted">Your four brought Pokemon (click) and two leads (shift+click, in slot order a then b). Opponent's leads: click two of its species.</div>
    <div class="picks" id="own">${own || '<span class="muted small">paste your team first</span>'}</div>
    <div class="row"><button class="primary" id="go">Start battle</button><span id="msg" class="small"></span></div>`;
  autocomplete(box.querySelector('#oppac'), {
    placeholder: 'opponent species', items: legal.map((k) => ({ id: k, label: dex.species[k].name })), sprites: true,
    onPick: (id) => { if (S.opp.length < 6 && !S.opp.includes(id)) S.opp.push(id); drawManual(box, dex); box.querySelector('#oppac input').focus(); },
  });
  box.querySelector('#oppclear').addEventListener('click', () => { S.opp = []; S.oppLeads = []; drawManual(box, dex); });
  box.querySelector('#fmt').addEventListener('change', (e) => { S.format = e.target.value; drawManual(box, dex); });
  const sheet = box.querySelector('#opppaste'); if (sheet) sheet.addEventListener('input', () => { S.oppPaste = sheet.value; });
  box.querySelectorAll('#own .pick').forEach((el) => {
    const act = (lead) => {
      const i = +el.dataset.i;
      if (lead) {
        if (S.leads.includes(i)) S.leads = S.leads.filter((x) => x !== i);
        else if (S.leads.length < 2) { S.leads.push(i); if (!S.bring.includes(i) && S.bring.length < 4) S.bring.push(i); }
      } else if (S.bring.includes(i)) { S.bring = S.bring.filter((x) => x !== i); S.leads = S.leads.filter((x) => x !== i); } else if (S.bring.length < 4) S.bring.push(i);
      drawManual(box, dex);
    };
    el.addEventListener('click', (e) => act(e.shiftKey));
    el.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); act(false); } if (e.key.toLowerCase() === 'l') act(true); });
  });
  box.querySelectorAll('#opp .pick').forEach((el) => {
    const i = +el.dataset.o;
    const tog = () => { if (S.oppLeads.includes(i)) S.oppLeads = S.oppLeads.filter((x) => x !== i); else if (S.oppLeads.length < 2) S.oppLeads.push(i); drawManual(box, dex); };
    el.addEventListener('click', tog);
    el.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); tog(); } if (e.key === 'x' || e.key === 'Delete') { S.opp.splice(i, 1); S.oppLeads = []; drawManual(box, dex); } });
  });
  box.querySelector('#go').addEventListener('click', async () => {
    const msg = box.querySelector('#msg');
    try {
      const r = await api('/api/manual/new', { paste: document.getElementById('paste').value, opp_species: S.opp, format: S.format,
        opp_paste: S.format === 'bo3' ? S.oppPaste : null, brought: S.bring, leads: S.leads, opp_leads: S.oppLeads,
        title: box.querySelector('#title').value.trim() || null });
      S.opp = []; S.oppLeads = []; S.bring = []; S.leads = [];
      location.hash = `#/battle/${r.transcript.id}`;
    } catch (e) { msg.className = 'small err'; msg.textContent = e.message; }
  });
}
