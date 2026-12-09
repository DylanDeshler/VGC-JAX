// Transcript editor: turn list, readable log, your choices per decision (fixable), raw protocol per turn, and for
// manual battles the guided turn entry (actions -> order -> outcomes -> end of turn -> replacements).
import { api, coachDex, calcStats, parseHP, hpText, toID } from '../api.js';
import { esc } from '/shared/js/ui.js';
import { sprite, spName, moveName, logLineHTML, sideHTML, fieldHTML } from '/shared/js/battle_ui.js';
import { autocomplete } from './widgets.js';

const NEEDS_TARGET = new Set(['normal', 'any', 'adjacentFoe', 'adjacentAlly', 'adjacentAllyOrSelf']);
const SPREAD = new Set(['allAdjacentFoes', 'allAdjacent']);
const STATUSES = ['', 'brn', 'par', 'psn', 'tox', 'slp', 'frz'];
const CANT = { moved: 'moved', flinch: 'flinched', par: 'fully paralysed', slp: 'asleep', frz: 'frozen', fainted: 'fainted first / no action' };
const WEATHER_LINE = { sunnyday: 'SunnyDay', raindance: 'RainDance', sandstorm: 'Sandstorm', snowscape: 'Snowscape' };
const SIDE_MOVES = new Set(['tailwind', 'reflect', 'lightscreen', 'auroraveil', 'safeguard', 'mist']);

let P = null;          // {t, decisions, model, warnings}
let DEX = null;
let view = { turn: null, history: [] };
let W = null;          // turn-entry wizard state

export async function render(main, r) {
  DEX = await coachDex();
  P = await api(`/api/battle?id=${r.id}`);
  if (view.id !== r.id) view = { id: r.id, turn: null, history: [] };
  draw(main);
}

const T = () => P.transcript;
const own = () => T().side;
const opp = () => (T().side === 'p1' ? 'p2' : 'p1');
const isManual = () => T().source === 'manual';
const turns = () => P.model.turns || [];
const ended = () => !!(P.model.end || {}).winner;

function turnRanges() {
  const L = T().lines; const out = [];
  let cur = { n: 0, a: 0 };
  L.forEach((ln, i) => { if (ln.startsWith('|turn|')) { cur.b = i; out.push(cur); cur = { n: +ln.split('|')[2], a: i }; } });
  cur.b = L.length; out.push(cur);
  return out;
}

function draw(main) {
  const t = T();
  const nT = turns().length;
  if (view.turn == null) view.turn = isManual() && !ended() ? nT + 1 : 0;
  const tl = [`<button data-t="0" class="${view.turn === 0 ? 'cur' : ''}">start</button>`]
    .concat(turns().map((x) => `<button data-t="${x.n}" class="${view.turn === x.n ? 'cur' : ''}">${x.n}</button>`))
    .concat(isManual() && !ended() ? [`<button data-t="${nT + 1}" class="${view.turn === nT + 1 ? 'cur' : ''}" title="enter the next turn">+ turn ${nT + 1}</button>`] : []);
  main.innerHTML = `<h1>${esc(t.title || t.id)} <span class="small muted">${esc(t.source)} · ${esc((t.format || '').toUpperCase())} · you are ${esc(t.side)}${ended() ? ` · winner ${esc(P.model.end.winner)}` : ''}</span>
      <a class="btn" href="#/analysis/${t.id}">Analysis</a><button id="del" class="small">delete</button></h1>
    ${P.warnings.length ? `<div class="card notice warn small">${P.warnings.slice(0, 12).map((w) => `⚠︎ ${esc(w)}`).join('<br>')}${P.warnings.length > 12 ? `<br>... ${P.warnings.length - 12} more` : ''}</div>` : ''}
    <div class="card pad row small"><b>Turns</b><div class="turnlist">${tl.join('')}</div>
      ${isManual() && view.history.length ? '<button id="undo" title="undo the last save">Undo</button>' : ''}</div>
    <div class="two" style="margin-top:10px">
      <div class="col"><div class="card pad" id="board"></div><div class="card pad"><b>Log</b><div class="logbox" id="log"></div></div>
        <div class="card pad"><details><summary class="small">Protocol lines of this turn (advanced edit)</summary><textarea id="raw"></textarea>
          <div class="row"><button id="rawsave">Save lines</button><span class="small muted">edits replace this turn's lines; Showdown protocol</span></div></details></div></div>
      <div class="col" id="right"></div>
    </div>`;
  main.querySelectorAll('.turnlist button').forEach((b) => b.addEventListener('click', () => { view.turn = +b.dataset.t; W = null; draw(main); }));
  main.querySelector('#del').addEventListener('click', async () => { if (confirm('Delete this battle?')) { await api('/api/battle/delete', { id: t.id }); location.hash = '#/'; } });
  const undo = main.querySelector('#undo');
  if (undo) undo.addEventListener('click', async () => { const m = view.history.pop(); P = await api('/api/manual/apply', { id: t.id, model: m }); view.turn = Math.min(view.turn, (P.model.turns || []).length + 1); W = null; draw(main); });
  drawLog(main);
  drawRaw(main);
  if (isManual() && view.turn === turns().length + 1 && !ended()) drawEntry(main);
  else if (isManual() && view.turn > 0 && turns()[view.turn - 1]?.ui) drawEntry(main, turns()[view.turn - 1].ui);
  else drawChoices(main);
}

function drawLog(main) {
  const rg = turnRanges().find((x) => x.n === Math.min(view.turn, turns().length)) || turnRanges()[0];
  const L = T().lines.slice(rg.a, rg.b);
  main.querySelector('#log').innerHTML = L.map((ln) => {
    if (ln.startsWith('|turn|')) return `<div class="turnhead">Turn ${esc(ln.split('|')[2])}</div>`;
    const h = logLineHTML(ln);
    return h ? `<div class="logline">${h}</div>` : '';
  }).join('') || '<span class="muted small">(nothing yet)</span>';
}

function drawRaw(main) {
  const rg = turnRanges().find((x) => x.n === view.turn);
  const ta = main.querySelector('#raw');
  if (!rg) { ta.value = ''; ta.disabled = true; return; }
  ta.value = T().lines.slice(rg.a, rg.b).join('\n');
  main.querySelector('#rawsave').addEventListener('click', async () => {
    const L = T().lines.slice();
    const repl = ta.value.split('\n').map((x) => x.trim()).filter((x) => x.startsWith('|'));
    L.splice(rg.a, rg.b - rg.a, ...repl);
    P = await api('/api/battle', { id: T().id, lines: L });
    draw(main);
  });
}

// -------------------------------------------------------------------------------------------- choices (any source)
function slotOptions(dec, k) {
  const t = T();
  const opts = [{ v: JSON.stringify({ kind: 'unknown' }), l: 'unknown' }];
  const team = t.team;
  if (dec.phase === 'move') {
    const name = activeAt(dec, k);
    const st = team.find((x) => x.name === name) || team.find((x) => toID(x.species) === toID(name));
    if (st) {
      for (const mv of st.moves) {
        const info = DEX.moves[mv] || {};
        const tgts = NEEDS_TARGET.has(info.target) ? [`${opp()}a`, `${opp()}b`, `${own()}${'ab'[1 - k]}`] : [null];
        for (const tg of tgts) for (const mega of [false, true]) {
          if (mega && !(DEX.species[st.species]?.megas || []).length) continue;
          opts.push({ v: JSON.stringify({ kind: 'move', move: mv, target: tg, mega }), l: `${mega ? 'Mega + ' : ''}${moveName(mv)}${tg ? ` -> ${tg}` : ''}` });
        }
      }
    }
  }
  t.brought.forEach((i) => opts.push({ v: JSON.stringify({ kind: 'switch', sheet: i }), l: `switch to ${spName(team[i].species)}` }));
  opts.push({ v: JSON.stringify({ kind: 'pass' }), l: 'pass' });
  return opts;
}

function activeAt(dec, k) {
  let name = '';
  const want = `${own()}${'ab'[k]}`;
  T().lines.slice(0, dec.cut).forEach((ln) => { const p = ln.split('|'); if ((p[1] === 'switch' || p[1] === 'drag') && p[2].startsWith(want + ':')) name = p[2].split(': ')[1]; });
  return name;
}

function drawChoices(main) {
  const el = main.querySelector('#right');
  main.querySelector('#board').style.display = 'none';      // the board is drawn by the manual wizard (analysis shows it per decision)
  const decs = P.decisions.filter((d) => d.turn === view.turn && d.phase !== 'preview');
  const prev = P.decisions.find((d) => d.phase === 'preview');
  const ch = T().choices || {};
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const rows = decs.map((d) => {
    const c = ch[d.key] || [{ kind: 'unknown' }, { kind: 'unknown' }];
    return `<div class="outcome"><div class="head"><b>${esc(d.key)}</b> <span class="muted small">${d.phase === 'switch' ? 'forced switch' : 'move decision'}</span></div>
      ${[0, 1].map((k) => {
        const norm = (x) => { const y = { ...x }; delete y.why; if (y.kind === 'move' && y.target === undefined) y.target = null; return y; };
        const opts = slotOptions(d, k);
        const cur = norm(c[k] || { kind: 'unknown' });
        let hit = opts.findIndex((o) => same(JSON.parse(o.v), cur));
        if (hit < 0) { opts.push({ v: JSON.stringify(cur), l: JSON.stringify(cur) }); hit = opts.length - 1; }
        return `<div class="hitrow">slot ${'ab'[k]} (${esc(activeAt(d, k) || '-')}) <select data-key="${esc(d.key)}" data-k="${k}">${opts.map((o, i) => `<option value='${esc(o.v)}' ${i === hit ? 'selected' : ''}>${esc(o.l)}</option>`).join('')}</select>
          ${c[k]?.why ? `<span class="muted">(${esc(c[k].why)})</span>` : ''}</div>`;
      }).join('')}</div>`;
  }).join('');
  const team = T().team;
  const brought = `<div class="row small">brought (leads first): ${T().brought.map((i, j) => `<select data-b="${j}">${team.map((s, x) => `<option value="${x}" ${x === i ? 'selected' : ''}>${esc(spName(s.species))}</option>`).join('')}</select>`).join('')}</div>`;
  el.innerHTML = `<div class="card pad"><b>Your choices</b> <span class="small muted">${T().source === 'showdown' ? 'read back from the replay: a flinch, sleep or a faint before moving hides the choice; a redirected target shows the new one. Fix them here.' : 'as entered'}</span>
    ${view.turn === 0 ? brought + (prev ? '' : '') : ''}${rows || '<p class="small muted">no decision in this turn</p>'}<div class="row"><button class="primary" id="savech">Save choices</button><span id="msg" class="small"></span></div></div>`;
  el.querySelector('#savech').addEventListener('click', async () => {
    const c = JSON.parse(JSON.stringify(T().choices || {}));
    el.querySelectorAll('select[data-key]').forEach((s) => { const key = s.dataset.key; c[key] = c[key] || [{ kind: 'unknown' }, { kind: 'unknown' }]; c[key][+s.dataset.k] = JSON.parse(s.value); });
    const body = { id: T().id, choices: c };
    const bs = [...el.querySelectorAll('select[data-b]')].map((s) => +s.value);
    if (bs.length === 4) { body.brought = bs; c['0:preview'] = { kind: 'team', order: bs }; }
    P = await api('/api/battle', body);
    el.querySelector('#msg').textContent = 'saved';
  });
}

// -------------------------------------------------------------------------------------------- guided turn entry
function monAt(board, slot) { return (board.sides[slot.slice(0, 2)] || []).find((m) => m.slot === slot); }
function ownSet(name, species) { return T().team.find((x) => x.name === name) || T().team.find((x) => x.species === species); }
function megaUsed(side) {
  const all = [...(P.model.start || []), ...turns().flatMap((x) => [...(x.events || []), ...(x.replace || [])])];
  return all.some((e) => e.t === 'mega' && e.slot.startsWith(side));
}
function speedOf(slot, board) {
  const m = monAt(board, slot); if (!m) return 0;
  if (slot.startsWith(own())) { const st = ownSet(m.name, m.species); if (st) return calcStats(DEX, toID(m.species), st.evs, st.nature).spe; }
  return calcStats(DEX, toID(m.species), [0, 0, 0, 0, 0, 0], 'serious').spe;
}

async function drawEntry(main, saved) {
  const el = main.querySelector('#right');
  const n = view.turn;
  const board = await api('/api/manual/board', { id: T().id, model: P.model, turn: n });
  if (!W || W.n !== n) {
    W = saved ? JSON.parse(JSON.stringify(saved)) : { n, acts: {}, order: [], out: {}, resid: {}, replace: {}, extra: '', end: '' };
    W.n = n;
  }
  W.board = board;
  const slots = [`${own()}a`, `${own()}b`, `${opp()}a`, `${opp()}b`].filter((s) => { const m = monAt(board, s); return m && !m.fainted; });
  const b = document.getElementById('board');
  b.innerHTML = boardHTML(board);
  el.innerHTML = `<div class="card pad"><b>Turn ${n}: 1. what each Pokemon did</b> <span class="small muted">keys: 1-4 move · s switch · m Mega · t target · Tab next</span>
      <div id="acts"></div></div>
    <div class="card pad"><b>2. order</b> <span class="small muted">drag (or Alt+↑/↓) to match what happened</span><ol class="order" id="order"></ol></div>
    <div class="card pad"><b>3. outcomes</b> <span class="small muted">HP after each hit in % (your side: % or exact like 123/201); 0 faints</span><div id="outs"></div></div>
    <div class="card pad"><b>4. end of turn</b><div id="resid"></div>
      <details><summary class="small">extra protocol lines (anything not covered)</summary><textarea id="extra" style="min-height:60px" placeholder="|-sideend|p2: opponent|move: Tailwind">${esc(W.extra || '')}</textarea></details>
      <div id="repl"></div>
      <div class="row small">battle over after this turn? <button data-end="" class="${!W.end ? 'on' : ''}">no</button><button data-end="${own()}" class="${W.end === own() ? 'on' : ''}">I won</button><button data-end="${opp()}" class="${W.end === opp() ? 'on' : ''}">I lost</button></div></div>
    <div class="card pad row"><button class="primary" id="saveturn">Save turn ${n} <span class="kbd">Ctrl+Enter</span></button><span id="msg" class="small"></span></div>`;
  const redraw = () => { drawActs(el, board, slots); drawOrder(el, board); drawOuts(el, board); drawResid(el, board); drawRepl(el, board); };
  W.redraw = redraw;
  redraw();
  el.querySelectorAll('[data-end]').forEach((x) => x.addEventListener('click', () => { W.end = x.dataset.end; el.querySelectorAll('[data-end]').forEach((y) => y.classList.toggle('on', y === x)); }));
  el.querySelector('#extra').addEventListener('input', (e) => { W.extra = e.target.value; });
  const save = async () => {
    const msg = el.querySelector('#msg');
    try {
      const turn = buildTurn(board);
      const model = JSON.parse(JSON.stringify(P.model));
      view.history.push(JSON.parse(JSON.stringify(P.model)));
      model.turns = (model.turns || []).slice(0, n - 1);
      model.turns.push(turn);
      model.end = { winner: W.end || '' };
      P = await api('/api/manual/apply', { id: T().id, model });
      W = null;
      view.turn = ended() ? n : n + 1;
      draw(main);
    } catch (e) { msg.className = 'small err'; msg.textContent = e.message; console.error(e); }
  };
  el.querySelector('#saveturn').addEventListener('click', save);
  el.onkeydown = (e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); save(); } };
}

function boardHTML(board) {
  // the replay viewer's board (shared sideHTML / fieldHTML) from the manual board state
  const v = { field: { weather: board.field.weather, terrain: board.field.terrain, pseudo: board.field.trickroom ? [{ id: 'trickroom', turns: 0 }] : [] }, sides: [] };
  for (const s of ['p1', 'p2']) {
    const mons = (board.sides[s] || []).map((m, i) => ({ ...(s === own() ? ownKnown(m) : {}), b: i, species: toID(m.species), slot: m.slot ? 'ab'.indexOf(m.slot[2]) : -1,
      hp_pct: m.fainted ? 0 : m.hp.hp, hp: m.hp.exact ?? null, maxhp: m.hp.exact != null ? m.maxhp : null, status: m.status, fainted: m.fainted,
      boosts: m.boosts || {}, volatiles: [], ...(s === own() ? ownKnown(m) : { item: m.item || '', ability: m.ability || '', item_known: !!m.item, ability_known: !!m.ability }) }));
    v.sides.push({ left: 4 - mons.filter((m) => m.fainted).length, mega_used: megaUsed(s), conditions: (board.field.side_conditions?.[s] || []).map((id) => ({ id, turns: 0 })), mons, unseen: s === own() ? 0 : Math.max(0, 4 - mons.length) });
  }
  const label = (s) => (s === own() ? 'you' : 'opponent');
  return `${sideHTML(v, opp() === 'p1' ? 0 : 1, false, false, label(opp()))}${fieldHTML(v.field)}${sideHTML(v, own() === 'p1' ? 0 : 1, true, false, label(own()))}`;
}

function ownKnown(m) {
  const st = ownSet(m.name, toID(m.species));
  return { item: m.item ?? st?.item ?? '', ability: m.ability || st?.ability || '', item_known: true, ability_known: true };
}

function movesFor(slot, board) {
  const m = monAt(board, slot);
  if (slot.startsWith(own())) { const st = ownSet(m.name, toID(m.species)); return { known: st ? st.moves : [], all: st ? st.moves : [] }; }
  const sp = toID(m.species);
  const sheet = (T().opp_sheet || []).find((x) => x.species === sp || sp.startsWith(x.species));
  const base = DEX.species[sp] || DEX.species[toID(DEX.species[sp]?.base)] || {};
  const learn = sheet ? sheet.moves : (base.learn?.length ? base.learn : (DEX.species[toID((base.base || '').toLowerCase())]?.learn || []));
  return { known: [...new Set([...(m.moves || []), ...(sheet ? sheet.moves : [])])], all: learn };
}

function benchFor(slot, board) {
  const side = slot.slice(0, 2);
  const active = new Set((board.sides[side] || []).filter((m) => m.slot && !m.fainted).map((m) => m.name));
  const fainted = new Set((board.sides[side] || []).filter((m) => m.fainted).map((m) => m.name));
  if (side === own()) return T().brought.map((i) => T().team[i]).filter((s) => !active.has(s.name) && !fainted.has(s.name)).map((s) => ({ name: s.name, species: s.species }));
  const seen = (board.sides[side] || []).map((m) => m.name);
  const nBench = (board.sides[side] || []).length;
  const out = (board.sides[side] || []).filter((m) => !m.slot && !m.fainted).map((m) => ({ name: m.name, species: toID(m.species) }));
  if (nBench < 4) T().opp_species.forEach((sp) => { const nm = DEX.species[sp]?.base || DEX.species[sp]?.name; if (!seen.includes(nm) && !out.some((o) => o.name === nm)) out.push({ name: nm, species: sp }); });
  return out;
}

function canMega(slot, board) {
  const m = monAt(board, slot); if (!m || megaUsed(slot.slice(0, 2)) || /-Mega/.test(m.details)) return false;
  const sp = toID(m.species);
  if (slot.startsWith(own())) { const st = ownSet(m.name, sp); return !!(st && (DEX.species[sp]?.megas || []).length && /ite( [XYZ])?$|ite$/.test(DEX.items[st.item] || '')); }
  return (DEX.species[sp]?.megas || []).length > 0;
}

function drawActs(el, board, slots) {
  const box = el.querySelector('#acts');
  box.innerHTML = slots.map((s) => {
    const m = monAt(board, s); const a = W.acts[s] || {};
    const mv = movesFor(s, board);
    const info = DEX.moves[a.move] || {};
    const tg = a.kind === 'move' && NEEDS_TARGET.has(info.target)
      ? `<span class="small muted">target</span> ${[`${opp()}a`, `${opp()}b`, `${own()}a`, `${own()}b`].filter((x) => x !== s && monAt(board, x)).map((x) => `<button data-tg="${x}" class="${a.target === x ? 'on' : ''}">${esc(spName(toID(monAt(board, x).species)))}${x.startsWith(s.slice(0, 2)) ? ' (ally)' : ''}</button>`).join('')}` : '';
    return `<div class="slotrow" data-slot="${s}" tabindex="0"><div class="who">${sprite(toID(m.species), s.startsWith(own()), 'tiny')}<b>${esc(m.name)}</b> <span class="muted">${s}${s.startsWith(own()) ? ' (you)' : ''}</span></div>
      <div class="col"><div class="btns">${mv.known.map((x, i) => `<button data-mv="${x}" class="${a.move === x ? 'on' : ''}">${esc(moveName(x))}${i < 4 && s.startsWith(own()) ? `<span class="kbd">${i + 1}</span>` : ''}</button>`).join('')}
        ${!s.startsWith(own()) ? '<span class="ac" data-acmv></span>' : ''}
        ${canMega(s, board) ? `<button data-mega class="toggle ${a.mega ? 'on' : ''}">Mega<span class="kbd">m</span></button>` : ''}</div>
        <div class="btns"><span class="small muted">switch</span>${benchFor(s, board).map((x) => `<button data-sw="${esc(x.name)}" data-sp="${x.species}" class="${a.kind === 'switch' && a.to === x.name ? 'on' : ''}">${esc(spName(x.species))}</button>`).join('')}
        <button data-none class="${a.kind === 'none' ? 'on' : ''}" title="no action seen">none</button></div>
        ${tg ? `<div class="btns">${tg}</div>` : ''}${a.move && !mv.known.includes(a.move) ? `<div class="small">picked: <b>${esc(moveName(a.move))}</b></div>` : ''}</div></div>`;
  }).join('');
  box.querySelectorAll('.slotrow').forEach((row) => {
    const s = row.dataset.slot;
    const set = (a) => { W.acts[s] = { ...(W.acts[s] || {}), ...a }; if (a.kind === 'move' && NEEDS_TARGET.has(DEX.moves[a.move]?.target) && !W.acts[s].target) W.acts[s].target = defaultTarget(s, board, a.move); W.order = []; W.redraw(); refocus(s); };
    row.querySelectorAll('[data-mv]').forEach((x) => x.addEventListener('click', () => set({ kind: 'move', move: x.dataset.mv, target: null })));
    row.querySelectorAll('[data-sw]').forEach((x) => x.addEventListener('click', () => set({ kind: 'switch', to: x.dataset.sw, species: x.dataset.sp, move: null })));
    row.querySelectorAll('[data-tg]').forEach((x) => x.addEventListener('click', () => set({ target: x.dataset.tg })));
    const mg = row.querySelector('[data-mega]'); if (mg) mg.addEventListener('click', () => set({ mega: !(W.acts[s] || {}).mega }));
    row.querySelector('[data-none]').addEventListener('click', () => set({ kind: 'none', move: null }));
    const ac = row.querySelector('[data-acmv]');
    if (ac) {
      const mv = movesFor(s, board);
      autocomplete(ac, { placeholder: 'other move', items: mv.all.map((x) => ({ id: x, label: DEX.moves[x]?.name || x })), onPick: (id) => set({ kind: 'move', move: id, target: null }) });
    }
    row.addEventListener('keydown', (e) => {
      if (e.target.tagName === 'INPUT') return;
      const mv = movesFor(s, board).known;
      if (/^[1-9]$/.test(e.key) && mv[+e.key - 1]) { e.preventDefault(); set({ kind: 'move', move: mv[+e.key - 1], target: null }); }
      else if (e.key === 'm' && row.querySelector('[data-mega]')) set({ mega: !(W.acts[s] || {}).mega });
      else if (e.key === 't') { const ts = [...row.querySelectorAll('[data-tg]')].map((x) => x.dataset.tg); if (ts.length) { const i = ts.indexOf((W.acts[s] || {}).target); set({ target: ts[(i + 1) % ts.length] }); } }
      else if (e.key === 's') { const sw = row.querySelector('[data-sw]'); if (sw) sw.focus(); }
    });
  });
}
function refocus(s) { const r = document.querySelector(`.slotrow[data-slot="${s}"]`); if (r) r.focus(); }
function defaultTarget(s, board, move) {
  const t = DEX.moves[move]?.target;
  if (t === 'adjacentAlly') return `${s.slice(0, 2)}${s[2] === 'a' ? 'b' : 'a'}`;
  const foe = s.startsWith('p1') ? 'p2' : 'p1';
  return [`${foe}a`, `${foe}b`].find((x) => monAt(board, x) && !monAt(board, x).fainted) || `${foe}a`;
}

function defaultOrder(board) {
  const acts = Object.entries(W.acts).filter(([, a]) => a && (a.kind === 'move' || a.kind === 'switch'));
  const tr = board.field.trickroom;
  return acts.map(([s]) => s).sort((x, y) => {
    const a = W.acts[x], b = W.acts[y];
    const ka = a.kind === 'switch' ? -100 : (DEX.moves[a.move]?.prio || 0), kb = b.kind === 'switch' ? -100 : (DEX.moves[b.move]?.prio || 0);
    if (ka !== kb) return (a.kind === 'switch' ? -1 : b.kind === 'switch' ? 1 : kb - ka);
    const sa = speedOf(x, board), sb = speedOf(y, board);
    return tr ? sa - sb : sb - sa;
  });
}

function drawOrder(el, board) {
  const valid = Object.entries(W.acts).filter(([, a]) => a && (a.kind === 'move' || a.kind === 'switch')).map(([s]) => s);
  if (!W.order.length || W.order.some((s) => !valid.includes(s)) || valid.some((s) => !W.order.includes(s))) W.order = defaultOrder(board);
  const ol = el.querySelector('#order');
  const label = (s) => { const a = W.acts[s]; const m = monAt(board, s); return `${esc(m.name)} <span class="muted">${s}</span> ${a.mega ? '<b>Mega</b> + ' : ''}${a.kind === 'switch' ? `switches to ${esc(spName(a.species))}` : `${esc(moveName(a.move))}${a.target ? ` -> ${esc(a.target)}` : ''}`}`; };
  ol.innerHTML = W.order.map((s, i) => `<li draggable="true" data-s="${s}" tabindex="0"><span class="n">${i + 1}</span><span style="flex:1">${label(s)}</span><button data-up class="small">↑</button><button data-dn class="small">↓</button></li>`).join('') || '<span class="muted small">pick actions first</span>';
  const move = (i, d) => { const j = i + d; if (j < 0 || j >= W.order.length) return; [W.order[i], W.order[j]] = [W.order[j], W.order[i]]; drawOrder(el, board); drawOuts(el, board); ol.querySelectorAll('li')[j]?.focus(); };
  let dragI = null;
  ol.querySelectorAll('li').forEach((li, i) => {
    li.querySelector('[data-up]').addEventListener('click', () => move(i, -1));
    li.querySelector('[data-dn]').addEventListener('click', () => move(i, 1));
    li.addEventListener('keydown', (e) => { if (e.altKey && e.key === 'ArrowUp') { e.preventDefault(); move(i, -1); } if (e.altKey && e.key === 'ArrowDown') { e.preventDefault(); move(i, 1); } });
    li.addEventListener('dragstart', () => { dragI = i; li.classList.add('drag'); });
    li.addEventListener('dragend', () => li.classList.remove('drag'));
    li.addEventListener('dragover', (e) => e.preventDefault());
    li.addEventListener('drop', (e) => { e.preventDefault(); if (dragI == null || dragI === i) return; const [x] = W.order.splice(dragI, 1); W.order.splice(i, 0, x); dragI = null; drawOrder(el, board); drawOuts(el, board); });
  });
}

function hitTargets(s, a, board) {
  const info = DEX.moves[a.move] || {};
  const foe = s.startsWith('p1') ? 'p2' : 'p1';
  const ally = `${s.slice(0, 2)}${s[2] === 'a' ? 'b' : 'a'}`;
  const alive = (x) => monAt(board, x) && !monAt(board, x).fainted;
  if (info.target === 'allAdjacentFoes') return [`${foe}a`, `${foe}b`].filter(alive);
  if (info.target === 'allAdjacent') return [`${foe}a`, `${foe}b`, ally].filter(alive);
  if (NEEDS_TARGET.has(info.target) && a.target) return [a.target];
  return [];
}

function protectedBefore(slot, idx) {
  return W.order.slice(0, idx).some((s) => { const a = W.acts[s]; return s === slot && a.kind === 'move' && (DEX.moves[a.move]?.hints || []).includes('protect'); });
}

function drawOuts(el, board) {
  const box = el.querySelector('#outs');
  box.innerHTML = W.order.map((s, idx) => {
    const a = W.acts[s]; const m = monAt(board, s);
    const o = W.out[s] = W.out[s] || {};
    if (a.kind === 'switch') {
      const sp = a.species;
      const abils = entryAbilities(s, a.to, sp);
      if (o.entry === undefined) o.entry = s.startsWith(own()) && abils.length ? abils[0] : '';
      return `<div class="outcome" data-s="${s}"><div class="head">${idx + 1}. ${esc(m.name)} -> <b>${esc(spName(sp))}</b></div>
        <div class="hitrow">HP <input class="hp" data-f="swhp" value="${esc(o.swhp ?? '')}" placeholder="${s.startsWith(own()) ? 'current' : '100'}">
        ${abils.map((ab) => `<button class="toggle ${o.entry === ab ? 'on' : ''}" data-entry="${ab}">${esc(DEX.abilities[ab] || ab)}</button>`).join('')}</div></div>`;
    }
    const info = DEX.moves[a.move] || {};
    const hints = info.hints || [];
    if (!o.cant) o.cant = 'moved';
    const tg = hitTargets(s, a, board);
    o.hits = o.hits || {};
    const dmg = info.cat !== 'Status';
    const rows = tg.map((x) => {
      const h = o.hits[x] = o.hits[x] || {};
      if (h.block === undefined) h.block = protectedBefore(x, idx);
      if (h.flinch === undefined) h.flinch = hints.includes('flinch') && a.move === 'fakeout';
      const tm = monAt(board, x);
      const tog = (k, l) => `<button class="toggle ${h[k] ? 'on' : ''}" data-hit="${x}" data-k="${k}">${l}</button>`;
      return `<div class="hitrow">-> <b>${esc(tm ? tm.name : x)}</b>
        ${dmg ? `HP <input class="hp" data-hit="${x}" data-k="hp" value="${esc(h.hp ?? '')}" placeholder="${tm ? hpText(tm.hp) : ''}">` : ''}
        ${dmg ? tog('crit', 'crit') + tog('se', 'super eff.') + tog('nve', 'not very eff.') : ''}${tog('immune', 'immune')}${tog('miss', 'miss')}${tog('block', 'protected')}
        ${a.move === 'fakeout' || hints.includes('flinch') ? tog('flinch', 'flinched') : ''}
        <select data-hit="${x}" data-k="status">${STATUSES.map((st) => `<option ${h.status === st ? 'selected' : ''} value="${st}">${st || 'status'}</option>`).join('')}</select>
        <input type="text" size="9" data-hit="${x}" data-k="boosts" value="${esc(h.boosts ?? defaultTargetBoosts(info, a.move))}" placeholder="stats: atk -1"></div>`;
    }).join('');
    const own_ = s.startsWith(own());
    const st = own_ ? ownSet(m.name, toID(m.species)) : null;
    const selfSrc = info.recoil ? 'Recoil' : info.drain ? 'drain' : st?.item === 'lifeorb' && dmg ? 'item: Life Orb' : '';
    return `<div class="outcome" data-s="${s}"><div class="head">${idx + 1}. ${esc(m.name)}${a.mega ? ' <b>Mega Evolves</b>,' : ''} <b>${esc(moveName(a.move))}</b>
        <select data-f="cant">${Object.entries(CANT).map(([k, l]) => `<option value="${k}" ${o.cant === k ? 'selected' : ''}>${l}</option>`).join('')}</select></div>
      ${o.cant === 'moved' ? `${rows}<div class="hitrow muted">self: HP <input class="hp" data-f="selfhp" value="${esc(o.selfhp ?? '')}" placeholder="${hpText(m.hp)}">
        <select data-f="selfsrc">${['', 'item: Life Orb', 'Recoil', 'drain', 'item: Sitrus Berry', 'item: Leftovers'].map((x) => `<option ${(o.selfsrc ?? selfSrc) === x ? 'selected' : ''} value="${x}">${x || 'source'}</option>`).join('')}</select>
        stats <input type="text" size="9" data-f="selfboosts" value="${esc(o.selfboosts ?? defaultSelfBoosts(info))}" placeholder="e.g. spe +1">
        item used <input type="text" size="10" data-f="enditem" value="${esc(o.enditem ?? '')}" placeholder="e.g. Focus Sash">
        ability <input type="text" size="10" data-f="ability" value="${esc(o.ability ?? '')}" placeholder="revealed"></div>
        ${hints.includes('selfswitch') ? `<div class="hitrow">then switched to ${benchFor(s, board).map((x) => `<button data-ss="${esc(x.name)}" data-sp="${x.species}" class="${o.ss?.name === x.name ? 'on' : ''}">${esc(spName(x.species))}</button>`).join('')}
          <button data-ss="" class="${o.ss && !o.ss.name ? 'on' : ''}">stayed in</button></div>` : ''}` : ''}</div>`;
  }).join('') || '<span class="muted small">-</span>';
  box.querySelectorAll('.outcome').forEach((div) => {
    const s = div.dataset.s; const o = W.out[s];
    div.querySelectorAll('[data-f]').forEach((inp) => inp.addEventListener(inp.tagName === 'SELECT' ? 'change' : 'input', () => { o[inp.dataset.f] = inp.value; if (inp.dataset.f === 'cant') { drawOuts(el, board); } drawRepl(el, board); }));
    div.querySelectorAll('[data-ss]').forEach((b) => b.addEventListener('click', () => { o.ss = { name: b.dataset.ss, species: b.dataset.sp }; drawOuts(el, board); }));
    div.querySelectorAll('[data-entry]').forEach((b) => b.addEventListener('click', () => { o.entry = o.entry === b.dataset.entry ? '' : b.dataset.entry; drawOuts(el, board); }));
    div.querySelectorAll('[data-hit]').forEach((inp) => {
      const h = o.hits[inp.dataset.hit];
      if (inp.tagName === 'BUTTON') inp.addEventListener('click', () => { h[inp.dataset.k] = !h[inp.dataset.k]; if (inp.dataset.k === 'se' && h.se) h.nve = false; if (inp.dataset.k === 'nve' && h.nve) h.se = false; drawOuts(el, board); });
      else inp.addEventListener(inp.tagName === 'SELECT' ? 'change' : 'input', () => { h[inp.dataset.k] = inp.value; if (inp.dataset.k === 'hp') drawRepl(el, board); });
    });
  });
}

function boostText(b, sign = 1) { return Object.entries(b || {}).map(([k, v]) => `${k} ${v * sign > 0 ? '+' : ''}${v * sign}`).join(', '); }
function defaultTargetBoosts(info, move) { if (move === 'partingshot') return 'atk -1, spa -1'; return info.boosts && info.target !== 'self' && info.cat === 'Status' ? boostText(info.boosts) : ''; }
function defaultSelfBoosts(info) { return info.self_boosts ? boostText(info.self_boosts) : info.boosts && info.target === 'self' ? boostText(info.boosts) : ''; }
function parseBoosts(s) {
  const out = [];
  String(s || '').split(',').forEach((p) => { const m = /^\s*(atk|def|spa|spd|spe|accuracy|evasion)\s*([+-]\d)\s*$/i.exec(p); if (m) out.push([m[1].toLowerCase(), +m[2]]); });
  return out;
}

function residualSuggestions(board) {
  const out = [];
  for (const s of [`${own()}a`, `${own()}b`, `${opp()}a`, `${opp()}b`]) {
    const m = monAt(board, s); if (!m || m.fainted) continue;
    const st = s.startsWith(own()) ? ownSet(m.name, toID(m.species)) : null;
    if (board.field.terrain === 'grassyterrain') out.push({ key: `${s}:grassy`, slot: s, src: 'Grassy Terrain', heal: true });
    const item = st ? st.item : m.item;
    if (item === 'leftovers') out.push({ key: `${s}:lefties`, slot: s, src: 'item: Leftovers', heal: true });
    if (m.status === 'brn') out.push({ key: `${s}:brn`, slot: s, src: 'brn' });
    if (m.status === 'psn' || m.status === 'tox') out.push({ key: `${s}:psn`, slot: s, src: 'psn' });
    if (board.field.weather === 'sandstorm' && !['Rock', 'Ground', 'Steel'].some((ty) => (DEX.species[toID(m.species)]?.types || []).includes(ty))) out.push({ key: `${s}:sand`, slot: s, src: 'Sandstorm' });
  }
  return out;
}

function drawResid(el, board) {
  const box = el.querySelector('#resid');
  const sug = residualSuggestions(board);
  box.innerHTML = sug.length ? sug.map((r) => { const v = W.resid[r.key] || {}; const m = monAt(board, r.slot);
    return `<div class="hitrow"><button class="toggle ${v.on ? 'on' : ''}" data-r="${r.key}">${esc(m.name)}: ${esc(r.src)}${r.heal ? ' (heal)' : ''}</button>
      HP <input class="hp" data-rh="${r.key}" value="${esc(v.hp ?? '')}" placeholder="after"></div>`; }).join('')
    : '<span class="small muted">no residual effect expected (add lines below if something happened)</span>';
  box.querySelectorAll('[data-r]').forEach((b) => b.addEventListener('click', () => { const v = W.resid[b.dataset.r] = W.resid[b.dataset.r] || {}; v.on = !v.on; b.classList.toggle('on'); }));
  box.querySelectorAll('[data-rh]').forEach((i) => i.addEventListener('input', () => { const v = W.resid[i.dataset.rh] = W.resid[i.dataset.rh] || {}; v.hp = i.value; v.on = true; box.querySelector(`[data-r="${i.dataset.rh}"]`).classList.add('on'); drawRepl(el, board); }));
}

function faintedThisTurn(board) {
  const out = new Set();
  for (const s of W.order) {
    const a = W.acts[s]; const o = W.out[s] || {};
    if (a.kind !== 'move' || o.cant !== 'moved') continue;
    for (const [x, h] of Object.entries(o.hits || {})) { const hp = parseHP(h.hp); if (hp && hp.hp === 0) out.add(x); }
    const sh = parseHP(o.selfhp); if (sh && sh.hp === 0) out.add(s);
  }
  for (const [k, v] of Object.entries(W.resid)) { const hp = parseHP(v.hp); if (v.on && hp && hp.hp === 0) out.add(k.split(':')[0]); }
  return [...out];
}

function drawRepl(el, board) {
  const box = el.querySelector('#repl');
  const f = faintedThisTurn(board).sort();
  if (!f.length) { box.innerHTML = ''; return; }
  box.innerHTML = `<div class="small" style="margin-top:6px"><b>replacements</b> (end of turn)</div>` + f.map((s) => {
    const opts = benchFor(s, board).filter((x) => !Object.entries(W.replace).some(([k, v]) => k !== s && v?.name === x.name));
    const cur = W.replace[s];
    return `<div class="hitrow">${s} -> ${opts.map((x) => `<button data-rp="${s}" data-n="${esc(x.name)}" data-sp="${x.species}" class="${cur?.name === x.name ? 'on' : ''}">${esc(spName(x.species))}</button>`).join('') || '<span class="muted">none left</span>'}
      <button data-rp="${s}" data-n="" class="${cur && !cur.name ? 'on' : ''}">none</button></div>`;
  }).join('');
  box.querySelectorAll('[data-rp]').forEach((b) => b.addEventListener('click', () => { W.replace[b.dataset.rp] = { name: b.dataset.n, species: b.dataset.sp }; drawRepl(el, board); }));
}

// -------------------------------------------------------------------------------------------- turn -> model events
function details(slot, name, species) {
  if (slot.startsWith(own())) { const st = ownSet(name, species); return `${DEX.species[st.species]?.name || st.species}, L50${st.gender ? `, ${st.gender}` : ''}`; }
  const i = T().opp_species.indexOf(species);
  const g = (T().opp_genders || [])[i];
  return `${DEX.species[species]?.name || species}, L50${g ? `, ${g}` : ''}`;
}
function hpOf(slot, txt, fallback, maxhp) { return parseHP(txt, maxhp) || fallback || { hp: 100 }; }
function sideIdent(side) { const pl = T().players || ['p1', 'p2']; return `${side}: ${pl[side === 'p1' ? 0 : 1]}`; }

function buildTurn(board) {
  const ev = [];
  const megas = W.order.filter((s) => W.acts[s].kind === 'move' && W.acts[s].mega);
  const sw = W.order.filter((s) => W.acts[s].kind === 'switch');
  const mv = W.order.filter((s) => W.acts[s].kind === 'move');
  const flinched = new Set();
  for (const s of sw) {
    const a = W.acts[s]; const o = W.out[s] || {};
    const bm = (board.sides[s.slice(0, 2)] || []).find((m) => m.name === a.to);
    ev.push({ t: 'switch', slot: s, name: a.to, details: details(s, a.to, a.species), hp: hpOf(s, o.swhp, bm?.hp, bm?.maxhp), tags: [] });
    if (o.entry) ev.push(...entryEvents(s, o.entry, board));
  }
  for (const s of megas.sort((x, y) => speedOf(y, board) - speedOf(x, board))) {
    const m = monAt(board, s); const sp = toID(m.species);
    const mega = (DEX.species[sp]?.megas || [])[0];
    const st = s.startsWith(own()) ? ownSet(m.name, sp) : null;
    const megaId = st ? ((DEX.species[sp]?.megas || []).find((x) => true) || mega) : mega;
    const item = st ? DEX.items[st.item] || st.item : `${DEX.species[sp]?.name || sp}ite`;
    ev.push({ t: 'mega', slot: s, details: details(s, m.name, sp).replace(DEX.species[sp]?.name || sp, DEX.species[megaId]?.name || megaId), base: DEX.species[sp]?.name || sp, item });
  }
  for (const s of mv) {
    const a = W.acts[s]; const o = W.out[s] || {}; const m = monAt(board, s);
    if (flinched.has(s) && o.cant === 'moved') o.cant = 'flinch';
    if (o.cant && o.cant !== 'moved') { if (o.cant !== 'fainted') ev.push({ t: 'cant', a: [{ slot: s }, o.cant], tags: [] }); continue; }
    const info = DEX.moves[a.move] || {};
    const hints = info.hints || [];
    const tg = hitTargets(s, a, board);
    const e = { t: 'move', slot: s, move: a.move, target: null, spread: null, tags: [], hits: [], after: [] };
    if (SPREAD.has(info.target)) {
      const hitSlots = tg.filter((x) => !(o.hits?.[x] || {}).block);
      e.spread = hitSlots; e.target = hitSlots[hitSlots.length - 1] || tg[0] || null;
    } else if (NEEDS_TARGET.has(info.target)) e.target = a.target;
    else e.target = s;
    const dmg = info.cat !== 'Status';
    for (const x of tg) {
      const h = o.hits?.[x] || {};
      const tm = monAt(board, x);
      const hit = { slot: x };
      if (h.block) hit.block = 'Protect';
      if (h.immune) hit.immune = true;
      if (h.miss) { if (!SPREAD.has(info.target)) e.tags.push('[miss]'); hit.miss = true; }
      if (!h.block && !h.immune && !h.miss) {
        if (h.se) hit.eff = 'se'; if (h.nve) hit.eff = 'nve'; if (h.crit) hit.crit = true;
        if (dmg) hit.hp = hpOf(x, h.hp, tm?.hp, tm?.maxhp);
      }
      e.hits.push(hit);
      if (!h.block && !h.immune && !h.miss) {
        if (h.status) e.after.push({ t: '-status', a: [{ slot: x }, h.status], tags: [] });
        for (const [k, v] of parseBoosts(h.boosts ?? defaultTargetBoosts(info, a.move))) e.after.push({ t: v > 0 ? '-boost' : '-unboost', a: [{ slot: x }, k, String(Math.abs(v))], tags: [] });
        if (h.flinch) flinched.add(x);
      }
    }
    if (hints.includes('protect')) e.after.push({ t: '-singleturn', a: [{ slot: s }, DEX.moves[a.move].name], tags: [] });
    const wh = hints.find((x) => x.startsWith('weather:')); if (wh) e.after.push({ t: '-weather', a: [WEATHER_LINE[wh.slice(8)] || wh.slice(8)], tags: [] });
    const th = hints.find((x) => x.startsWith('terrain:')); if (th) e.after.push({ t: '-fieldstart', a: [`move: ${DEX.moves[a.move].name}`], tags: [] });
    if (a.move === 'trickroom') e.after.push({ t: board.field.trickroom ? '-fieldend' : '-fieldstart', a: ['move: Trick Room'], tags: board.field.trickroom ? [] : [{ of: s }] });
    if (SIDE_MOVES.has(a.move)) e.after.push({ t: '-sidestart', a: [sideIdent(s.slice(0, 2)), `move: ${DEX.moves[a.move].name}`], tags: [] });
    for (const [k, v] of parseBoosts(o.selfboosts ?? defaultSelfBoosts(info))) e.after.push({ t: v > 0 ? '-boost' : '-unboost', a: [{ slot: s }, k, String(Math.abs(v))], tags: [] });
    const sh = parseHP(o.selfhp, null);
    if (sh) {
      const st = s.startsWith(own()) ? ownSet(m.name, toID(m.species)) : null;
      const src = o.selfsrc ?? (info.recoil ? 'Recoil' : info.drain ? 'drain' : st?.item === 'lifeorb' && info.cat !== 'Status' ? 'item: Life Orb' : '');
      const heal = src === 'drain' || src.includes('Sitrus') || src.includes('Leftovers');
      e.after.push({ t: heal ? '-heal' : '-damage', a: [{ slot: s }, sh], tags: src ? [`[from] ${src}`].concat(src === 'drain' && e.target ? [{ of: e.target }] : []) : [] });
      if (sh.hp === 0) e.after.push({ t: 'faint', a: [{ slot: s }], tags: [] });
    }
    if (o.enditem) e.after.push({ t: '-enditem', a: [{ slot: s }, o.enditem], tags: [] });
    if (o.ability) e.after.push({ t: '-ability', a: [{ slot: s }, o.ability], tags: [] });
    if (o.ss && o.ss.name) {
      const bm = (board.sides[s.slice(0, 2)] || []).find((x) => x.name === o.ss.name);
      e.after.push({ t: 'switch', slot: s, name: o.ss.name, details: details(s, o.ss.name, o.ss.species), hp: bm?.hp || { hp: 100 }, tags: [] });
      if (s.startsWith(own())) e.after.push(...entryEvents(s, ownSet(o.ss.name, o.ss.species)?.ability || '', board));
    }
    ev.push(e);
  }
  for (const r of residualSuggestions(board)) {
    const v = W.resid[r.key]; if (!v || !v.on) continue;
    const m = monAt(board, r.slot);
    const hp = hpOf(r.slot, v.hp, m.hp, m.maxhp);
    ev.push({ t: r.heal ? '-heal' : '-damage', a: [{ slot: r.slot }, hp], tags: [`[from] ${r.src}`] });
    if (hp.hp === 0) ev.push({ t: 'faint', a: [{ slot: r.slot }], tags: [] });
  }
  for (const ln of String(W.extra || '').split('\n').map((x) => x.trim()).filter((x) => x.startsWith('|'))) ev.push({ t: 'raw', line: ln });
  const replace = [];
  for (const [s, r] of Object.entries(W.replace)) {
    if (!r || !r.name || !faintedThisTurn(board).includes(s)) continue;
    const bm = (board.sides[s.slice(0, 2)] || []).find((m) => m.name === r.name);
    replace.push({ t: 'switch', slot: s, name: r.name, details: details(s, r.name, r.species), hp: bm?.hp || { hp: 100 }, tags: [] });
    if (s.startsWith(own())) replace.push(...entryEvents(s, ownSet(r.name, r.species)?.ability || '', board, faintedThisTurn(board)));
  }
  const actions = {};
  for (const s of [`${own()}a`, `${own()}b`]) {
    const a = W.acts[s]; if (!a) continue;
    if (a.kind === 'move') actions[s] = { kind: 'move', move: a.move, target: NEEDS_TARGET.has(DEX.moves[a.move]?.target) ? a.target : null, mega: !!a.mega };
    else if (a.kind === 'switch') { const i = T().team.findIndex((x) => x.name === a.to); actions[s] = { kind: 'switch', sheet: i }; }
  }
  const ui = JSON.parse(JSON.stringify({ n: W.n, acts: W.acts, order: W.order, out: W.out, resid: W.resid, replace: W.replace, extra: W.extra, end: W.end }));
  return { n: W.n, events: ev, upkeep: !W.end, replace: W.end ? [] : replace, actions, ui };
}

// switch-in abilities (mirror of coach/manual.py entry_events): Intimidate, weather and terrain setters
const ENTRY_WEATHER = { drought: 'SunnyDay', drizzle: 'RainDance', sandstream: 'Sandstorm', snowwarning: 'Snowscape' };
const ENTRY_TERRAIN = { grassysurge: 'Grassy Terrain', electricsurge: 'Electric Terrain', psychicsurge: 'Psychic Terrain', mistysurge: 'Misty Terrain' };
const isEntry = (ab) => ab === 'intimidate' || ab in ENTRY_WEATHER || ab in ENTRY_TERRAIN;
function entryAbilities(slot, name, species) {
  if (slot.startsWith(own())) { const ab = ownSet(name, species)?.ability || ''; return isEntry(ab) ? [ab] : []; }
  return (DEX.species[species]?.abilities || []).filter(isEntry);
}
function entryEvents(slot, ab, board, gone = []) {
  const foe = slot.startsWith('p1') ? 'p2' : 'p1';
  const name = DEX.abilities[ab] || ab;
  if (ab === 'intimidate') {
    return [{ t: '-ability', a: [{ slot }, 'Intimidate', 'boost'], tags: [] }].concat([`${foe}a`, `${foe}b`]
      .filter((x) => monAt(board, x) && !monAt(board, x).fainted && !gone.includes(x)).map((x) => ({ t: '-unboost', a: [{ slot: x }, 'atk', '1'], tags: [] })));
  }
  if (ENTRY_WEATHER[ab]) return [{ t: '-weather', a: [ENTRY_WEATHER[ab]], tags: [`[from] ability: ${name}`, { of: slot }] }];
  if (ENTRY_TERRAIN[ab]) return [{ t: '-fieldstart', a: [`move: ${ENTRY_TERRAIN[ab]}`], tags: [`[from] ability: ${name}`, { of: slot }] }];
  return [];
}
