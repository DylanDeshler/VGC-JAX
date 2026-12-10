// Replays (design 13, Playback): battle picker over replays/index.jsonl and the battle viewer (board, decision /
// belief / log tabs, timeline scrubber) over /api/replay's battle.json (train/dash/replay.py documents the format).
// Routes: #/run/<id>/replays (picker), #/run/<id>/replays/<battle id> (viewer).
import { getJSON } from '../api.js';
import { fmtNum, tokens } from '../charts.js';
import { esc, simpleTable } from '../ui.js';
import { pageHead } from './common.js';

export const title = 'Replays';
export const noAutoRefresh = true;     // a live run's new log lines must not reset the viewer

const q = encodeURIComponent;
const T = '︎';
const STATS = { atk: 'Atk', def: 'Def', spa: 'SpA', spd: 'SpD', spe: 'Spe', accuracy: 'Acc', evasion: 'Eva' };
const STATUS = { brn: 'BRN', par: 'PAR', psn: 'PSN', tox: 'TOX', slp: 'SLP', frz: 'FRZ', fnt: 'FNT' };
// type colours for the sprite-less card (presentation only)
const TYPE_COL = { Normal: '#9fa19f', Fire: '#e62829', Water: '#2980ef', Electric: '#fac000', Grass: '#3fa129', Ice: '#3dcef3',
  Fighting: '#ff8000', Poison: '#9141cb', Ground: '#915121', Flying: '#81b9ef', Psychic: '#ef4179', Bug: '#91a119', Rock: '#afa981',
  Ghost: '#704170', Dragon: '#5060e1', Dark: '#624d4e', Steel: '#60a1b8', Fairy: '#ef70ef' };

// ---------------------------------------------------------------------------------------------------- dex + sprites
let DEX = null;
async function loadDex() {
  if (DEX) return DEX;
  const get = async (p) => { try { const r = await fetch(p); return r.ok ? r.json() : null; } catch (_) { return null; } };
  const [dex, sprites] = await Promise.all([get('assets/dex.json'), get('assets/sprites.json')]);
  DEX = { dex: dex || { species: {}, moves: {}, items: {}, abilities: {} }, sprites: sprites || {}, ok: !!dex };
  return DEX;
}
const title1 = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');
const spName = (id) => (DEX?.dex.species[id]?.[0]) || title1(id);
const spTypes = (id) => DEX?.dex.species[id]?.[1] || [];
const itemName = (id) => DEX?.dex.items[id] || title1(id);
const abilName = (id) => DEX?.dex.abilities[id] || title1(id);
const moveName = (id) => DEX?.dex.moves[id]?.[0] || title1(id);
const effName = (id) => DEX?.dex.moves[id]?.[0] || DEX?.dex.abilities[id] || DEX?.dex.items[id] || title1(id);

function sprite(id, back = false, cls = '') {
  const sid = DEX?.dex.species[id]?.[2] || id;
  const s = DEX?.sprites[sid];
  const src = s && (back ? (s[1] || s[0]) : s[0]);
  const flip = back && s && !s[1] && s[0] ? ' flip' : '';
  if (src) return `<img class="spr${flip} ${cls}" src="assets/${esc(src)}" alt="${esc(spName(id))}" loading="lazy" decoding="async">`;
  const ty = spTypes(id);
  const bg = ty.length ? `linear-gradient(135deg, ${TYPE_COL[ty[0]] || '#888'} 50%, ${TYPE_COL[ty[1] || ty[0]] || '#888'} 50%)` : 'var(--grid)';
  return `<div class="spr card-fallback ${cls}" style="background:${bg}" title="${esc(spName(id))}"><span>${esc(spName(id))}</span>` +
    `<small>${esc(ty.join(' / '))}</small></div>`;
}

// ---------------------------------------------------------------------------------------------------- page state
const S = { battle: null, frames: [], cur: 0, persp: 'learner', tab: 'decision', seatTab: 'learner', playing: null, speed: 1,
  chart: null, filters: {} };

function route() {
  const m = location.hash.match(/^#\/run\/[^/]+\/replays\/(.+)$/);
  return m ? decodeURIComponent(m[1]) : null;
}

export async function render(ctx) {
  await loadDex();
  stop();
  const bid = route();
  if (bid) return renderViewer(ctx, bid);
  return renderPicker(ctx);
}

// ---------------------------------------------------------------------------------------------------- picker
function outcomeTag(o) {
  const m = { win: ['✓' + T, 'win', 'good'], loss: ['✕' + T, 'loss', 'bad'], draw: ['=', 'draw', 'neutral'], unfinished: ['…', 'unfinished', 'neutral'] }[o] || ['?', o, 'neutral'];
  return `<span class="otag ${m[2]}"><span aria-hidden="true">${m[0]}</span> ${m[1]}</span>`;
}

function valueSpark(vals, w = 120, h = 30) {
  if (!vals || vals.length < 2) return '<span class="muted small">–</span>';
  const t = tokens();
  const xs = (i) => (i / (vals.length - 1)) * (w - 2) + 1, ys = (v) => h / 2 - (Math.max(-1, Math.min(1, v)) * (h / 2 - 2));
  const d = vals.map((v, i) => `${i ? 'L' : 'M'}${xs(i).toFixed(1)},${ys(v).toFixed(1)}`).join('');
  return `<svg class="vspark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="learner value per decision">` +
    `<line x1="0" x2="${w}" y1="${h / 2}" y2="${h / 2}" stroke="${t.grid}" stroke-width="1"/>` +
    `<path d="${d}" fill="none" stroke="${t.series[0]}" stroke-width="1.5"/></svg>`;
}

async function renderPicker(ctx) {
  const { main, run } = ctx;
  const f = S.filters;
  const qs = Object.entries(f).filter(([, v]) => v !== '' && v != null && v !== false).map(([k, v]) => `${k}=${q(v === true ? 1 : v)}`).join('&');
  const data = await getJSON(`/api/replays?run=${q(run.id)}${qs ? '&' + qs : ''}`);
  const fc = data.facets;
  const opt = (vals, cur, all = 'any') => `<option value="">${all}</option>` + vals.map((v) => `<option ${String(v) === String(cur ?? '') ? 'selected' : ''}>${esc(v)}</option>`).join('');
  main.innerHTML = pageHead(run, `Battles captured at each evaluation (<code>--replay_n</code> random battles among all of the evaluation's,
    kept for the best snapshot by Elo and the 3 most recent evaluations). ${data.total} stored, ${data.rows.length} match.`);
  if (!data.total) {
    main.insertAdjacentHTML('beforeend', `<div class="card notice">No replays in this run yet: they are written at each evaluation by
      <code>train/pilot_ppo.py</code> (split mode, <code>--replay_n</code> &gt; 0) into <code>replays/</code>.</div>`);
    return;
  }
  main.insertAdjacentHTML('beforeend', `<form class="pagectl rp-filters" id="rp-filters">
    <label>update <select name="update_min">${opt(fc.updates, f.update_min, 'from')}</select>
      – <select name="update_max">${opt(fc.updates, f.update_max, 'to')}</select></label>
    <label>opponent <select name="opponent">${opt(fc.opponents, f.opponent)}</select></label>
    <label>outcome <select name="outcome">${opt(fc.outcomes, f.outcome)}</select></label>
    <label>turns <input name="turns_min" type="number" min="0" value="${esc(f.turns_min ?? '')}" placeholder="${fc.turns[0]}">
      – <input name="turns_max" type="number" min="0" value="${esc(f.turns_max ?? '')}" placeholder="${fc.turns[1]}"></label>
    <label>end <select name="end_reason">${opt(fc.end_reasons, f.end_reason)}</select></label>
    <label><input name="errors" type="checkbox" ${f.errors ? 'checked' : ''}> errors only</label>
    <label>species <input name="species" type="text" size="10" value="${esc(f.species ?? '')}" placeholder="contains"></label>
    <label>value swing &gt; <input name="swing_min" type="number" step="0.05" min="0" value="${esc(f.swing_min ?? '')}" placeholder="0"></label>
    <button type="submit">apply</button> <button type="button" id="rp-reset">reset</button>
    <button type="button" id="rp-random" title="open a random battle among the matches">random battle</button>
  </form>`);
  const form = main.querySelector('#rp-filters');
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    const fd = new FormData(form);
    S.filters = Object.fromEntries([...fd.entries()].filter(([, v]) => v !== ''));
    if (fd.get('errors')) S.filters.errors = true;
    renderPicker(ctx);
  });
  form.addEventListener('change', () => form.requestSubmit());
  main.querySelector('#rp-reset').addEventListener('click', () => { S.filters = {}; renderPicker(ctx); });
  const open = (id) => { location.hash = `#/run/${q(run.id)}/replays/${q(id)}`; };
  main.querySelector('#rp-random').addEventListener('click', () => {
    if (data.rows.length) open(data.rows[Math.floor(Math.random() * data.rows.length)].id);
  });
  // small multiples of the learner's value curves
  const sm = data.rows.slice(0, 24);
  main.insertAdjacentHTML('beforeend', `<h2>Learner value per decision (first ${sm.length} matches; y from -1 to +1, centre line 0)</h2>
    <div class="vgrid">${sm.map((r) => `<a class="card vcell" href="#/run/${q(run.id)}/replays/${q(r.id)}" title="${esc(r.id)}">
      <div class="small"><b>u${r.update}</b> vs ${esc(r.opponent)} ${outcomeTag(r.outcome)}</div>${valueSpark(r.values, 150, 40)}</a>`).join('')}</div>`);
  const rows = data.rows.map((r) => [
    `<a href="#/run/${q(run.id)}/replays/${q(r.id)}">u${r.update}</a>`, esc(r.opponent), `p${r.learner_seat + 1}`, outcomeTag(r.outcome),
    r.turns, esc(r.end_reason), r.errors?.length || r.events_overflow ? `<span class="lv-red">⚠${T} ${esc([...(r.errors || []), r.events_overflow ? `overflow ×${r.events_overflow}` : ''].filter(Boolean).join(', '))}</span>` : '–',
    `<span class="mini-team">${(r.brought_l || []).map((s) => sprite(s, false, 'tiny')).join('')}</span>`,
    `<span class="mini-team">${(r.brought_o || []).map((s) => sprite(s, false, 'tiny')).join('')}</span>`,
    fmtNum(r.entropy_norm, 2), fmtNum(r.min_value, 2), fmtNum(r.max_value_swing, 2), valueSpark(r.values),
  ]);
  main.insertAdjacentHTML('beforeend', `<h2>Battles</h2><div class="card tablecard rp-table">${simpleTable(
    ['update', 'opponent', 'learner', 'outcome', 'turns', 'end', 'errors', 'learner brought', 'opponent brought', 'entropy (norm.)', 'min value', 'max swing', 'value'],
    rows, 'data matchups')}</div>`);
  // the whole row opens the battle (not only the update link in its first cell)
  main.querySelectorAll('.rp-table tr').forEach((tr, i) => {
    if (i === 0) return;                                              // header row
    const r = data.rows[i - 1];
    tr.classList.add('rp-row');
    tr.title = `open ${r.id}`;
    tr.addEventListener('click', (e) => { if (!e.target.closest('a')) open(r.id); });
  });
}

// ---------------------------------------------------------------------------------------------------- frames + board state
// Frames: per step a 'start' frame (the board the step began from) then one frame per event; a final 'end' frame.
function buildFrames(b) {
  const fr = [];
  b.steps.forEach((st, t) => {
    fr.push({ t, e: -1 });
    st.events.forEach((_, e) => fr.push({ t, e }));
  });
  fr.push({ t: b.steps.length, e: -1, end: true });
  return fr;
}

const clone = (x) => JSON.parse(JSON.stringify(x));
function viewKey() {
  const seat = S.battle.meta.learner_seat;
  return S.persp === 'omniscient' ? 'truth' : `p${S.persp === 'learner' ? seat : 1 - seat}`;
}

function findMon(view, ref) {
  const s = Math.floor(ref / 4), b = ref % 4;
  return view.sides[s].mons.find((m) => m.b === b);
}

function identPos(line) {
  const m = /\|p([12])([ab]): /.exec(line || '');
  return m ? 'ab'.indexOf(m[2]) : null;
}

// Apply one event record to a view (HP, faints, switches, status, boosts, field / side) between decision boards.
function applyEvent(view, ev, b, vkey) {
  const a = ev.actor;
  const mon = a >= 0 && a < 8 && !['SIDESTART', 'SIDEEND'].includes(ev.kind) ? findMon(view, a) : null;
  switch (ev.kind) {
    case 'DAMAGE': case 'HEAL': case 'SETHP':
      if (mon) { mon.hp_pct = ev.v1; if (mon.maxhp) mon.hp = Math.round(ev.v1 * mon.maxhp / 100); if (ev.v1 <= 0) mon.fainted = true; }
      break;
    case 'FAINT': if (mon) { mon.fainted = true; mon.hp_pct = 0; if (mon.maxhp) mon.hp = 0; } break;
    case 'SWITCH': {
      const s = Math.floor(a / 4);
      const pos = identPos(b.protocol[ev.line]);
      let m = mon;
      if (!m) {
        const sheet = b.teams[s].brought[a % 4];
        const sh = b.teams[s].sheets[sheet] || {};
        const own = vkey === 'truth' || vkey === `p${s}`;
        m = { b: a % 4, sheet, species: sh.species, slot: -1, hp_pct: ev.v1, status: '', fainted: false, boosts: {}, volatiles: [],
          item: own ? sh.item : '', ability: own ? sh.ability : '', item_known: own, ability_known: own };
        view.sides[s].mons.push(m);
        if (view.sides[s].unseen) view.sides[s].unseen -= 1;
      }
      if (pos != null) for (const o of view.sides[s].mons) if (o !== m && o.slot === pos) { o.slot = -1; o.boosts = {}; o.volatiles = []; }
      m.slot = pos ?? m.slot; m.hp_pct = ev.v1; m.boosts = {}; m.volatiles = [];
      break;
    }
    case 'STATUS': if (mon) mon.status = ev.move; break;
    case 'CURESTATUS': if (mon) mon.status = ''; break;
    case 'BOOST': if (mon) { const k = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'][ev.v1]; if (k) mon.boosts[k] = Math.max(-6, Math.min(6, (mon.boosts[k] || 0) + (ev.flags & 1 ? -ev.v2 : ev.v2))); } break;
    case 'CLEARBOOST': case 'CLEARALLBOOST': if (mon) mon.boosts = {}; else if (ev.kind === 'CLEARALLBOOST') view.sides.forEach((sd) => sd.mons.forEach((m) => { m.boosts = {}; })); break;
    case 'DETAILSCHANGE': case 'FORMECHANGE': if (mon && ev.v1) mon.species = ev.v1; break;
    case 'START': if (mon && ev.move && !mon.volatiles.includes(ev.move)) mon.volatiles.push(ev.move); break;
    case 'END': if (mon) mon.volatiles = mon.volatiles.filter((v) => v !== ev.move); break;
    case 'WEATHER': if (!(ev.flags & 1)) { view.field.weather = ev.move; view.field.weather_turns = 0; } break;
    case 'FIELDSTART': if (/terrain$/.test(ev.move)) { view.field.terrain = ev.move; view.field.terrain_turns = 0; } else view.field.pseudo.push({ id: ev.move, turns: 0 }); break;
    case 'FIELDEND': if (view.field.terrain === ev.move) view.field.terrain = ''; view.field.pseudo = view.field.pseudo.filter((p) => p.id !== ev.move); break;
    case 'SIDESTART': if (a >= 0) view.sides[a].conditions.push({ id: ev.move, turns: 0 }); break;
    case 'SIDEEND': if (a >= 0) view.sides[a].conditions = view.sides[a].conditions.filter((c) => c.id !== ev.move); break;
    case 'ITEM': if (mon) { mon.item = ev.move; mon.item_known = true; } break;
    case 'ENDITEM': if (mon) { mon.item = ''; mon.item_known = true; } break;
    case 'ABILITY': if (mon) { mon.ability = ev.move; mon.ability_known = true; } break;
    default: break;
  }
}

function stateAt(i) {
  const b = S.battle;
  const fr = S.frames[i];
  const vkey = viewKey();
  if (fr.end) {
    const last = b.boards[b.boards.length - 1];
    if (last.t === b.steps.length) return { board: last, view: last.views[vkey], step: null };
  }
  const t = Math.min(fr.t, b.steps.length - 1);
  const st = b.steps[t];
  const bd = b.boards[st.board];
  const view = clone(bd.views[vkey]);
  for (let u = bd.t; u < t; u++) for (const ev of b.steps[u].events) applyEvent(view, ev, b, vkey);
  const upto = fr.end ? st.events.length - 1 : fr.e;
  for (let e = 0; e <= upto; e++) applyEvent(view, st.events[e], b, vkey);
  return { board: bd, view, step: st };
}

// ---------------------------------------------------------------------------------------------------- board render
function hpClass(p) { return p > 50 ? 'hp-hi' : p > 20 ? 'hp-mid' : 'hp-lo'; }

function itemAbil(m, omni) {
  const part = (kind, val, known) => {
    const nm = val ? (kind === 'item' ? itemName(val) : abilName(val)) : '';
    if (omni) return nm ? `<span class="${known ? '' : 'hidden-truth'}" title="${known ? 'revealed to the opponent' : 'hidden from the opponent (truth)'}">${esc(nm)}</span>` : '<span class="muted">none</span>';
    return nm ? esc(nm) : '<span class="muted" title="not revealed">?</span>';
  };
  return `<div class="ia small"><span class="lbl">item</span> ${part('item', m.item, m.item_known)} · <span class="lbl">ability</span> ${part('ability', m.ability, m.ability_known)}</div>`;
}

function monCard(m, back, omni, player) {
  if (!m) return '<div class="mon empty"><span class="muted small">empty</span></div>';
  const boosts = Object.entries(m.boosts || {}).filter(([, v]) => v).map(([k, v]) => `<span class="chip ${v > 0 ? 'up' : 'down'}">${v > 0 ? '+' : ''}${v} ${STATS[k] || k}</span>`).join('');
  const vols = (m.volatiles || []).map((v) => `<span class="chip vol">${esc(effName(v))}</span>`).join('');
  const st = m.fainted ? '<span class="chip st fnt">FNT</span>' : m.status ? `<span class="chip st st-${esc(m.status)}">${STATUS[m.status] || esc(m.status)}</span>` : '';
  const hp = m.hp != null && m.maxhp ? `${m.hp}/${m.maxhp}` : `${m.hp_pct}%`;
  return `<div class="mon ${m.fainted ? 'fainted' : ''}">
    <div class="spr-wrap">${sprite(m.species, back)}</div>
    <div class="info">
      <div class="name"><b>${esc(spName(m.species))}</b> <span class="muted small">${player}${'ab'[m.slot] || ''}</span> ${st}</div>
      <div class="hpbar" role="meter" aria-valuenow="${m.hp_pct}" aria-valuemin="0" aria-valuemax="100" title="HP ${hp}">
        <span class="${hpClass(m.hp_pct)}" style="width:${Math.max(0, Math.min(100, m.hp_pct))}%"></span></div>
      <div class="hptext small">${hp}${m.hp != null ? ` (${m.hp_pct}%)` : ''}</div>
      <div class="chips">${boosts}${vols}</div>
      ${itemAbil(m, omni)}
    </div></div>`;
}

function sideHTML(view, s, back, omni, b) {
  const sd = view.sides[s];
  const player = `p${s + 1}`;
  const act = [0, 1].map((k) => sd.mons.find((m) => m.slot === k && !(m.fainted && false)));
  const bench = sd.mons.filter((m) => m.slot < 0);
  const pips = bench.map((m) => `<span class="pip ${m.fainted ? 'fainted' : ''}" title="${esc(spName(m.species))} ${m.hp_pct}%${m.fainted ? ' (fainted)' : ''}">
      ${sprite(m.species, false, 'tiny')}<span class="pipbar"><span class="${hpClass(m.hp_pct)}" style="width:${m.hp_pct}%"></span></span></span>`).join('') +
    Array.from({ length: sd.unseen || 0 }, () => '<span class="pip unseen" title="not yet seen">?</span>').join('');
  const conds = sd.conditions.map((c) => `<span class="chip side">${esc(effName(c.id))}${c.turns ? ` <span class="muted">${c.turns}</span>` : ''}</span>`).join('');
  const label = b.teams[s].label;
  return `<div class="side side-${back ? 'near' : 'far'}">
    <div class="sidehead small"><b>${player}</b> <span class="muted">${esc(label)}</span> · ${sd.left} left${sd.mega_used ? ' · Mega used' : ''}
      <span class="conds">${conds}</span><span class="bench">${pips}</span></div>
    <div class="actives">${act.map((m) => monCard(m, back, omni, player)).join('')}</div></div>`;
}

function fieldHTML(f) {
  const items = [];
  if (f.weather) items.push(`<span class="chip field">${esc(effName(f.weather))}${f.weather_turns ? ` <span class="muted">${f.weather_turns}</span>` : ''}</span>`);
  if (f.terrain) items.push(`<span class="chip field">${esc(effName(f.terrain))}${f.terrain_turns ? ` <span class="muted">${f.terrain_turns}</span>` : ''}</span>`);
  for (const p of f.pseudo || []) items.push(`<span class="chip field">${esc(effName(p.id))}${p.turns ? ` <span class="muted">${p.turns}</span>` : ''}</span>`);
  return `<div class="fieldstrip small"><span class="muted">field</span> ${items.length ? items.join('') : '<span class="muted">clear</span>'}</div>`;
}

function previewHTML(b, view) {
  const seat = b.meta.learner_seat;
  const row = (s) => `<div class="preview-row"><b class="small">p${s + 1} ${esc(b.teams[s].label)}</b>
    <div class="sheets">${b.teams[s].sheets.map((sh) => `<div class="sheet" title="${esc(spName(sh.species))}">${sprite(sh.species, false, 'small')}<span class="small">${esc(spName(sh.species))}</span></div>`).join('')}</div></div>`;
  return `<div class="preview"><p class="muted small">Team preview: each side brings 4 of 6.</p>${row(1 - seat)}${row(seat)}</div>`;
}

function renderBoard() {
  const b = S.battle;
  const { board, view } = stateAt(S.cur);
  const seat = b.meta.learner_seat;
  const omni = S.persp === 'omniscient';
  const el = document.getElementById('rv-board');
  const fr = S.frames[S.cur];
  const st = b.steps[Math.min(fr.t, b.steps.length - 1)];
  const isPreview = board.phase === 0 && fr.e < 0 && !fr.end;
  el.innerHTML = isPreview ? previewHTML(b, view) : `${sideHTML(view, 1 - seat, false, omni, b)}${fieldHTML(view.field)}${sideHTML(view, seat, true, omni, b)}`;
  const turn = fr.end ? b.meta.turns : (st?.turn ?? board.turn);
  document.getElementById('rv-pos').textContent = `step ${Math.min(fr.t, b.steps.length)} / ${b.steps.length}` +
    `${fr.e >= 0 ? ` · event ${fr.e + 1} / ${st.events.length}` : ''} · turn ${fr.end ? turn : board.turn}${fr.end ? ' · end' : ''}`;
}

// ---------------------------------------------------------------------------------------------------- tabs
function decisionAt(t, seat) {
  const ds = S.battle.decisions.filter((d) => d.seat === seat && d.t <= t);
  return ds.length ? ds[ds.length - 1] : null;
}

function bars(items, chosen, key = 'a') {
  if (!items?.length) return '<p class="muted small">–</p>';
  const seen = new Map();
  items = items.map((x) => { const n = (seen.get(x.label) || 0) + 1; seen.set(x.label, n); return n > 1 ? { ...x, label: `${x.label} (variant ${n}, action ${x.a}${key === 'joint' ? '/' + x.b : ''})` } : x; });
  return `<div class="bars">${items.map((x) => {
    const on = chosen != null && (key === 'joint' ? x.a === chosen.a && x.b === chosen.b : x[key] === chosen);
    return `<div class="barrow ${on ? 'chosen' : ''}"><span class="blabel" title="${esc(x.label)}">${esc(x.label)}${on ? ' <b class="small">(chosen)</b>' : ''}</span>
      <span class="btrack"><span class="bfill" style="width:${(100 * (x.p || 0)).toFixed(1)}%"></span></span><span class="bval">${fmtNum(100 * (x.p || 0), 3)}%</span></div>`;
  }).join('')}</div>`;
}

function renderDecision(el) {
  const b = S.battle;
  const fr = S.frames[S.cur];
  const t = Math.min(fr.t, b.steps.length - 1);
  const seat = S.seatTab === 'learner' ? b.meta.learner_seat : 1 - b.meta.learner_seat;
  const has = b.decisions.some((d) => d.seat === seat);
  const toggle = `<div class="seg small"><button data-seat="learner" class="${S.seatTab === 'learner' ? 'on' : ''}">learner</button><button data-seat="opponent" class="${S.seatTab === 'opponent' ? 'on' : ''}">opponent</button></div>`;
  if (!has) {
    el.innerHTML = `${toggle}<p class="muted small">No policy introspection for this seat (${S.seatTab === 'opponent' ? 'a bot opponent: only snapshot opponents are introspected' : 'not captured'}).</p>`;
  } else {
    const d = decisionAt(t, seat);
    if (!d) { el.innerHTML = `${toggle}<p class="muted small">No decision yet.</p>`; } else {
      const cur = d.t === t;
      const synth = d.synthetic ? '<p class="small lv-amber">⚠︎ synthetic distribution (oracle fixture: the trace has the choice, not a policy)</p>' : '';
      const head = `<div class="dhead"><div><span class="muted small">decision at step ${d.t}${cur ? '' : ' (latest before this step)'}</span>
        <div class="chosen-label">${esc(d.chosen?.label || '')}</div></div>
        <div class="kv small"><span>value <b>${fmtNum(d.value, 3)}</b>${d.value_delta != null ? ` <span class="${d.value_delta >= 0 ? 'good-ink' : 'bad-ink'}">(${d.value_delta >= 0 ? '+' : ''}${fmtNum(d.value_delta, 2)})</span>` : ''}</span>
        <span>entropy <b>${fmtNum(d.entropy_norm, 2)}</b> <span class="muted">normalised</span></span></div></div>`;
      let body;
      if (d.kind === 'preview') {
        body = `<h3>Team preview: top orders (lead, lead, back, back)</h3>${bars((d.preview || []).map((p, i) => ({ a: i, label: p.order.join(' / '), p: p.p })), (d.preview || []).findIndex((p) => p.order.join('/') === (d.chosen.order || []).join('/')))}`;
      } else {
        body = `<h3>Slot A (top 8)</h3>${bars(d.slot_a, d.chosen.a)}
          <h3>Slot B given the chosen A</h3>${bars(d.slot_b, d.chosen.b)}
          <h3>Joint top 5 <span class="muted small">(over the 3 most likely A)</span></h3>${bars(d.joint, d.chosen, 'joint')}`;
      }
      el.innerHTML = toggle + synth + head + body;
    }
  }
  el.querySelectorAll('.seg button').forEach((x) => x.addEventListener('click', () => { S.seatTab = x.dataset.seat; renderTab(); }));
}

function renderBelief(el) {
  const b = S.battle;
  if (!b.beliefs?.length) {
    el.innerHTML = `<p class="muted small">${b.meta.has_belief === false && b.meta.source === 'oracle' ? 'Oracle fixture: no belief (traces carry none).' : 'No Bo1 belief in this battle (open team sheets, or not captured).'}</p>`;
    return;
  }
  const fr = S.frames[S.cur];
  const t = Math.min(fr.t, b.steps.length - 1);
  const seat = S.seatTab === 'learner' ? b.meta.learner_seat : 1 - b.meta.learner_seat;
  const cands = b.beliefs.filter((x) => x.seat === seat && x.t <= t);
  const bl = cands[cands.length - 1] || b.beliefs.find((x) => x.seat === seat);
  const toggle = `<div class="seg small"><button data-seat="learner" class="${S.seatTab === 'learner' ? 'on' : ''}">learner's belief</button><button data-seat="opponent" class="${S.seatTab === 'opponent' ? 'on' : ''}">opponent's belief</button></div>`;
  const SP = ['HP', 'Atk', 'Def', 'SpA', 'SpD', 'Spe'];
  const slot = (sl) => {
    const sk = sl.top.map((k) => ({ a: k.k, label: `${itemName(k.item) || '–'} · ${abilName(k.ability)} · ${title1(k.nature)} · ${k.moves.map(moveName).join(', ')}${k.match ? ' ✓ truth' : ''}`, p: k.p, match: k.match }));
    const sp = `<table class="data sp"><tr><th></th>${SP.map((s) => `<th>${s}</th>`).join('')}</tr>
      <tr><td>mean ± std</td>${sl.sp_mean.map((m, i) => `<td>${fmtNum(m, 3)} ± ${fmtNum(sl.sp_std[i], 2)}</td>`).join('')}</tr>
      <tr><td>true</td>${sl.sp_true.map((v) => `<td>${v}</td>`).join('')}</tr></table>`;
    return `<div class="bslot"><div class="small"><b>${esc(spName(sl.species))}</b> · posterior on the true skeleton <b>${fmtNum(100 * (sl.p_true || 0), 3)}%</b>
      ${sl.flags?.[0] ? '<span class="lv-amber">⚠︎ off-prior</span>' : ''}</div>
      ${bars(sk, sk.findIndex((x) => x.match) >= 0 ? sk.find((x) => x.match).a : null)}
      <div class="small muted">truth: ${esc(itemName(sl.truth.item) || '–')} · ${esc(abilName(sl.truth.ability))} · ${esc(title1(sl.truth.nature))} · ${sl.truth.moves.map(moveName).map(esc).join(', ')}</div>${sp}</div>`;
  };
  el.innerHTML = `${toggle}<p class="muted small">Belief at step ${bl.t} about the other side's six sheets: top 3 skeletons (item · ability · nature · moves), truth marked; SP posterior mean ± std vs the true SPs.</p>${bl.slots.map(slot).join('')}`;
  el.querySelectorAll('.seg button').forEach((x) => x.addEventListener('click', () => { S.seatTab = x.dataset.seat; renderTab(); }));
}

// PS protocol -> readable log (a small template table).
function nameOf(id) { const m = /^p([12])[ab]?: (.*)$/.exec(id || ''); return m ? `${m[2]} (p${m[1]})` : esc(id || ''); }
const LOG = {
  move: (p) => `${nameOf(p[1])} used <b>${esc(p[2])}</b>${p[3] ? ` → ${nameOf(p[3])}` : ''}${p.slice(4).filter((x) => x === '[miss]').length ? ' (missed)' : ''}`,
  switch: (p) => `${nameOf(p[1])} was sent out (${esc(p[3])})`, drag: (p) => `${nameOf(p[1])} was dragged out`,
  '-damage': (p) => `${nameOf(p[1])} → ${esc(p[2])}${fromTag(p)}`, '-heal': (p) => `${nameOf(p[1])} healed → ${esc(p[2])}${fromTag(p)}`,
  '-sethp': (p) => `${nameOf(p[1])} HP set → ${esc(p[2])}${fromTag(p)}`,
  faint: (p) => `<b>${nameOf(p[1])} fainted!</b>`, '-supereffective': () => "It's super effective!", '-resisted': () => "It's not very effective...",
  '-crit': (p) => `A critical hit on ${nameOf(p[1])}!`, '-miss': (p) => `${nameOf(p[1])} missed`, '-immune': (p) => `It doesn't affect ${nameOf(p[1])}${fromTag(p)}`,
  '-boost': (p) => `${nameOf(p[1])}: ${STATS[p[2]] || p[2]} +${p[3]}`, '-unboost': (p) => `${nameOf(p[1])}: ${STATS[p[2]] || p[2]} -${p[3]}`,
  '-status': (p) => `${nameOf(p[1])} is ${STATUS[p[2]] || esc(p[2])}${fromTag(p)}`, '-curestatus': (p) => `${nameOf(p[1])} cured of ${STATUS[p[2]] || esc(p[2])}`,
  cant: (p) => `${nameOf(p[1])} can't move (${esc(p[2])})`, '-fail': (p) => `${nameOf(p[1])}: it failed${p[2] ? ` (${esc(p[2])})` : ''}`,
  '-weather': (p) => (p.includes('[upkeep]') ? `${esc(p[1])} continues` : `Weather: ${esc(p[1])}${fromTag(p)}`),
  '-fieldstart': (p) => `${esc(p[1])} started`, '-fieldend': (p) => `${esc(p[1])} ended`,
  '-sidestart': (p) => `${esc(p[1])}: ${esc(p[2])} started`, '-sideend': (p) => `${esc(p[1])}: ${esc(p[2])} ended`,
  '-start': (p) => `${nameOf(p[1])}: ${esc(p[2])} started${fromTag(p)}`, '-end': (p) => `${nameOf(p[1])}: ${esc(p[2])} ended`,
  '-singleturn': (p) => `${nameOf(p[1])}: ${esc(p[2])}`, '-activate': (p) => `${p[1] ? nameOf(p[1]) + ': ' : ''}${esc(p[2])} activated`,
  '-ability': (p) => `[${nameOf(p[1])}'s ${esc(p[2])}]`, '-item': (p) => `${nameOf(p[1])} has ${esc(p[2])}${fromTag(p)}`,
  '-enditem': (p) => `${nameOf(p[1])}'s ${esc(p[2])} was used up`, '-mega': (p) => `<b>${nameOf(p[1])} Mega Evolved (${esc(p[3])})!</b>`,
  detailschange: (p) => `${nameOf(p[1])} became ${esc(p[2])}`, '-formechange': (p) => `${nameOf(p[1])} changed forme to ${esc(p[2])}`,
  '-hitcount': (p) => `Hit ${esc(p[2])} time(s)`, '-prepare': (p) => `${nameOf(p[1])} is preparing ${esc(p[2])}`,
  win: (p) => `<b>${esc(p[1])} won the battle!</b>`, tie: () => '<b>The battle ended in a tie.</b>',
};
function fromTag(p) { const f = p.find((x) => x.startsWith('[from]')); return f ? ` <span class="muted">(${esc(f.slice(7))})</span>` : ''; }

function renderLog(el) {
  const b = S.battle;
  const fr = S.frames[S.cur];
  const st = b.steps[Math.min(fr.t, b.steps.length - 1)];
  let curLine = -1;
  if (st) {
    const ev = fr.e >= 0 ? st.events[fr.e] : null;
    curLine = ev?.line ?? st.lines[0];
  }
  const lineFrame = new Map();
  S.frames.forEach((f, i) => {
    if (f.e >= 0) { const ln = b.steps[f.t].events[f.e].line; if (ln != null && !lineFrame.has(ln)) lineFrame.set(ln, i); }
  });
  const out = [];
  b.protocol.forEach((ln, i) => {
    const p = ln.split('|').slice(1);
    const type = p[0];
    if (type === 'turn') { out.push(`<div class="turnhead" data-line="${i}">Turn ${esc(p[1])}</div>`); return; }
    if (type === 'start') { out.push(`<div class="turnhead" data-line="${i}">Battle start</div>`); return; }
    const f = LOG[type];
    if (!f) return;                                           // header lines (player, poke, gen ...) are not shown
    out.push(`<div class="logline ${i === curLine ? 'cur' : ''} ${lineFrame.has(i) ? 'seekable' : ''}" data-line="${i}" title="${esc(ln)}">${f(p)}</div>`);
  });
  el.innerHTML = `<div class="log">${out.join('')}</div>`;
  el.querySelectorAll('.logline.seekable').forEach((x) => x.addEventListener('click', () => seek(lineFrame.get(+x.dataset.line))));
  const c = el.querySelector('.logline.cur');
  if (c) c.scrollIntoView({ block: 'nearest' });
}

function renderTab() {
  const el = document.getElementById('rv-tab');
  document.querySelectorAll('#rv-tabs button').forEach((x) => x.classList.toggle('on', x.dataset.tab === S.tab));
  if (S.tab === 'decision') renderDecision(el);
  else if (S.tab === 'belief') renderBelief(el);
  else renderLog(el);
}

// ---------------------------------------------------------------------------------------------------- timeline
function timeline() {
  const b = S.battle;
  const el = document.getElementById('rv-chart');
  if (S.chart) S.chart.dispose();
  const t = tokens();
  const seat = b.meta.learner_seat;
  const c = window.echarts.init(el, null, { renderer: 'canvas' });
  S.chart = c;
  const vals = [0, 1].map((s) => b.steps.map((st, i) => [i, st.value[s]]).filter((p) => p[1] != null));
  const hp = [0, 1].map((s) => b.steps.map((st, i) => [i, st.hp[s]]));
  const turnX = []; let last = null;
  b.steps.forEach((st, i) => { if (st.turn !== last) { turnX.push({ xAxis: i, turn: st.turn }); last = st.turn; } });
  const faints = [], errs = [];
  b.steps.forEach((st, i) => { st.events.forEach((ev) => { if (ev.kind === 'FAINT') faints.push([i, ev.actor >= 0 ? (Math.floor(ev.actor / 4) === seat ? -0.9 : 0.9) : 0]); }); if (st.err && st.err !== 8192) errs.push([i, 0]); if (st.overflow) errs.push([i, 0]); });
  const col = (s) => (s === seat ? t.series[0] : t.series[1]);
  const name = (s) => (s === seat ? 'learner' : 'opponent');
  const ax = { axisLine: { lineStyle: { color: t.axis } }, axisTick: { show: false }, axisLabel: { color: t.text2, fontSize: 10 }, splitLine: { show: false } };
  c.setOption({
    animation: false,
    grid: [{ left: 56, right: 30, top: 8, height: 64 }, { left: 56, right: 30, top: 92, height: 30 }],
    tooltip: { trigger: 'axis', confine: true, backgroundColor: t.surface, borderColor: t.axis, textStyle: { color: t.text, fontSize: 11 },
      formatter: (ps) => { const arr = (Array.isArray(ps) ? ps : [ps]).filter((p) => !p.seriesName.startsWith('_')); if (!arr.length) return ''; const i = arr[0].value[0]; return `<div style="color:${t.text2}">step ${i} · turn ${b.steps[i]?.turn ?? ''}</div>` + arr.map((p) => `${p.marker}${p.seriesName} <b>${fmtNum(p.value[1], 3)}</b>`).join('<br>'); } },
    axisPointer: { link: [{ xAxisIndex: 'all' }] },
    xAxis: [{ type: 'value', gridIndex: 0, min: 0, max: Math.max(1, b.steps.length - 1), ...ax, axisLabel: { show: false } },
      { type: 'value', gridIndex: 1, min: 0, max: Math.max(1, b.steps.length - 1), ...ax, name: 'step', nameLocation: 'end', nameGap: 6, nameTextStyle: { color: t.text2, fontSize: 10 } }],
    yAxis: [{ type: 'value', gridIndex: 0, min: -1, max: 1, interval: 1, ...ax, splitLine: { lineStyle: { color: t.grid } }, name: 'value', nameLocation: 'middle', nameRotate: 90, nameGap: 30, nameTextStyle: { color: t.text2, fontSize: 10 } },
      { type: 'value', gridIndex: 1, min: 0, max: 4, interval: 4, ...ax, splitLine: { lineStyle: { color: t.grid } }, name: 'HP sum', nameLocation: 'middle', nameRotate: 90, nameGap: 30, nameTextStyle: { color: t.text2, fontSize: 10 } }],
    series: [
      ...[0, 1].map((s) => ({ name: `${name(s)} value`, type: 'line', data: vals[s], xAxisIndex: 0, yAxisIndex: 0, color: col(s), symbol: 'circle', symbolSize: 4, lineStyle: { width: 2 }, step: false })),
      ...[0, 1].map((s) => ({ name: `${name(s)} HP sum`, type: 'line', data: hp[s], xAxisIndex: 1, yAxisIndex: 1, color: col(s), symbol: 'none', lineStyle: { width: 1.5 }, step: 'end' })),
      { name: '_turns', type: 'line', data: [], xAxisIndex: 0, yAxisIndex: 0, markLine: { silent: true, symbol: 'none', lineStyle: { color: t.grid, type: 'dotted', width: 1 }, label: { show: true, position: 'insideStartTop', formatter: (p) => `T${p.data.turn}`, color: t.text2, fontSize: 9 }, data: turnX.filter((x) => x.turn > 0) } },
      { name: 'faint', type: 'scatter', data: faints, xAxisIndex: 0, yAxisIndex: 0, symbol: 'diamond', symbolSize: 9, color: t.text, itemStyle: { borderColor: t.surface, borderWidth: 1 } },
      { name: 'error', type: 'scatter', data: errs, xAxisIndex: 0, yAxisIndex: 0, symbol: 'triangle', symbolSize: 11, color: getComputedStyle(document.documentElement).getPropertyValue('--critical').trim() },
      { name: '_cursor', type: 'line', data: [], xAxisIndex: 0, yAxisIndex: 0, markLine: { silent: true, symbol: 'none', animation: false, lineStyle: { color: t.text, width: 1.5, type: 'solid' }, label: { show: false }, data: [{ xAxis: 0 }] } },
    ],
  });
  c.getZr().on('click', (e) => {
    const p = c.convertFromPixel({ gridIndex: 0 }, [e.offsetX, e.offsetY]);
    if (!p) return;
    const step = Math.max(0, Math.min(b.steps.length - 1, Math.round(p[0])));
    seek(S.frames.findIndex((f) => f.t === step));
  });
}

function updateCursor() {
  const fr = S.frames[S.cur];
  if (S.chart) S.chart.setOption({ series: [{ name: '_cursor', markLine: { data: [{ xAxis: Math.min(fr.t, S.battle.steps.length - 1) + (fr.e >= 0 ? 0.5 * (fr.e + 1) / (S.battle.steps[fr.t].events.length + 1) : 0) }] } }] });
  const r = document.getElementById('rv-range');
  if (r) r.value = S.cur;
}

function seek(i) {
  if (i == null || i < 0) return;
  S.cur = Math.max(0, Math.min(S.frames.length - 1, i));
  renderBoard();
  renderTab();
  updateCursor();
}

// step helpers: ±event, ±decision (a decision step's start frame), ±turn (the first frame of a turn)
function jump(kind, dir) {
  const b = S.battle, fr = S.frames;
  if (kind === 'event') return seek(S.cur + dir);
  if (kind === 'decision') {
    for (let i = S.cur + dir; i >= 0 && i < fr.length; i += dir) {
      const f = fr[i];
      if (f.e < 0 && !f.end && b.steps[f.t].has_dec.some(Boolean)) return seek(i);
    }
    return seek(dir > 0 ? fr.length - 1 : 0);
  }
  // the turn a frame's events belong to: the turn after the previous step
  const turnIn = (f) => (f.end ? Infinity : f.t > 0 ? b.steps[f.t - 1].turn : -1);
  const firstOf = (turn) => fr.findIndex((f) => f.e < 0 && turnIn(f) === turn);
  const cur = turnIn(fr[S.cur]);
  if (dir > 0) {
    const i = fr.findIndex((f, k) => k > S.cur && f.e < 0 && turnIn(f) > cur);
    return seek(i < 0 ? fr.length - 1 : i);
  }
  const start = firstOf(cur);
  if (start >= 0 && start < S.cur) return seek(start);
  const prev = [...new Set(fr.slice(0, Math.max(0, start)).map(turnIn))].filter((x) => x < cur).pop();
  return seek(prev == null ? 0 : firstOf(prev));
}

function stop() {
  if (S.playing) { clearInterval(S.playing); S.playing = null; }
  const btn = document.getElementById('rv-play');
  if (btn) btn.textContent = '▶︎ play';
}
function play() {
  if (S.playing) return stop();
  const btn = document.getElementById('rv-play');
  btn.textContent = '❚❚ pause';
  S.playing = setInterval(() => {
    if (!document.getElementById('rv-root') || S.cur >= S.frames.length - 1) return stop();
    seek(S.cur + 1);
  }, 600 / S.speed);
}

function onKey(e) {
  if (!document.getElementById('rv-root') || ['INPUT', 'SELECT', 'TEXTAREA'].includes(e.target.tagName)) return;
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    e.preventDefault();
    jump(e.shiftKey ? 'turn' : 'event', e.key === 'ArrowRight' ? 1 : -1);
  } else if (e.key === ' ') { e.preventDefault(); play(); }
}
window.addEventListener('keydown', onKey);

// ---------------------------------------------------------------------------------------------------- viewer
async function renderViewer(ctx, bid) {
  const { main, run } = ctx;
  main.innerHTML = '<p class="muted">Loading battle ...</p>';
  const b = await getJSON(`/api/replay?run=${q(run.id)}&id=${q(bid)}`);
  S.battle = b;
  S.frames = buildFrames(b);
  S.cur = 0;
  const m = b.meta;
  const errs = (m.errors || []).filter((x) => x !== 'ERR_TURN_CAP');
  const chips = [
    `<span class="chip">update ${m.update}</span>`, `<span class="chip">vs ${esc(m.opponent)}</span>`,
    `<span class="chip">learner p${m.learner_seat + 1}</span>`, outcomeTag(m.outcome), `<span class="chip">${m.turns} turns</span>`,
    `<span class="chip">end: ${esc(m.end_reason)}</span>`,
    errs.length ? `<span class="chip lv-red">⚠︎ ${esc(errs.join(', '))}</span>` : '',
    m.events_overflow ? `<span class="chip lv-red">⚠︎ events overflow at ${m.events_overflow} steps</span>` : '',
    m.source !== 'engine' ? `<span class="chip lv-amber">source: ${esc(m.source)}</span>` : '',
    !DEX.ok ? '<span class="chip muted" title="run train/dash/fetch_assets.py for sprites and display names">no sprites</span>' : '',
  ].join('');
  main.innerHTML = `<div id="rv-root">
    <div class="rv-head"><a href="#/run/${q(run.id)}/replays" class="small">← all replays</a> <h1>${esc(m.id)}</h1><div class="chips">${chips}</div></div>
    <div class="rv-main">
      <div class="card rv-boardcard">
        <div class="rv-bar small"><div class="seg" id="rv-persp">${['learner', 'opponent', 'omniscient'].map((p) => `<button data-p="${p}" class="${S.persp === p ? 'on' : ''}">${p}</button>`).join('')}</div>
          <span class="muted" id="rv-pos"></span></div>
        <div id="rv-board" class="board"></div>
      </div>
      <div class="card rv-side">
        <div class="seg tabs2" id="rv-tabs"><button data-tab="decision">Decision</button><button data-tab="belief">Belief</button><button data-tab="log">Log</button></div>
        <div id="rv-tab" class="rv-tab"></div>
      </div>
    </div>
    <div class="card rv-timeline">
      <div class="rv-controls small">
        <button id="rv-turn-prev" title="previous turn (Shift+←)">⏮︎ turn</button>
        <button id="rv-dec-prev" title="previous decision">◀︎ decision</button>
        <button id="rv-ev-prev" title="previous event (←)">◀︎ event</button>
        <button id="rv-play" title="play / pause (space)">▶︎ play</button>
        <button id="rv-ev-next" title="next event (→)">event ▶︎</button>
        <button id="rv-dec-next" title="next decision">decision ▶︎</button>
        <button id="rv-turn-next" title="next turn (Shift+→)">turn ⏭︎</button>
        <label>speed <select id="rv-speed">${[0.5, 1, 2, 4].map((s) => `<option value="${s}" ${s === S.speed ? 'selected' : ''}>${s}×</option>`).join('')}</select></label>
        <input id="rv-range" type="range" min="0" max="${S.frames.length - 1}" value="0" aria-label="timeline position">
        <span class="legend inline"><span><span class="sw" style="border-color:${tokens().series[0]}"></span>learner</span><span><span class="sw" style="border-color:${tokens().series[1]}"></span>opponent</span><span>◆ faint</span><span class="lv-red">▲ error</span></span>
      </div>
      <div id="rv-chart" class="rv-chart"></div>
    </div></div>`;
  const on = (id, f) => document.getElementById(id).addEventListener('click', f);
  on('rv-turn-prev', () => jump('turn', -1)); on('rv-turn-next', () => jump('turn', 1));
  on('rv-dec-prev', () => jump('decision', -1)); on('rv-dec-next', () => jump('decision', 1));
  on('rv-ev-prev', () => jump('event', -1)); on('rv-ev-next', () => jump('event', 1));
  on('rv-play', play);
  document.getElementById('rv-speed').addEventListener('change', (e) => { S.speed = +e.target.value; if (S.playing) { stop(); play(); } });
  document.getElementById('rv-range').addEventListener('input', (e) => seek(+e.target.value));
  document.querySelectorAll('#rv-persp button').forEach((x) => x.addEventListener('click', () => {
    S.persp = x.dataset.p;
    document.querySelectorAll('#rv-persp button').forEach((y) => y.classList.toggle('on', y === x));
    renderBoard();
  }));
  document.querySelectorAll('#rv-tabs button').forEach((x) => x.addEventListener('click', () => { S.tab = x.dataset.tab; renderTab(); }));
  timeline();
  seek(0);
}

window.addEventListener('resize', () => { if (S.chart && document.getElementById('rv-chart')) S.chart.resize(); });
