// Shared battle-viewer pieces (dex names + sprites, mon cards, sides, field strip, probability bars, readable
// protocol log): used by the dashboard's replay viewer (pages/replays.js) and the coach app (coach/web/).
import { fmtNum } from './charts.js';
import { esc } from './ui.js';

export const T = '︎';
export const STATS = { atk: 'Atk', def: 'Def', spa: 'SpA', spd: 'SpD', spe: 'Spe', accuracy: 'Acc', evasion: 'Eva' };
export const STATUS = { brn: 'BRN', par: 'PAR', psn: 'PSN', tox: 'TOX', slp: 'SLP', frz: 'FRZ', fnt: 'FNT' };
// type colours for the sprite-less card (presentation only)
export const TYPE_COL = { Normal: '#9fa19f', Fire: '#e62829', Water: '#2980ef', Electric: '#fac000', Grass: '#3fa129', Ice: '#3dcef3',
  Fighting: '#ff8000', Poison: '#9141cb', Ground: '#915121', Flying: '#81b9ef', Psychic: '#ef4179', Bug: '#91a119', Rock: '#afa981',
  Ghost: '#704170', Dragon: '#5060e1', Dark: '#624d4e', Steel: '#60a1b8', Fairy: '#ef70ef' };

// ---------------------------------------------------------------------------------------------------- dex + sprites
export let DEX = null;
export async function loadDex() {
  if (DEX) return DEX;
  const get = async (p) => { try { const r = await fetch(p); return r.ok ? r.json() : null; } catch (_) { return null; } };
  const [dex, sprites] = await Promise.all([get('assets/dex.json'), get('assets/sprites.json')]);
  DEX = { dex: dex || { species: {}, moves: {}, items: {}, abilities: {} }, sprites: sprites || {}, ok: !!dex };
  return DEX;
}
export const title1 = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');
export const spName = (id) => (DEX?.dex.species[id]?.[0]) || title1(id);
export const spTypes = (id) => DEX?.dex.species[id]?.[1] || [];
export const itemName = (id) => DEX?.dex.items[id] || title1(id);
export const abilName = (id) => DEX?.dex.abilities[id] || title1(id);
export const moveName = (id) => DEX?.dex.moves[id]?.[0] || title1(id);
export const effName = (id) => DEX?.dex.moves[id]?.[0] || DEX?.dex.abilities[id] || DEX?.dex.items[id] || title1(id);

export function sprite(id, back = false, cls = '') {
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


// ---------------------------------------------------------------------------------------------------- board render
export function hpClass(p) { return p > 50 ? 'hp-hi' : p > 20 ? 'hp-mid' : 'hp-lo'; }

export function itemAbil(m, omni) {
  const part = (kind, val, known) => {
    const nm = val ? (kind === 'item' ? itemName(val) : abilName(val)) : '';
    if (omni) return nm ? `<span class="${known ? '' : 'hidden-truth'}" title="${known ? 'revealed to the opponent' : 'hidden from the opponent (truth)'}">${esc(nm)}</span>` : '<span class="muted">none</span>';
    return nm ? esc(nm) : '<span class="muted" title="not revealed">?</span>';
  };
  return `<div class="ia small"><span class="lbl">item</span> ${part('item', m.item, m.item_known)} · <span class="lbl">ability</span> ${part('ability', m.ability, m.ability_known)}</div>`;
}

export function monCard(m, back, omni, player) {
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

export function sideHTML(view, s, back, omni, b) {
  const sd = view.sides[s];
  const player = `p${s + 1}`;
  const act = [0, 1].map((k) => sd.mons.find((m) => m.slot === k && !(m.fainted && false)));
  const bench = sd.mons.filter((m) => m.slot < 0);
  const pips = bench.map((m) => `<span class="pip ${m.fainted ? 'fainted' : ''}" title="${esc(spName(m.species))} ${m.hp_pct}%${m.fainted ? ' (fainted)' : ''}">
      ${sprite(m.species, false, 'tiny')}<span class="pipbar"><span class="${hpClass(m.hp_pct)}" style="width:${m.hp_pct}%"></span></span></span>`).join('') +
    Array.from({ length: sd.unseen || 0 }, () => '<span class="pip unseen" title="not yet seen">?</span>').join('');
  const conds = sd.conditions.map((c) => `<span class="chip side">${esc(effName(c.id))}${c.turns ? ` <span class="muted">${c.turns}</span>` : ''}</span>`).join('');
  const label = typeof b === 'string' ? b : (b?.teams?.[s]?.label ?? '');
  return `<div class="side side-${back ? 'near' : 'far'}">
    <div class="sidehead small"><b>${player}</b> <span class="muted">${esc(label)}</span> · ${sd.left} left${sd.mega_used ? ' · Mega used' : ''}
      <span class="conds">${conds}</span><span class="bench">${pips}</span></div>
    <div class="actives">${act.map((m) => monCard(m, back, omni, player)).join('')}</div></div>`;
}

export function fieldHTML(f) {
  const items = [];
  if (f.weather) items.push(`<span class="chip field">${esc(effName(f.weather))}${f.weather_turns ? ` <span class="muted">${f.weather_turns}</span>` : ''}</span>`);
  if (f.terrain) items.push(`<span class="chip field">${esc(effName(f.terrain))}${f.terrain_turns ? ` <span class="muted">${f.terrain_turns}</span>` : ''}</span>`);
  for (const p of f.pseudo || []) items.push(`<span class="chip field">${esc(effName(p.id))}${p.turns ? ` <span class="muted">${p.turns}</span>` : ''}</span>`);
  return `<div class="fieldstrip small"><span class="muted">field</span> ${items.length ? items.join('') : '<span class="muted">clear</span>'}</div>`;
}

export function bars(items, chosen, key = 'a') {
  if (!items?.length) return '<p class="muted small">–</p>';
  const seen = new Map();
  items = items.map((x) => { const n = (seen.get(x.label) || 0) + 1; seen.set(x.label, n); return n > 1 ? { ...x, label: `${x.label} (variant ${n}, action ${x.a}${key === 'joint' ? '/' + x.b : ''})` } : x; });
  return `<div class="bars">${items.map((x) => {
    const on = chosen != null && (key === 'joint' ? x.a === chosen.a && x.b === chosen.b : x[key] === chosen);
    return `<div class="barrow ${on ? 'chosen' : ''}"><span class="blabel" title="${esc(x.label)}">${esc(x.label)}${on ? ' <b class="small">(chosen)</b>' : ''}</span>
      <span class="btrack"><span class="bfill" style="width:${(100 * (x.p || 0)).toFixed(1)}%"></span></span><span class="bval">${fmtNum(100 * (x.p || 0), 3)}%</span></div>`;
  }).join('')}</div>`;
}


export function nameOf(id) { const m = /^p([12])[ab]?: (.*)$/.exec(id || ''); return m ? `${m[2]} (p${m[1]})` : esc(id || ''); }
export const LOG = {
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
export function fromTag(p) { const f = p.find((x) => x.startsWith('[from]')); return f ? ` <span class="muted">(${esc(f.slice(7))})</span>` : ''; }

// One protocol line -> readable HTML ('' for header / unknown lines).
export function logLineHTML(ln) {
  const p = ln.split('|').slice(1);
  const f = LOG[p[0]];
  return f ? f(p) : '';
}
