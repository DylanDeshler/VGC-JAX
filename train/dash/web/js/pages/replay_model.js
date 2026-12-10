// Replay viewer model (no DOM, no imports: node can load it for tests): frames, the board state at a frame, the
// readable protocol log (one table shared by the Log tab and the board's caption), the per-frame narration
// (caption, recent events, acting / targeted mons) and the play pacing. replays.js renders it.
// battle.json is documented in train/dash/replay.py.

export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const STATS = { atk: 'Atk', def: 'Def', spa: 'SpA', spd: 'SpD', spe: 'Spe', accuracy: 'Acc', evasion: 'Eva' };
export const STATUS = { brn: 'BRN', par: 'PAR', psn: 'PSN', tox: 'TOX', slp: 'SLP', frz: 'FRZ', fnt: 'FNT' };
const PHASE = { 0: 'team preview', 1: 'moves', 2: 'replacing fainted mons', 3: 'end', 4: 'moves' };

// ---------------------------------------------------------------------------------------------------- frames
// Per step a 'start' frame (the board the step began from) then one frame per event; a final 'end' frame.
export function buildFrames(b) {
  const fr = [];
  b.steps.forEach((st, t) => {
    fr.push({ t, e: -1 });
    st.events.forEach((_, e) => fr.push({ t, e }));
  });
  fr.push({ t: b.steps.length, e: -1, end: true });
  return fr;
}

const clone = (x) => JSON.parse(JSON.stringify(x));
export function viewKey(b, persp) {
  const seat = b.meta.learner_seat;
  return persp === 'omniscient' ? 'truth' : `p${persp === 'learner' ? seat : 1 - seat}`;
}

export function findMon(view, ref) {
  const s = Math.floor(ref / 4), bb = ref % 4;
  return view.sides[s].mons.find((m) => m.b === bb);
}

function identPos(line) {
  const m = /\|p([12])([ab]): /.exec(line || '');
  return m ? 'ab'.indexOf(m[2]) : null;
}

// Fill a mon's identity from its team sheet when the board left it blank (team-preview placeholder rows): a mon
// that is switched in always has a species.
function fillFromSheet(m, b, s, own) {
  const sheet = b.teams[s].brought[m.b];
  const sh = b.teams[s].sheets[sheet];
  if (!sh) return;
  m.sheet = sheet;
  m.species = sh.species;
  if (own && !m.maxhp && sh.maxhp) { m.maxhp = sh.maxhp; m.hp = Math.round((m.hp_pct ?? 100) * sh.maxhp / 100); }
  if (own && !m.item) { m.item = sh.item; m.item_known = true; }
  if (own && !m.ability) { m.ability = sh.ability; m.ability_known = true; }
}

// Apply one event record to a view (HP, faints, switches, status, boosts, field / side) between decision boards.
export function applyEvent(view, ev, b, vkey) {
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
      const own = vkey === 'truth' || vkey === `p${s}`;
      let m = mon;
      if (!m) {
        m = { b: a % 4, sheet: -1, species: '', slot: -1, hp_pct: ev.v1, status: '', fainted: false, boosts: {}, volatiles: [],
          item: '', ability: '', item_known: false, ability_known: false };
        view.sides[s].mons.push(m);
        if (view.sides[s].unseen) view.sides[s].unseen -= 1;
      }
      m.hp_pct = ev.v1;
      if (!m.species) fillFromSheet(m, b, s, own);
      if (pos != null) for (const o of view.sides[s].mons) if (o !== m && o.slot === pos) { o.slot = -1; o.boosts = {}; o.volatiles = []; }
      m.slot = pos ?? m.slot; m.boosts = {}; m.volatiles = []; m.fainted = ev.v1 <= 0 ? m.fainted : false;
      break;
    }
    case 'STATUS': if (mon) mon.status = ev.move; break;
    case 'CURESTATUS': if (mon) mon.status = ''; break;
    case 'BOOST': if (mon) { const k = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'][ev.v1]; if (k) mon.boosts[k] = Math.max(-6, Math.min(6, (mon.boosts[k] || 0) + (ev.flags & 1 ? -ev.v2 : ev.v2))); } break;
    case 'CLEARBOOST': case 'CLEARALLBOOST': if (mon) mon.boosts = {}; else if (ev.kind === 'CLEARALLBOOST') view.sides.forEach((sd) => sd.mons.forEach((m) => { m.boosts = {}; })); break;
    case 'DETAILSCHANGE': case 'FORMECHANGE': if (mon && ev.v1) mon.species = ev.v1; if (mon && ev.ability) { mon.ability = ev.ability; mon.ability_known = true; } break;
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

// The board at frame i from a perspective: {board, view, step, turn, phase (label), preview, end}.
export function stateAt(b, frames, i, persp) {
  const fr = frames[i];
  const vkey = viewKey(b, persp);
  if (fr.end) {
    const last = b.boards[b.boards.length - 1];
    if (last.t === b.steps.length) return { board: last, view: last.views[vkey], step: null, turn: last.turn, phase: 'end', preview: false, end: true };
  }
  const t = Math.min(fr.t, b.steps.length - 1);
  const st = b.steps[t];
  const bd = b.boards[st.board];
  const view = clone(bd.views[vkey]);
  let turn = bd.turn;
  const apply = (ev) => { applyEvent(view, ev, b, vkey); if (ev.kind === 'TURN' && ev.v1 > 0) turn = ev.v1; };
  for (let u = bd.t; u < t; u++) for (const ev of b.steps[u].events) apply(ev);
  const turnBefore = turn;
  const upto = fr.end ? st.events.length - 1 : fr.e;
  for (let e = 0; e <= upto; e++) apply(st.events[e]);
  const preview = bd.phase === 0 && fr.e < 0 && !fr.end && t === bd.t;
  let phase = PHASE[bd.phase] ?? '';
  if (bd.phase === 0 && !preview) phase = turn > 0 ? 'moves' : 'leads';
  if (bd.phase === 2 && turn > turnBefore) phase = 'moves';      // the replacements are in; the next turn began
  if (fr.end) phase = 'end';
  return { board: bd, view, step: st, turn: fr.end ? b.meta.turns : turn, phase, preview, end: !!fr.end };
}

// ---------------------------------------------------------------------------------------------------- readable log
// PS protocol -> readable text (a small template table). readableLog() walks the whole protocol once and tracks
// each mon's last HP so damage / heal lines read "94% → 89%"; the Log tab and the board caption both use it.
export function nameOf(id) { const m = /^p([12])[ab]?: (.*)$/.exec(id || ''); return m ? `${esc(m[2])} (p${m[1]})` : esc(id || ''); }
const monKey = (id) => { const m = /^p([12])[ab]?: (.*)$/.exec(id || ''); return m ? `p${m[1]}: ${m[2]}` : id; };
export function fromTag(p) { const f = p.find((x) => x.startsWith('[from]')); return f ? ` <span class="muted">(${esc(f.slice(7))})</span>` : ''; }
const hpPct = (s) => { const m = /^(\d+)(?:\/(\d+))?/.exec(s || ''); if (!m) return null; return m[2] ? Math.round(100 * +m[1] / +m[2]) : +m[1]; };
const hpChange = (before, hp) => {
  const now = hpPct(hp);
  if (now == null) return esc(hp);
  return before != null && before !== now ? `${before}% → ${now}%` : `${now}%`;
};
const targets = (p) => {
  const sp = p.find((x) => x.startsWith('[spread] '));
  if (sp) return sp.slice(9).split(',').map((x) => esc(x)).join(', ');
  return p[3] ? nameOf(p[3]) : '';
};
export const LOG = {
  move: (p) => `${nameOf(p[1])} used <b>${esc(p[2])}</b>${targets(p) ? ` on ${targets(p)}` : ''}${p.includes('[miss]') ? ' (missed)' : ''}`,
  switch: (p) => `${nameOf(p[1])} was sent out${p[3] && hpPct(p[3]) !== 100 ? ` (${hpChange(null, p[3])})` : ''}`, drag: (p) => `${nameOf(p[1])} was dragged out`,
  '-damage': (p, c) => `${nameOf(p[1])} took damage: ${hpChange(c.before, p[2])}${fromTag(p)}`,
  '-heal': (p, c) => `${nameOf(p[1])} healed: ${hpChange(c.before, p[2])}${fromTag(p)}`,
  '-sethp': (p, c) => `${nameOf(p[1])} HP set: ${hpChange(c.before, p[2])}${fromTag(p)}`,
  faint: (p) => `<b>${nameOf(p[1])} fainted!</b>`, '-supereffective': () => "It's super effective!", '-resisted': () => "It's not very effective...",
  '-crit': (p) => `A critical hit on ${nameOf(p[1])}!`, '-miss': (p) => `${nameOf(p[1])} missed`, '-immune': (p) => `It doesn't affect ${nameOf(p[1])}${fromTag(p)}`,
  '-boost': (p) => `${nameOf(p[1])}: ${STATS[p[2]] || esc(p[2])} +${esc(p[3])}`, '-unboost': (p) => `${nameOf(p[1])}: ${STATS[p[2]] || esc(p[2])} -${esc(p[3])}`,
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

// Per protocol line: {type, html} (html null for header lines the log does not show; turn / start are headings).
export function readableLog(protocol) {
  const hp = new Map();
  return protocol.map((ln) => {
    const p = ln.split('|').slice(1);
    const type = p[0];
    if (type === 'turn') return { type, html: `Turn ${esc(p[1])}`, heading: true };
    if (type === 'start') return { type, html: 'Battle start', heading: true };
    const f = LOG[type];
    if (!f) return { type, html: null };
    const key = monKey(p[1]);
    const html = f(p, { before: hp.get(key) });
    if (['switch', 'drag', '-damage', '-heal', '-sethp'].includes(type)) { const v = hpPct(type === 'switch' || type === 'drag' ? p[3] : p[2]); if (v != null) hp.set(key, v); }
    if (type === 'faint') hp.set(key, 0);
    return { type, html };
  });
}

// ---------------------------------------------------------------------------------------------------- narration
const MOVE_RESULT = new Set(['DAMAGE', 'HEAL', 'CRIT', 'SUPEREFFECTIVE', 'RESISTED', 'IMMUNE', 'MISS', 'FAIL', 'BOOST', 'STATUS',
  'HITCOUNT', 'OHKO', 'START', 'SINGLETURN', 'ACTIVATE', 'ITEM', 'ENDITEM', 'ABILITY', 'FAINT', 'BLOCK', 'SETBOOST', 'CLEARBOOST',
  'CURESTATUS', 'FORMECHANGE', 'TRANSFORM', 'COPYBOOST']);
const SUBJECT_IS_ACTOR = new Set(['MOVE', 'SWITCH', 'CANT', 'MEGA', 'PREPARE', 'DETAILSCHANGE', 'MUSTRECHARGE']);
const validRef = (r) => Number.isInteger(r) && r >= 0 && r < 8;

// Spread targets of a move line ('[spread] p1a,p2b') as refs, through the view's field slots.
function spreadRefs(line, view) {
  const sp = (line || '').split('|').find((x) => x.startsWith('[spread] '));
  if (!sp) return [];
  return sp.slice(9).split(',').map((id) => {
    const m = /^p([12])([ab])$/.exec(id.trim());
    if (!m) return null;
    const s = +m[1] - 1, slot = 'ab'.indexOf(m[2]);
    const mon = view.sides[s].mons.find((x) => x.slot === slot);
    return mon && mon.b != null ? s * 4 + mon.b : null;
  }).filter((r) => r != null);
}

// Acting (src) and affected (tgt) mon refs of event e of step st: a move's user and targets; a move result (damage,
// effectiveness, crit, boosts ... without a [from] tag) keeps the step's latest move user as the actor.
export function eventRefs(b, st, e, view) {
  const ev = st.events[e];
  const line = ev.line != null ? b.protocol[ev.line] : '';
  const src = new Set(), tgt = new Set();
  if (ev.kind === 'MOVE') {
    if (validRef(ev.actor)) src.add(ev.actor);
    const sp = spreadRefs(line, view);
    if (sp.length) sp.forEach((r) => tgt.add(r)); else if (validRef(ev.target) && ev.target !== ev.actor) tgt.add(ev.target);
  } else if (SUBJECT_IS_ACTOR.has(ev.kind)) {
    if (validRef(ev.actor)) src.add(ev.actor);
  } else if (!['SIDESTART', 'SIDEEND', 'TURN', 'WEATHER', 'FIELDSTART', 'FIELDEND'].includes(ev.kind)) {
    if (validRef(ev.actor)) tgt.add(ev.actor);
    const from = line.includes('[from]');
    if (validRef(ev.target) && ev.target !== ev.actor && /\[of\]/.test(line)) src.add(ev.target);
    if (MOVE_RESULT.has(ev.kind) && !from) {
      for (let k = e - 1; k >= 0; k--) {
        const pk = st.events[k].kind;
        if (pk === 'MOVE') { if (validRef(st.events[k].actor)) src.add(st.events[k].actor); break; }
        if (['SWITCH', 'TURN', 'CANT'].includes(pk)) break;
      }
    }
  }
  for (const r of src) tgt.delete(r);
  return { src: [...src], tgt: [...tgt] };
}

// Caption of a frame: {html, kind ('preview' / 'decision' / 'event' / 'end' / 'idle')}.
function caption(b, frames, i, log, persp) {
  const fr = frames[i];
  const seat = b.meta.learner_seat;
  const who = (s) => `p${s + 1} ${esc(b.teams[s].label)}`;
  if (fr.end) {
    const last = [...b.protocol].reverse().findIndex((ln) => /^\|(win|tie)\|/.test(ln));
    const html = last >= 0 ? log[b.protocol.length - 1 - last].html : `Battle not finished (${esc(b.meta.end_reason)})`;
    return { kind: 'end', html };
  }
  const st = b.steps[fr.t];
  if (fr.e >= 0) {
    const ev = st.events[fr.e];
    const r = ev.line != null ? log[ev.line] : null;
    return { kind: 'event', html: r?.html || `<span class="muted">${esc(ev.kind.toLowerCase())}</span>` };
  }
  const bd = b.boards[st.board];
  if (bd.phase === 0 && bd.t === fr.t) return { kind: 'preview', html: 'Team preview: each side brings 4 of its 6 and picks two leads.' };
  if (st.has_dec.some(Boolean)) {
    const order = [seat, 1 - seat].filter((s) => st.has_dec[s]);
    const parts = order.map((s) => (st.actions[s] ? `${who(s)} chose <b>${esc(st.actions[s].replace(/ {2}\+ {2}/g, ' + '))}</b>` : `${who(s)} chose (not introspected)`));
    const head = bd.phase === 2 && bd.t === fr.t ? 'Replacing fainted mons: ' : '';
    return { kind: 'decision', html: head + parts.join(' · ') };
  }
  return { kind: 'idle', html: st.events.length ? '<span class="muted">the turn continues …</span>' : '<span class="muted">…</span>' };
}

// Everything the board needs to narrate frame i: the state, the caption, up to `nHist` earlier event captions,
// the acting / affected refs, and the HP change of each mon since the previous frame ({ref: delta pct}).
export function narrate(b, frames, i, persp, log, nHist = 3) {
  const state = stateAt(b, frames, i, persp);
  const cap = caption(b, frames, i, log, persp);
  const hist = [];
  for (let k = i - 1; k >= 0 && hist.length < nHist; k--) {
    const f = frames[k];
    if (f.e < 0) {
      const c = caption(b, frames, k, log, persp);
      if (c.kind === 'preview') break;
      if (c.kind === 'decision') hist.push(c.html);
      continue;
    }
    hist.push(caption(b, frames, k, log, persp).html);
  }
  hist.reverse();
  const fr = frames[i];
  const refs = fr.e >= 0 ? eventRefs(b, b.steps[fr.t], fr.e, state.view) : { src: [], tgt: [] };
  const delta = {};
  if (i > 0 && !state.preview) {
    const prev = stateAt(b, frames, i - 1, persp);
    if (!prev.preview) {
      state.view.sides.forEach((sd, s) => sd.mons.forEach((m) => {
        const o = prev.view.sides[s].mons.find((x) => x.b === m.b);
        if (m.b != null && o && o.hp_pct !== m.hp_pct) delta[s * 4 + m.b] = m.hp_pct - o.hp_pct;
      }));
    }
  }
  return { state, caption: cap, hist, src: refs.src, tgt: refs.tgt, delta };
}

// ---------------------------------------------------------------------------------------------------- pacing
// How long frame i stays on screen while playing at 1x (ms): long enough to read the caption.
const DWELL = { MOVE: 1400, SWITCH: 1100, DAMAGE: 1100, HEAL: 1000, FAINT: 1400, TURN: 900, MEGA: 1400, CANT: 1200 };
export function frameDelay(b, frames, i) {
  const fr = frames[i];
  if (!fr || fr.end) return 1500;
  const st = b.steps[fr.t];
  if (fr.e < 0) {
    const bd = b.boards[st.board];
    if (bd.phase === 0 && bd.t === fr.t) return 1500;
    return st.has_dec.some(Boolean) ? 1300 : 150;
  }
  const ev = st.events[fr.e];
  if (ev.line == null) return 200;
  return DWELL[ev.kind] ?? 850;
}
