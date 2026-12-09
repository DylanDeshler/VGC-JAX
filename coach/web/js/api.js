// coach JSON API client.
export async function api(path, body) {
  const opt = body === undefined ? { cache: 'no-store' } : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  let j = null;
  try { j = await r.json(); } catch (_) { /* not JSON */ }
  if (!r.ok || (j && j.error)) throw new Error((j && j.error) || `${path}: HTTP ${r.status}`);
  return j;
}

let DEXP = null;
export function coachDex() { if (!DEXP) DEXP = api('/api/dex'); return DEXP; }

const STAT6 = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
// Champions stat formula (data/mods/champions/scripts.ts statModify; coach/dexdata.py calc_stats)
export function calcStats(dex, species, sp6, nature) {
  const b = dex.species[species]?.stats || {};
  const nat = dex.natures[nature] || {};
  const out = {};
  STAT6.slice(1).forEach((k, i) => {
    let x = (b[k] || 0) + (sp6[i + 1] || 0) + 20;
    if (nat.plus === k) x = Math.floor(((x * 110) & 0xffff) / 100);
    else if (nat.minus === k) x = Math.floor(((x * 90) & 0xffff) / 100);
    out[k] = x;
  });
  out.hp = (b.hp || 0) + (sp6[0] || 0) + 75;
  return out;
}

// HP input: "45" / "45%" -> percent; "123/201" or "123hp" -> exact (own side)
export function parseHP(s, maxhp) {
  s = String(s ?? '').trim().toLowerCase();
  if (!s) return null;
  let m = /^(\d+)\s*\/\s*(\d+)$/.exec(s);
  if (m) { const ex = +m[1], mx = +m[2]; return { hp: ex <= 0 ? 0 : Math.max(1, Math.ceil((100 * ex) / mx)), exact: ex }; }
  m = /^(\d+)\s*hp$/.exec(s);
  if (m && maxhp) { const ex = Math.min(+m[1], maxhp); return { hp: ex <= 0 ? 0 : Math.max(1, Math.ceil((100 * ex) / maxhp)), exact: ex }; }
  m = /^(\d+(?:\.\d+)?)\s*%?$/.exec(s);
  if (m) return { hp: Math.max(0, Math.min(100, Math.round(+m[1]))) };
  return null;
}
export const hpText = (h) => (h ? (h.exact != null ? `${h.exact}hp` : `${h.hp}`) : '');
export const toID = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');
