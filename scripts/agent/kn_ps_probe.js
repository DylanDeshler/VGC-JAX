'use strict';
/**
 * PS ground truth for tests/unit/test_knowledge_adversarial.py, for cases the oracle RPC `damage` cannot express.
 * Reads one JSON request on stdin, writes the JSON answer on stdout. Run with PS_ROOT / NODE_PATH set.
 *
 *   {mode: 'damage', cases: [...]}   oracle/lib/support.js `damage` (same board: p1a attacker, p2a defender, a filler
 *        partner each), plus knobs: atkHP / defHP (fraction of max HP), atkFainted (p1 totalFainted, Last Respects),
 *        timesAttacked (Rage Fist), pseudo: [id] (gravity ...), defVolatiles: [id] (smackdown ...), megaAtk / megaDef
 *        (runMegaEvo before the hit), defNoItem (item removed), modify (default true: ModifyType / ModifyMove run as
 *        in useMoveInner, so -ate / Liquid Voice / Weather Ball types apply). Returns getDamage or null.
 *   {mode: 'battle', p1: packed, p2: packed, choices: [[c1, c2], ...], seed?} plays the turns (team preview first:
 *        'team 1234') and returns {log, hp: {p1a, p1b, p2a, p2b}} (current HP, maxhp) and the move order of the
 *        last turn ['p1a: X', ...].
 *   {mode: 'stats', sets: [packed]} oracle/lib/support.js `stats` (storedStats, maxhp per set).
 * PS: sim/battle-actions.ts getDamage; data/mods/champions/scripts.ts modifyDamage.
 */
const path = require('path');
const lib = path.join(__dirname, '..', '..', 'oracle', 'lib');
const { Battle, Teams, FORMAT } = require(path.join(lib, 'ps'));
const { InstrumentedPRNG } = require(path.join(lib, 'rng'));

const ZERO_SEED = 'sodium,' + '0'.repeat(32);
const one = t => { const u = typeof t === 'string' ? Teams.unpack(t) : t; return Array.isArray(u) ? u[0] : u; };

function damage(c) {
	const prng = new InstrumentedPRNG({ seed: ZERO_SEED, mode: 'override', ctx: true, stack: false, markers: true,
		classifier: 'markers' });
	const battle = new Battle({ formatid: FORMAT, seed: ZERO_SEED, prng });
	prng.attach(battle);
	const fill = one(c.filler || c.attacker);
	battle.setPlayer('p1', { name: 'a', team: [one(c.attacker), fill] });
	battle.setPlayer('p2', { name: 'b', team: [one(c.defender), c.defFiller ? one(c.defFiller) : fill] });
	battle.makeChoices('team 12', 'team 12');
	const src = battle.p1.active[0]; const tgt = battle.p2.active[0];
	if (c.megaAtk) battle.actions.runMegaEvo(src);
	if (c.megaDef) battle.actions.runMegaEvo(tgt);
	if (c.atkBoosts) Object.assign(src.boosts, c.atkBoosts);
	if (c.defBoosts) Object.assign(tgt.boosts, c.defBoosts);
	if (c.atkStatus) src.setStatus(c.atkStatus, src);
	if (c.defStatus) tgt.setStatus(c.defStatus, tgt);
	if (c.atkHP !== undefined) src.hp = Math.max(1, Math.floor(src.maxhp * c.atkHP));
	if (c.defHP !== undefined) tgt.hp = Math.max(1, Math.floor(tgt.maxhp * c.defHP));
	if (c.atkFainted) battle.p1.totalFainted = c.atkFainted;
	if (c.timesAttacked) src.timesAttacked = c.timesAttacked;
	if (c.defNoItem) tgt.setItem('');
	if (c.weather) battle.field.setWeather(c.weather, src);
	if (c.terrain) battle.field.setTerrain(c.terrain, src);
	for (const pw of c.pseudo || []) battle.field.addPseudoWeather(pw, src);
	for (const v of c.defVolatiles || []) tgt.addVolatile(v, src);
	for (const [sid, list] of Object.entries(c.sideConditions || {})) {
		for (const cond of list) battle[sid].addSideCondition(cond, sid === 'p1' ? src : tgt);
	}
	const move = battle.dex.getActiveMove(c.move);
	if (c.spread) move.spreadHit = true;
	if (c.modify !== false) {
		battle.setActiveMove(move, src, tgt);
		battle.singleEvent('ModifyType', move, null, src, tgt, move, move);
		battle.singleEvent('ModifyMove', move, null, src, tgt, move, move);
		battle.runEvent('ModifyType', src, tgt, move, move);
		battle.runEvent('ModifyMove', src, tgt, move, move);
	}
	move.hit = 1;
	battle.setActiveMove(move, src, tgt);
	prng.policy = d => {
		if (d.kind === 'CRIT') return !!c.crit;
		if (d.kind === 'DAMAGE_ROLL') return c.roll || 0;
		return undefined;
	};
	const r = battle.actions.getDamage(src, tgt, move, true);
	return { dmg: typeof r === 'number' ? r : null, maxhp: tgt.maxhp, type: move.type };
}

function battleMode(q) {
	const battle = new Battle({ formatid: FORMAT, seed: q.seed || ZERO_SEED });
	battle.setPlayer('p1', { name: 'a', team: Teams.unpack(q.p1) });
	battle.setPlayer('p2', { name: 'b', team: Teams.unpack(q.p2) });
	let start = 0;
	for (const [a, b] of q.choices) { start = battle.log.length; battle.makeChoices(a, b); }
	const hp = {};
	for (const s of battle.sides) s.active.forEach((p, i) => { if (p) hp[s.id + 'ab'[i]] = [p.hp, p.maxhp]; });
	const order = battle.log.slice(start).filter(l => l.startsWith('|move|')).map(l => l.split('|')[2]);
	return { log: battle.log.slice(start), hp, order };
}

let buf = '';
process.stdin.on('data', d => { buf += d; });
process.stdin.on('end', () => {
	const q = JSON.parse(buf);
	let out;
	if (q.mode === 'battle') out = battleMode(q);
	else if (q.mode === 'stats') out = require(path.join(lib, 'support')).stats({ sets: q.sets });
	else out = q.cases.map(damage);
	process.stdout.write(JSON.stringify(out));
});
