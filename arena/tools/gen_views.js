#!/usr/bin/env node
'use strict';
/**
 * Oracle battles for the policy client's differential test (arena/policy, arena/tools/diff_obs.py).
 *
 *   PS_ROOT=../ps-server node arena/tools/gen_views.js --n 20 --seed 1 [--pool md_v1[,probe_v1]] [--focus probe_v1]
 *       [--legal 1] [--snap 1] [--policy random] --out FILE.jsonl
 *   ... --replay OLD.jsonl: re-run OLD's battles (same PS seed, teams and choices) to rebuild snapshots / legal sets
 *       (a fixture regenerated after an observe() change keeps its battles)
 *
 * Teams come from the arena pools (arena/teams/<pool>.jsonl, comma-separated pools are concatenated; two distinct
 * teams per battle, drawn with the oracle's HarnessRNG; --focus: p1's team from that pool). The battle runs in-process on the pinned PS through oracle/lib/trace.js newBattle (the conformance
 * oracle's instrumented battle); choices come from oracle/lib/policy.js. One JSON line per battle:
 *   {seed, teams: [packed, packed], team_sets, winner, decisions: [{k, turn, phase, requests: [r1, r2],
 *    log: [omniscient protocol lines since the previous decision, |split| blocks included],
 *    events: oracle/lib/protocol.js reduce(log) (refs side*4 + brought index),
 *    snap: snapshotOf(battle) (with --snap), legal: support.legalForBattle per side (with --legal), choices}],
 *   tail: {log, events}}   (the lines after the last decision)
 * `log` at decision k is what both players' streams carried before the decision's requests (PS sends the battle
 * update before the requests: sim/battle.ts sendUpdates), so a client tracker fed the player's view of `log` and then
 * `requests[side]` sees exactly what a live client sees. Nothing is written to oracle/.
 */
const fs = require('fs');
const path = require('path');

const ORACLE = path.join(__dirname, '..', '..', 'oracle', 'lib');
const tr = require(path.join(ORACLE, 'trace'));
const T = require(path.join(ORACLE, 'teams'));
const seeds = require(path.join(ORACLE, 'seeds'));
const { getPolicy } = require(path.join(ORACLE, 'policy'));
const protocol = require(path.join(ORACLE, 'protocol'));
const { Teams } = require(path.join(ORACLE, 'ps'));

function parseArgs(argv) {
	const out = {};
	for (let i = 0; i < argv.length; i++) {
		if (argv[i].startsWith('--')) out[argv[i].slice(2)] = argv[i + 1] !== undefined && !argv[i + 1].startsWith('--') ? argv[++i] : 'true';
	}
	return out;
}

function main() {
	const a = parseArgs(process.argv.slice(2));
	const n = Number(a.n || 10); const S = String(a.seed || '1');
	const readPool = names => names.split(',').flatMap(nm => fs.readFileSync(path.join(__dirname, '..', 'teams', `${nm}.jsonl`), 'utf8')
		.split('\n').filter(Boolean).map(l => JSON.parse(l)));
	const pool = readPool(a.pool || 'md_v1');
	const focus = a.focus ? readPool(a.focus) : null;   // --focus POOL: p1's team from POOL, p2's from --pool
	const legalOn = a.legal === '1' || a.legal === 'true';
	const snapOn = a.snap === undefined || a.snap === '1' || a.snap === 'true';
	const support = legalOn ? require(path.join(ORACLE, 'support')) : null;
	const choose = getPolicy(a.policy || 'random');
	const out = fs.createWriteStream(a.out);
	const old = a.replay ? fs.readFileSync(a.replay, 'utf8').split('\n').filter(Boolean).map(l => JSON.parse(l)) : null;
	const total = old ? old.length : n;
	for (let i = 0; i < total; i++) {
		const sd = old ? { psSeed: old[i].seed } : seeds.battleSeeds('arena-views-' + S, i);
		const trng = old ? null : new T.HarnessRNG(sd.teamSeed);
		let packed;
		if (old) {
			packed = old[i].teams;
		} else if (focus) {
			const t0 = focus[trng.int(focus.length)].packed;
			const rest = pool.filter(x => x.packed !== t0);
			packed = [t0, rest[trng.int(rest.length)].packed];
		} else {
			const i0 = trng.int(pool.length); let i1 = trng.int(pool.length - 1); if (i1 >= i0) i1++;
			packed = [pool[i0].packed, pool[i1].packed];
		}
		const teams = packed.map(p => Teams.unpack(p));
		for (const t of teams) for (const s of t) if (!s.gender) s.gender = 'M';   // never let PS draw a gender (genderless species ignore it)
		const { battle } = tr.newBattle({ seed: sd.psSeed });
		battle.setPlayer('p1', { name: 'p1', team: teams[0] });
		battle.setPlayer('p2', { name: 'p2', team: teams[1] });
		const rng = old ? null : new T.HarnessRNG(sd.policySeed);
		const decisions = [];
		let pos = 0;
		const take = () => { const l = battle.log.slice(pos).filter(x => !x.startsWith('|t:|')); pos = battle.log.length; return l; };
		let k = 0;
		while (!battle.ended && k < 1000) {
			const reqs = battle.sides.map(s => s.activeRequest);
			const log = take();
			const rec = { k, turn: battle.turn, phase: tr.phaseOf(reqs), requests: reqs.map(r => (r ? JSON.parse(JSON.stringify(r)) : null)),
				log, events: protocol.reduce(log, battle), choices: [null, null] };
			if (snapOn) rec.snap = tr.snapshotOf(battle);
			if (legalOn) rec.legal = [0, 1].map(s => support.legalForBattle(battle, s));
			for (const side of battle.sides) {
				const req = side.activeRequest;
				if (!req || req.wait || side.isChoiceDone()) continue;
				const c = old ? old[i].decisions[k].choices[side.n] : choose(req, rng, battle, side.id);
				if (!battle.choose(side.id, c)) throw new Error(`battle ${i} k=${k}: ${side.id} "${c}" rejected: ${side.choice.error}`);
				rec.choices[side.n] = c;
				if (battle.ended) break;
			}
			decisions.push(rec);
			k++;
		}
		const tail = take();
		out.write(JSON.stringify({ seed: sd.psSeed, teams: packed, team_sets: packed.map(p => tr.teamSets(p)).map((ts, s) =>
			ts.map((x, j) => ({ ...x, gender: teams[s][j].gender }))), winner: battle.winner || '', decisions,
			tail: { log: tail, events: protocol.reduce(tail, battle) } }) + '\n');
	}
	out.end();
	console.error(`gen_views: ${total} battles -> ${a.out}`);
}

main();
