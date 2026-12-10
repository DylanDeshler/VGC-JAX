#!/usr/bin/env node
// Validate teams for a format and convert them, for `python -m arena play` (arena/play.py).
// Usage: PS_ROOT=../ps-server node arena/tools/team_tool.js --format <id> < teams.jsonl
// stdin: one JSON object per line, {"team": <packed team or Showdown export text>}.
// stdout: one JSON object per input line, in order:
//   {"ok": bool, "problems": [...], "packed": <packed>, "export": <export text>}
// Uses PS's own Teams.import / Teams.pack / Teams.export and TeamValidator (the pinned server's sim).
'use strict';
const fs = require('fs');
const {parseArgs, loadSim} = require('../../tools/datagen/common');

const args = parseArgs(process.argv.slice(2), ['format']);
const {Dex, Teams, TeamValidator} = loadSim();
const format = Dex.formats.get(args.format);
if (!format.exists) throw new Error(`unknown format ${args.format}`);
const validator = TeamValidator.get(format);

const out = [];
for (const line of fs.readFileSync(0, 'utf8').split('\n')) {
	if (!line.trim()) continue;
	const text = JSON.parse(line).team || '';
	let team = null;
	try {
		team = Teams.import(text);
	} catch (e) {
		team = null;
	}
	if (!team || !team.length) {
		out.push(JSON.stringify({ok: false, problems: ['could not read the team'], packed: '', export: ''}));
		continue;
	}
	const problems = validator.validateTeam(team);
	out.push(JSON.stringify({ok: !problems, problems: problems || [], packed: Teams.pack(team),
		export: Teams.export(team)}));
}
process.stdout.write(out.join('\n') + (out.length ? '\n' : ''));
