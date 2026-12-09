'use strict';
// Round-trip helper for tests/unit/test_protocol_out.py: reads {cases: [{names: [[name of brought b]] x 2, lines}]} on
// stdin and prints [records] per case, reduced by oracle/lib/protocol.js (the PS -> PublicEvents reducer) against a
// minimal battle: sides[s].pokemon = brought mons by name, __ident.ref(p) = side*4 + brought index.
const path = require('path');
const { reduce } = require(path.join(__dirname, '..', '..', '..', 'oracle', 'lib', 'protocol.js'));
let buf = '';
process.stdin.on('data', d => { buf += d; });
process.stdin.on('end', () => {
	const { cases } = JSON.parse(buf);
	const out = cases.map(({ names, lines }) => {
		const battle = {
			sides: names.map((list, s) => ({ pokemon: list.map((name, b) => ({ name, s, b })).filter(p => p.name) })),
			__ident: { ref: p => p.s * 4 + p.b },
		};
		try { return reduce(lines, battle); } catch (e) { return { error: String(e.message || e) }; }
	});
	process.stdout.write(JSON.stringify(out));
});
