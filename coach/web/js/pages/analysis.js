// Analysis: summary tiles, win-chance chart (one series, key moments labelled), decision list, and per decision the
// board as you saw it, the policy's top joint actions / per-slot marginals with your choice, and the Bo1 belief.
import { api } from '../api.js';
import { esc } from '/shared/js/ui.js';
import { sideHTML, fieldHTML, bars, spName, moveName, itemName, abilName, logLineHTML } from '/shared/js/battle_ui.js';

let A = null; let B = null; let sel = 0;

export async function render(main, r) {
  B = await api(`/api/battle?id=${r.id}`);
  A = null;
  if (B.analysed) { try { A = await api(`/api/analysis?id=${r.id}`); } catch (_) { A = null; } }
  if (A && A.id !== r.id) A = null;
  sel = 0;
  draw(main, r.id);
}

const pct = (x, d = 0) => (x == null ? '–' : `${(100 * x).toFixed(d)}%`);

function draw(main, id) {
  const t = B.transcript;
  const head = `<h1>${esc(t.title || t.id)} <span class="small muted">analysis</span>
      <button class="primary" id="run">${A ? 'Re-analyse' : 'Analyse'}</button><span id="msg" class="small muted"></span></h1>`;
  if (!A) {
    main.innerHTML = `${head}<div class="card pad small muted">Not analysed yet. Analysis runs the policy at each of your ${B.decisions.length} decisions in one batch (the first run in a server session compiles, about 30 s).</div>`;
    hookRun(main, id); return;
  }
  const s = A.summary; const tm = A.timings;
  main.innerHTML = `${head}
    <div class="tiles">
      ${tile('agreement', s.agreement == null ? '–' : pct(s.agreement), `top-1 match on ${s.n_known_choice} known choices`)}
      ${tile('mean p(your choice)', s.mean_p_chosen == null ? '–' : pct(s.mean_p_chosen, 1), 'policy probability of what you did')}
      ${tile('win chance', `${pct(s.win_start)} -> ${pct(s.win_end)}`, 'value head, first -> last decision')}
      ${tile('decisions', String(s.n_decisions), `${tm.n_policy} recomputed in ${tm.total}s`)}
    </div>
    <div class="card pad" style="position:relative"><b>Win chance by decision</b> <span class="small muted">labels mark the biggest drops; click a point</span>
      <div id="chart"></div><div class="wintip" id="tip"></div></div>
    <div class="card pad small"><b>Key moments</b> ${s.key_moments.length ? `<ol>${s.key_moments.map((k) => `<li><a href="#" data-key="${esc(k.key)}">${esc(k.key)}</a>: win chance ${k.delta > 0 ? '+' : ''}${(50 * k.delta).toFixed(1)} pts after
        you chose <b>${esc(k.chosen || 'unknown')}</b>${k.rank ? ` (policy rank ${k.rank})` : ''}; policy's top: ${esc(k.best || '-')}</li>`).join('')}</ol>` : '<span class="muted">no drops</span>'}</div>
    <div class="two" style="margin-top:10px"><div class="card pad"><b>Decisions</b><div class="declist" id="decs"></div></div><div class="col" id="detail"></div></div>
    <p class="small muted">${esc(A.agent?.player || A.ckpt)} · belief ${esc(A.agent?.belief || '')} · build ${tm.build}s · belief ${tm.belief}s · policy ${tm.policy}s</p>`;
  hookRun(main, id);
  main.querySelectorAll('[data-key]').forEach((a) => a.addEventListener('click', (e) => { e.preventDefault(); select(main, A.decisions.findIndex((d) => d.key === a.dataset.key)); }));
  drawChart(main);
  drawList(main);
  select(main, sel);
}

function tile(k, v, sub) { return `<div class="card tile"><div class="k">${esc(k)}</div><div class="v">${esc(v)}</div><div class="s">${esc(sub)}</div></div>`; }

function hookRun(main, id) {
  main.querySelector('#run').addEventListener('click', async (e) => {
    e.target.disabled = true; const msg = main.querySelector('#msg'); msg.textContent = ' analysing ...';
    const t0 = performance.now();
    try { A = await api('/api/analyse', { id }); B = await api(`/api/battle?id=${id}`); draw(main, id); main.querySelector('#msg').textContent = ` done in ${((performance.now() - t0) / 1000).toFixed(1)}s`; }
    catch (err) { msg.className = 'small err'; msg.textContent = ` ${err.message}`; e.target.disabled = false; }
  });
}

function drawChart(main) {
  const D = A.decisions; const n = D.length;
  const box = main.querySelector('#chart');
  const W = Math.max(320, box.clientWidth || 900), H = 160, L = 34, R = 10, Tp = 14, Bt = 20;
  const x = (i) => L + (n <= 1 ? 0 : (i * (W - L - R)) / (n - 1));
  const y = (w) => Tp + (1 - w) * (H - Tp - Bt);
  const km = new Map(A.summary.key_moments.map((k, i) => [k.key, i + 1]));
  const grid = [0, 0.5, 1].map((g) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(g)}" y2="${y(g)}"/><text x="${L - 4}" y="${y(g) + 3}" text-anchor="end">${g * 100}%</text>`).join('');
  let lastTurn = -1; const ticks = [];
  D.forEach((d, i) => { if (d.turn !== lastTurn && d.turn % Math.max(1, Math.ceil(D[n - 1].turn / 12)) === 0) ticks.push(`<text x="${x(i)}" y="${H - 4}" text-anchor="middle">T${d.turn}</text>`); lastTurn = d.turn; });
  const path = D.map((d, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(d.win).toFixed(1)}`).join('');
  const pts = D.map((d, i) => `<circle class="pt ${i === sel ? 'sel' : ''}" data-i="${i}" cx="${x(i)}" cy="${y(d.win)}" r="4"/>`).join('');
  const hits = D.map((d, i) => `<rect data-i="${i}" x="${x(i) - Math.max(4, (W - L - R) / (2 * Math.max(1, n - 1)))}" y="${Tp}" width="${Math.max(8, (W - L - R) / Math.max(1, n - 1))}" height="${H - Tp - Bt}" fill="transparent"/>`).join('');
  const labels = D.map((d, i) => (km.has(d.key) ? `<text class="km" x="${x(i)}" y="${Math.max(10, y(d.win) - 8)}" text-anchor="middle">${km.get(d.key)}</text>` : '')).join('');
  box.innerHTML = `<svg class="winchart" viewBox="0 0 ${W} ${H}" role="img" aria-label="win chance by decision">${grid}${ticks.join('')}<path class="line" d="${path}"/>${pts}${labels}${hits}</svg>`;
  const tip = main.querySelector('#tip');
  box.querySelectorAll('[data-i]').forEach((el) => {
    el.addEventListener('mousemove', (e) => {
      const d = D[+el.dataset.i];
      tip.innerHTML = `<b>${esc(d.key)}</b> win ${pct(d.win)}${d.delta != null ? ` · next ${d.delta > 0 ? '+' : ''}${(50 * d.delta).toFixed(1)} pts` : ''}<br>${d.chosen ? `you: ${esc(d.chosen.label)} (rank ${d.chosen.rank}, ${pct(d.chosen.p, 1)})` : 'your choice unknown'}`;
      const r = box.parentElement.getBoundingClientRect();
      tip.style.display = 'block'; tip.style.left = `${Math.min(e.clientX - r.left + 12, r.width - 260)}px`; tip.style.top = `${e.clientY - r.top + 12}px`;
    });
    el.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
    el.addEventListener('click', () => select(main, +el.dataset.i));
  });
}

function drawList(main) {
  main.querySelector('#decs').innerHTML = A.decisions.map((d, i) => `<button data-i="${i}" class="${i === sel ? 'on' : ''}"><span>${esc(d.key)} <span class="muted">${d.chosen ? esc(d.chosen.label) : 'unknown choice'}</span></span>
    <span class="r">${d.chosen ? `#${d.chosen.rank} · ${pct(d.chosen.p)}` : ''} · ${pct(d.win)}</span></button>`).join('');
  main.querySelectorAll('#decs button').forEach((b) => b.addEventListener('click', () => select(main, +b.dataset.i)));
}

function select(main, i) {
  if (i < 0 || i >= A.decisions.length) return;
  sel = i;
  main.querySelectorAll('#decs button').forEach((b) => b.classList.toggle('on', +b.dataset.i === i));
  main.querySelectorAll('.winchart .pt').forEach((c) => c.classList.toggle('sel', +c.dataset.i === i));
  const d = A.decisions[i];
  const v = d.view; const me = v.p; const opp = 1 - me;
  const board = `${sideHTML(v, opp, false, false, 'opponent')}${fieldHTML(v.field)}${sideHTML(v, me, true, false, 'you')}`;
  const chosen = d.chosen ? { a: d.chosen.a, b: d.chosen.b } : null;
  const top = d.phase === 'preview'
    ? bars(d.top, d.chosen ? d.chosen.a : null, 'a')
    : bars(d.top, chosen, 'joint');
  const slots = d.phase === 'preview' ? '' : `<div class="two" style="grid-template-columns:1fr 1fr"><div><div class="small muted">slot a</div>${bars(d.slot_a, chosen ? chosen.a : null, 'a')}</div>
    <div><div class="small muted">slot b</div>${bars(d.slot_b, chosen ? chosen.b : null, 'a')}</div></div>`;
  const you = d.chosen ? `you chose <b>${esc(d.chosen.label)}</b>: policy rank <b>${d.chosen.rank}</b> of ${d.n_legal}, p = ${pct(d.chosen.p, 1)}`
    : `your choice is unknown here (${esc(JSON.stringify(d.choice || ''))}); fix it in the Transcript tab`;
  main.querySelector('#detail').innerHTML = `<div class="card pad"><b>${esc(d.key)}</b> <span class="small muted">${d.phase} · win chance ${pct(d.win)}${d.value_after != null ? ` -> ${pct(Math.min(1, Math.max(0, (d.value_after + 1) / 2)))}` : ''}</span>
      <div class="small" style="margin:4px 0">${you}</div>${board}</div>
    <div class="card pad"><b>Policy: top joint actions</b>${top}${slots}</div>
    ${beliefHTML(d)}
    <div class="card pad"><details><summary class="small">log up to this decision</summary><div class="logbox">${logUpTo(d)}</div></details></div>`;
}

function beliefHTML(d) {
  if (!d.belief || !d.belief.length) return '';
  return `<div class="card pad"><b>Bo1 belief: opponent sets</b> <span class="small muted">top skeletons per team-preview slot</span>
    ${d.belief.filter((b) => b.species).map((b) => `<div class="belief-slot small"><b>${esc(spName(b.species))}</b>${b.off_prior ? ' <span class="warn">(off prior)</span>' : ''}
      ${b.top.length ? `<ol>${b.top.map((k) => `<li>${pct(k.p)}: ${esc(itemName(k.item))} · ${esc(abilName(k.ability))}${k.nature ? ` · ${esc(k.nature)}` : ''} · ${k.moves.map((m) => esc(moveName(m))).join(', ')}</li>`).join('')}</ol>` : '<span class="muted"> no prior</span>'}
    </div>`).join('')}</div>`;
}

function logUpTo(d) {
  const dec = B.decisions.find((x) => x.key === d.key);
  const L = B.transcript.lines.slice(0, dec ? dec.cut : 0);
  const from = Math.max(0, L.map((x, j) => (x.startsWith('|turn|') ? j : -1)).filter((j) => j >= 0).slice(-2)[0] ?? 0);
  return L.slice(from).map((ln) => (ln.startsWith('|turn|') ? `<div class="turnhead">Turn ${esc(ln.split('|')[2])}</div>` : (logLineHTML(ln) ? `<div class="logline">${logLineHTML(ln)}</div>` : ''))).join('');
}
