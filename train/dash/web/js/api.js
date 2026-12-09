// JSON API client + the per-run incremental log cache (tails train_log.jsonl by byte offset).

export async function getJSON(path) {
  const r = await fetch(path, { cache: 'no-store' });
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg += ': ' + (await r.json()).error; } catch (_) { /* not JSON */ }
    throw new Error(`${path} -> ${msg}`);
  }
  return r.json();
}

const q = (id) => encodeURIComponent(id);

// One run's data: log records (raw, in file order, each with _seg), session segments, meta, Elo fit.
export class RunData {
  constructor(id) {
    this.id = id;
    this.records = [];
    this.segments = [];
    this.offset = 0;
    this.meta = null;
    this.elo = null;
    this._kept = null;
    this.diags = [];          // per-eval summaries (loaders.summarize_diag), ascending update
    this.evalTable = [];      // per (update, opponent) eval results with Wilson CIs
    this._diagSig = null;
    this._diagFull = new Map();
  }

  // Full diagnostics/diag_<u>.json (species usage, lead pairs), cached per update.
  async diag(u) {
    if (!this._diagFull.has(u)) this._diagFull.set(u, await getJSON(`/api/diag?run=${q(this.id)}&update=${u}`));
    return this._diagFull.get(u);
  }

  async refresh() {
    const [log, meta, elo] = await Promise.all([
      getJSON(`/api/log?run=${q(this.id)}&offset=${this.offset}`),
      getJSON(`/api/run?run=${q(this.id)}`),
      getJSON(`/api/elo?run=${q(this.id)}`),
    ]);
    if (log.reset) this.records = [];
    const sig = JSON.stringify([meta.status?.status, meta.alerts?.map((a) => a.id + a.level), elo.games?.n_records]);
    const grew = log.reset || log.records.length > 0 || sig !== this._sig;
    this._sig = sig;
    for (const r of log.records) this.records.push(r);
    this.offset = log.next_offset;
    this.segments = log.segments;
    this.meta = meta;
    this.elo = elo;
    if (log.reset || log.records.length) this._kept = null;
    // diag summaries: re-fetched when the set of diag files or the eval lines change
    const dsig = JSON.stringify([meta.diagnostics, this.records.length && this.evals().length]);
    if (dsig !== this._diagSig) {
      const d = await getJSON(`/api/diags?run=${q(this.id)}`);
      this.diags = d.diags || [];
      this.evalTable = d.evals || [];
      this._diagSig = dsig;
      this._diagFull.clear();
      return true;
    }
    return grew;
  }

  // Records surviving resume overlap: a line of segment s is kept iff its update < segments[s].cutoff
  // (the server computes cutoffs: later sessions win on overlapping updates).
  kept() {
    if (!this._kept) {
      const cut = this.segments.map((s) => (s.cutoff == null ? Infinity : s.cutoff));
      this._kept = this.records.filter((r) => !(r.update >= (cut[r._seg] ?? Infinity)));
      this._metrics = this._kept.filter((r) => 'pg_loss' in r);
      this._evals = this._kept.filter((r) => Object.keys(r).some((k) => k.startsWith('eval/')));
    }
    return this._kept;
  }
  metrics() { this.kept(); return this._metrics; }
  evals() { this.kept(); return this._evals; }

  // Superseded records (dropped by dedupe), for display as faint markers if wanted.
  dropped() {
    const keep = new Set(this.kept());
    return this.records.filter((r) => !keep.has(r));
  }
}

const cache = new Map();
export function runData(id) {
  if (!cache.has(id)) cache.set(id, new RunData(id));
  return cache.get(id);
}
