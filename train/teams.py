"""Team sampling for training: a device-resident mix of meta / mutated / generated teams.

Sources (host-side, built once at start-up):
  meta       data/teams/real_sheets_md_v1.jsonl: 14,115 deduplicated Reg M-D Bo1 + Bo3 open team sheets scraped from PS replays,
             SPs filled from Smogon chaos spreads (see its .meta.json). Parsed from the PS packed format.
  generated  data/teams/bank_core.npz (= core_generated.jsonl, 2,000 random legal teams from tools/datagen) or any
             other TeamBank .npz / {packed, sets} .jsonl given by --gen_bank.
  mutated    a meta team with 1..`mut_ops` edits (uniform) applied inside jit at reset (mutate_team), drawn from what the species
             actually uses in the meta sheets (usage-weighted, so a mutated team stays a plausible M-D team):
               item edit   one mon's held item -> an item its species holds in the corpus (Item Clause kept; never a
                           Mega Stone / itemUser holder or a requiredItem species)
               move edit   one move slot -> a move its species runs in the corpus (legal, stage-supported, not known)
Teams whose species / item / ability / moves are not all supported by the engine stage are dropped (valid = False)
so the engine never sees unimplemented content. The mix weights pick a source per seat; within a source a team is
drawn with probability proportional to n_appearances ** usage_alpha (default 0.5: popular sheets more often, the long
tail still most of the mass). SP spreads are drawn from the bank's candidates exactly as vgcjax.env.teambank.sample_team_pair.

Not done yet (documented open items): no PS TeamValidator pass on mutated teams (the edits are legal by construction
for species / items / learnsets, but SP / nature / ability edits are not attempted); no ability or nature or SP
mutation; no species swap (would need validated replacements + Species Clause); no matchup-prioritised (PFSP over
team pairs) sampling or held-out team split; mirror matches are not excluded (rare with thousands of teams).
"""
from __future__ import annotations

import json
import pathlib
import re

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from vgcjax.battle.state import Team
from vgcjax.data import ids
from vgcjax.env import teambank as TB

ROOT = pathlib.Path(__file__).resolve().parent.parent
GENDER = {"M": 0, "F": 1, "N": 2, "": 2}
IDX = {name: {x: i for i, x in enumerate(getattr(ids, name))} for name in ("SPECIES", "MOVES", "ABILITIES", "ITEMS",
                                                                            "NATURES")}
SRC_META, SRC_GEN = 0, 1


def tid(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


@struct.dataclass
class MixBank:
    bank: TB.TeamBank          # all teams (meta first, then generated)
    source: jax.Array          # i32[N] SRC_META / SRC_GEN
    learn: jax.Array           # bool[n_species, n_moves] legal and stage-supported moves per species
    item_swappable: jax.Array  # bool[n_items]
    species_fixed_item: jax.Array  # bool[n_species] species that need their item (requiredItem)
    team_logit: jax.Array = None   # f32[N] within-source draw logits: usage_alpha * log(n_appearances) (meta), 0 else
    move_use: jax.Array = None     # f32[n_species, n_moves] move counts per species over the valid meta sheets
    item_use: jax.Array = None     # f32[n_species, n_items] held-item counts per species over the valid meta sheets


def parse_packed(packed):
    """PS packed team -> list of set dicts {species, item, ability, moves, nature, evs[6], gender} (ids toID'd)."""
    out = []
    for mon in packed.split("]"):
        f = mon.split("|")
        if len(f) < 8:
            continue
        evs = [int(x) if x else 0 for x in (f[6].split(",") if f[6] else [""] * 6)]
        out.append(dict(species=tid(f[1] or f[0]), item=tid(f[2]), ability=tid(f[3]),
                        moves=[tid(m) for m in f[4].split(",") if m], nature=tid(f[5]) or "serious",
                        evs=(evs + [0] * 6)[:6], gender=f[7] if f[7] in GENDER else ""))
    return out


def _sets_to_arrays(sets):
    """One team's 6 sets -> dict of numpy arrays, or None if an id is unknown to the dex."""
    try:
        sp = np.array([IDX["SPECIES"][x["species"]] for x in sets], np.int16)
        it = np.array([IDX["ITEMS"][x["item"]] if x["item"] else 0 for x in sets], np.int16)
        ab = np.array([IDX["ABILITIES"][x["ability"]] for x in sets], np.int16)
        na = np.array([IDX["NATURES"][x["nature"]] for x in sets], np.int8)
        mv = np.zeros((6, 4), np.int16)
        for i, x in enumerate(sets):
            for j, m in enumerate(x["moves"][:4]):
                mv[i, j] = IDX["MOVES"][m]
    except KeyError:
        return None
    ge = np.array([GENDER.get(x.get("gender", ""), 2) for x in sets], np.int8)
    spt = np.array([x["evs"] for x in sets], np.int8)
    return dict(species=sp, item=it, ability=ab, nature=na, gender=ge, moves=mv, sp=spt)


def bank_from_rows(rows):
    """rows: list of 6-set lists -> TeamBank (one exact SP candidate per mon); unparseable teams are invalid."""
    arrs = [_sets_to_arrays(s) if len(s) == 6 else None for s in rows]
    n = len(arrs)
    blank = dict(species=np.zeros(6, np.int16), item=np.zeros(6, np.int16), ability=np.zeros(6, np.int16),
                 nature=np.zeros(6, np.int8), gender=np.zeros(6, np.int8), moves=np.zeros((6, 4), np.int16),
                 sp=np.zeros((6, 6), np.int8))
    g = lambda k: np.stack([(a or blank)[k] for a in arrs])  # noqa: E731
    sp_cand = np.zeros((n, 6, TB.K_SP, 6), np.int8)
    sp_cand[:, :, 0] = g("sp")
    logit = np.full((n, 6, TB.K_SP), -np.inf, np.float32)
    logit[:, :, 0] = 0.0
    return TB.TeamBank(species=g("species"), item=g("item"), ability=g("ability"), nature=g("nature"),
                       gender=g("gender"), moves=g("moves"), sp_cand=sp_cand, sp_logit=logit,
                       valid=np.array([a is not None for a in arrs], bool))


def load_rows_jsonl(path):
    out = []
    for line in pathlib.Path(path).read_text().splitlines():
        if not line:
            continue
        r = json.loads(line)
        out.append(r["sets"] if "sets" in r else parse_packed(r["packed"]))
    return out


def load_appearances(path):
    """Per-row n_appearances of a .jsonl sheet corpus (1 when absent; all 1 for .npz banks)."""
    path = pathlib.Path(path)
    if path.suffix == ".npz":
        return None
    return np.array([max(1, int(json.loads(ln).get("n_appearances", 1)))
                     for ln in path.read_text().splitlines() if ln], np.float32)


def load_bank(path):
    path = pathlib.Path(path)
    if path.suffix == ".npz":
        return jax.tree_util.tree_map(np.asarray, TB.load(path))
    return bank_from_rows(load_rows_jsonl(path))


def stage_support(stage):
    with np.load(ROOT / "vgcjax" / "data" / "tables.npz") as z:
        return {k: z[f"supported_{stage}_{k}"].astype(bool) for k in ("species", "item", "ability", "move")}


def supported_mask(bank, sup):
    """bool[N]: every species / item / ability / move of the team is supported by the stage."""
    m = np.asarray
    ok = sup["species"][m(bank.species)].all(1)
    it = m(bank.item)
    ok &= (sup["item"][it] | (it == 0)).all(1)
    ok &= sup["ability"][m(bank.ability)].all(1)
    mv = m(bank.moves)
    ok &= (sup["move"][mv] | (mv == 0)).all((1, 2))
    return ok


def legality_tables(sup):
    """(learn bool[S,M], item_swappable bool[I], species_fixed_item bool[S]) from the format's legal pool."""
    lp = json.loads((ROOT / "data" / "export" / "legal_pool.json").read_text())
    nS, nM, nI = len(ids.SPECIES), len(ids.MOVES), len(ids.ITEMS)
    learn = np.zeros((nS, nM), bool)
    fixed = np.zeros(nS, bool)
    for name, d in lp["species"].items():
        s = IDX["SPECIES"].get(name)
        if s is None:
            continue
        for mv in d.get("learnable", []):
            j = IDX["MOVES"].get(mv)
            if j is not None:
                learn[s, j] = True
        if d.get("requiredItem") not in (None, "None", ""):
            fixed[s] = True
    learn &= sup["move"][None, :]
    learn[:, 0] = False
    swap = np.zeros(nI, bool)
    for name, d in lp["items"].items():
        i = IDX["ITEMS"].get(name)
        if i is not None and not d.get("isMegaStone") and not d.get("itemUser"):
            swap[i] = True
    swap &= sup["item"]
    swap[0] = True          # no item is fine to swap
    return learn, swap, fixed


def build_mix(stage, meta_path, gen_path, max_meta=0, max_gen=0, verbose=True, usage_alpha=0.5) -> MixBank:
    """usage_alpha: within a source a team is drawn with probability proportional to n_appearances ** usage_alpha
    (its count in the replay corpus; 0 = uniform, 1 = proportional; teams without a count weigh 1)."""
    sup = stage_support(stage)
    parts, srcs, stats, logits = [], [], {}, []
    for src, path, cap in ((SRC_META, meta_path, max_meta), (SRC_GEN, gen_path, max_gen)):
        if not path:
            continue
        b = load_bank(path)
        if cap:
            b = jax.tree_util.tree_map(lambda x: x[:cap], b)
        v = np.asarray(b.valid) & supported_mask(b, sup)
        b = b.replace(valid=v)
        stats[src] = (len(v), int(v.sum()))
        app = load_appearances(path)
        app = np.ones(len(v), np.float32) if app is None or len(app) != len(v) else app[:len(v)]
        logits.append(usage_alpha * np.log(app))
        parts.append(b)
        srcs.append(np.full(len(v), src, np.int32))
    assert parts, "no team source given"
    bank = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *parts)
    learn, swap, fixed = legality_tables(sup)
    move_use, item_use = usage_tables(bank, np.concatenate(srcs), learn, swap)
    if verbose:
        for src, (n, nv) in stats.items():
            print(f"teams: {['meta', 'generated'][src]}: {nv} / {n} supported by stage {stage}")
    return MixBank(bank=jax.tree_util.tree_map(jnp.asarray, bank), source=jnp.asarray(np.concatenate(srcs)),
                   learn=jnp.asarray(learn), item_swappable=jnp.asarray(swap), species_fixed_item=jnp.asarray(fixed),
                   team_logit=jnp.asarray(np.concatenate(logits).astype(np.float32)), move_use=jnp.asarray(move_use), item_use=jnp.asarray(item_use))


def usage_tables(bank, source, learn, swap):
    """Per-species move / held-item counts over the valid meta sheets (the mutation's proposal distributions):
    f32[S, M] and f32[S, I], restricted to legal, stage-supported moves and to swappable items (no Mega Stones /
    itemUser items; 'no item' excluded)."""
    nS, nM, nI = len(ids.SPECIES), len(ids.MOVES), len(ids.ITEMS)
    sel = np.asarray(bank.valid) & (source == SRC_META)
    sp = np.asarray(bank.species)[sel].reshape(-1).astype(np.int64)
    it = np.asarray(bank.item)[sel].reshape(-1).astype(np.int64)
    mv = np.asarray(bank.moves)[sel].reshape(-1, 4).astype(np.int64)
    move_use = np.zeros((nS, nM), np.float32)
    np.add.at(move_use, (np.repeat(sp, 4), mv.reshape(-1)), 1.0)
    item_use = np.zeros((nS, nI), np.float32)
    np.add.at(item_use, (sp, it), 1.0)
    move_use[:, 0] = 0.0
    move_use *= learn
    item_use[:, 0] = 0.0
    item_use *= swap[None, :]
    return move_use, item_use


def mutate_team(key, t: dict, mix: MixBank, n_ops: int, min_ops: int | None = None):
    """Apply a uniform 1..n_ops (min_ops..n_ops when given) number of edits to one team (dict of [6,...] arrays), each an item edit or a move edit (50/50) on a random
    mon, drawn from what that species actually uses in the meta sheets (MixBank.move_use / item_use), so a mutated
    team stays a plausible M-D team:
      move edit  one move slot -> a move the species runs in the corpus, weighted by its count, not already known
      item edit  the held item -> an item the species holds in the corpus, weighted by its count, not held by a
                 teammate (Item Clause) and not the current one; never on a Mega Stone / itemUser item holder or a
                 species with a requiredItem
    An edit with no candidate is skipped. Pure / jittable."""
    lo = 1 if min_ops is None else min_ops
    n_do = jax.random.randint(jax.random.fold_in(key, 1 << 20), (), lo, n_ops + 1)
    for op in range(n_ops):
        live = op < n_do
        k = jax.random.fold_in(key, op)
        k_kind, k_i, k_m, k_new_m, k_new_i = jax.random.split(k, 5)
        i = jax.random.randint(k_i, (), 0, 6)
        sp = t["species"][i]
        # move edit
        moves = t["moves"]
        m = jax.random.randint(k_m, (), 0, 4)
        mw = mix.move_use[sp]
        known = jnp.any(jnp.arange(mw.shape[0])[:, None] == moves[i][None, :], axis=1)
        mw = jnp.where(known, 0.0, mw)
        has_m = (jnp.sum(mw) > 0) & (moves[i, m] > 0)
        new_mv = jax.random.categorical(k_new_m, jnp.log(jnp.maximum(mw, 1e-30))
                                        + jnp.where(mw > 0, 0.0, -jnp.inf)).astype(moves.dtype)
        new_moves = moves.at[i, m].set(jnp.where(has_m, new_mv, moves[i, m]))
        # item edit
        item = t["item"]
        iw = mix.item_use[sp]
        held = jnp.any(jnp.arange(iw.shape[0])[:, None] == item[None, :], axis=1)   # incl. its own current item
        iw = jnp.where(held, 0.0, iw)
        can_i = (jnp.sum(iw) > 0) & mix.item_swappable[item[i]] & ~mix.species_fixed_item[sp]
        new_it = jax.random.categorical(k_new_i, jnp.log(jnp.maximum(iw, 1e-30))
                                        + jnp.where(iw > 0, 0.0, -jnp.inf)).astype(item.dtype)
        new_item = item.at[i].set(jnp.where(can_i, new_it, item[i]))
        do_item = jax.random.bernoulli(k_kind)
        t = dict(t, item=jnp.where(live & do_item, new_item, item), moves=jnp.where(live & ~do_item, new_moves, moves))
    return t


def sample_pair(key, mix: MixBank, weights=(0.95, 0.05, 0.0), mut_ops=3):
    """(Team [2,...], ids i32[2], kind i32[2]) for a reset. weights = (meta, mutated, generated); kind 0/1/2."""
    b = mix.bank
    w = jnp.log(jnp.asarray(weights, jnp.float32) + 1e-30)
    has_meta = jnp.any(b.valid & (mix.source == SRC_META))
    has_gen = jnp.any(b.valid & (mix.source == SRC_GEN))
    w = jnp.where(jnp.array([has_meta, has_meta, has_gen]), w, -jnp.inf)
    out, idx, kinds = [], [], []
    for s in range(2):
        k_kind, k_team, k_sp, k_mut = jax.random.split(jax.random.fold_in(key, s), 4)
        kind = jax.random.categorical(k_kind, w)
        src = jnp.where(kind == 2, SRC_GEN, SRC_META)
        tl = 0.0 if mix.team_logit is None else mix.team_logit
        a = jax.random.categorical(k_team, jnp.where(b.valid & (mix.source == src), tl, -jnp.inf))
        spk = jax.random.categorical(k_sp, b.sp_logit[a], axis=-1)                    # [6]
        sp = jnp.take_along_axis(b.sp_cand[a], spk[:, None, None], axis=1)[:, 0]     # [6,6]
        t = dict(species=b.species[a], item=b.item[a], ability=b.ability[a], nature=b.nature[a],
                 gender=b.gender[a], moves=b.moves[a], sp=sp)
        if mut_ops > 0:
            tm = mutate_team(k_mut, t, mix, mut_ops)
            t = jax.tree_util.tree_map(lambda x, y: jnp.where(kind == 1, x, y), tm, t)
        out.append(t)
        idx.append(a)
        kinds.append(kind)
    team = Team(**{k: jnp.stack([out[0][k], out[1][k]]) for k in out[0]})
    return team, jnp.stack(idx).astype(jnp.int32), jnp.stack(kinds).astype(jnp.int32)
