"""Team sampling for training: a device-resident mix of meta / mutated / generated teams.

Sources (host-side, built once at start-up):
  meta       data/teams/real_sheets_md_v1.jsonl: 14,115 deduplicated Reg M-D Bo1 + Bo3 open team sheets scraped from PS replays,
             SPs filled from Smogon chaos spreads (see its .meta.json). Parsed from the PS packed format.
  generated  data/teams/bank_core.npz (= core_generated.jsonl, 2,000 random legal teams from tools/datagen) or any
             other TeamBank .npz / {packed, sets} .jsonl given by --gen_bank.
  mutated    a meta team with `mut_ops` random edits applied inside jit at reset (mutate_team):
               item swap   two mons exchange items (keeps Item Clause); never moves a Mega Stone or an item with an
                           itemUser restriction, never takes the item off a species with a requiredItem
               move swap   one move slot replaced by a uniformly drawn move from the species' format learnset
                           (data/export/legal_pool.json 'learnable') that the engine stage supports and the mon does
                           not already know; skipped when there is none
Teams whose species / item / ability / moves are not all supported by the engine stage are dropped (valid = False)
so the engine never sees unimplemented content. The mix weights pick a source per seat; within a source teams are
uniform. SP spreads are drawn from the bank's candidates exactly as vgcjax.env.teambank.sample_team_pair.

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


def build_mix(stage, meta_path, gen_path, max_meta=0, max_gen=0, verbose=True) -> MixBank:
    sup = stage_support(stage)
    parts, srcs, stats = [], [], {}
    for src, path, cap in ((SRC_META, meta_path, max_meta), (SRC_GEN, gen_path, max_gen)):
        if not path:
            continue
        b = load_bank(path)
        if cap:
            b = jax.tree_util.tree_map(lambda x: x[:cap], b)
        v = np.asarray(b.valid) & supported_mask(b, sup)
        b = b.replace(valid=v)
        stats[src] = (len(v), int(v.sum()))
        parts.append(b)
        srcs.append(np.full(len(v), src, np.int32))
    assert parts, "no team source given"
    bank = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *parts)
    learn, swap, fixed = legality_tables(sup)
    if verbose:
        for src, (n, nv) in stats.items():
            print(f"teams: {['meta', 'generated'][src]}: {nv} / {n} supported by stage {stage}")
    return MixBank(bank=jax.tree_util.tree_map(jnp.asarray, bank), source=jnp.asarray(np.concatenate(srcs)),
                   learn=jnp.asarray(learn), item_swappable=jnp.asarray(swap), species_fixed_item=jnp.asarray(fixed))


def mutate_team(key, t: dict, mix: MixBank, n_ops: int):
    """Apply n_ops random edits (item swap or move swap, 50/50) to one team (dict of [6,...] arrays). Pure / jittable."""
    for op in range(n_ops):
        k = jax.random.fold_in(key, op)
        k_kind, k_i, k_j, k_m, k_new = jax.random.split(k, 5)
        i = jax.random.randint(k_i, (), 0, 6)
        j = (i + jax.random.randint(k_j, (), 1, 6)) % 6
        item = t["item"]
        can_item = (mix.item_swappable[item[i]] & mix.item_swappable[item[j]]
                    & ~mix.species_fixed_item[t["species"][i]] & ~mix.species_fixed_item[t["species"][j]])
        new_item = item.at[i].set(item[j]).at[j].set(item[i])
        m = jax.random.randint(k_m, (), 0, 4)
        moves = t["moves"]
        cand = mix.learn[t["species"][i]]
        cand = cand & ~jnp.any(jnp.arange(cand.shape[0])[:, None] == moves[i][None, :], axis=1)
        has = jnp.any(cand) & (moves[i, m] > 0)
        new_mv = jax.random.categorical(k_new, jnp.where(cand, 0.0, -jnp.inf)).astype(moves.dtype)
        new_moves = moves.at[i, m].set(jnp.where(has, new_mv, moves[i, m]))
        do_item = jax.random.bernoulli(k_kind)
        t = dict(t, item=jnp.where(do_item & can_item, new_item, item),
                 moves=jnp.where(~do_item, new_moves, moves))
    return t


def sample_pair(key, mix: MixBank, weights=(0.5, 0.25, 0.25), mut_ops=2):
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
        a = jax.random.categorical(k_team, jnp.where(b.valid & (mix.source == src), 0.0, -jnp.inf))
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
