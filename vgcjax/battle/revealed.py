"""Bo1 (closed team sheet) public reveals: fold each step's PublicEvents into State.events.rev (a packed
state.Revealed; `revealed(st)` unpacks it).

A Bo1 player sees the opponent's six species (and genders) at team preview; items, abilities and moves become known
only through protocol lines. `update` runs at the end of every engine step when EngineConfig.closed_sheets is set
(battle/step.py) and reads only the PublicEvents ring (refs as the protocol shows them: Illusion aliases included),
so it never consults hidden state except the public brought index -> sheet index map of a mon that has appeared.
It is bounded statically: one fori_loop over the NE ring slots, at most one item, two abilities and one move per
record (overflow flag when records were lost to the ring before folding, or a fifth distinct move was seen).

Record -> reveal (PS protocol line; vgcjax/battle/events.py encodings):
  item     ENDITEM X item                         (X held it: consumed, knocked off, given away by Trick ...)
           ITEM X item (v1 = 0: Air Balloon; v1 = Frisk: '[from] ability: Frisk' '[of] Y')
           MEGA X stone                           (the mega stone)
           ACTIVATE X 'item: I'                   (Quick Claw, Leppa Berry ...)
           DAMAGE / HEAL X '[from] item: I'       (Life Orb, Leftovers, ...; not Rocky Helmet / Jaboca / Rowap,
                                                   whose holder is the hidden [of])
           STATUS X s '[from] item: I'            (Flame / Toxic Orb)
  ability  ABILITY X ability                      (not for a species that can have Trace: Trace's '-ability' shows
                                                   the copied ability and the engine keeps no '[from]')
           ACTIVATE X 'ability: A'; BLOCK X 'ability: A' '[of] Y' (Y holds it when present)
           IMMUNE X '[from] ability: A' (Levitate flag / v1); FAIL X 'unboost' '[from] ability: A'
           DAMAGE / HEAL X '[from] ability: A'    (not Rough Skin / Iron Barbs / Aftermath / Innards Out / Liquid
                                                   Ooze / Bad Dreams / Hospitality: the holder is the [of])
           ITEM X item '[from] ability: Frisk' '[of] Y' -> Y has Frisk
           an ability must be one the sheet species can have (dex.species_abilities), else it is ignored
  move     MOVE X move, except Struggle, a move right after X's own previous MOVE line of the turn (a called move:
           Metronome, Sleep Talk, Copycat ...) and a reflection (same move back at the previous user: Magic Bounce /
           Magic Coat; status moves only)
Taints (later reveals of that kind are ignored for the sheet slot: what is shown is no longer the sheet's):
  item     ITEM with any other [from] (Trick / Switcheroo v1 = -1, Pickpocket / Magician steals)
  ability  MEGA; TRANSFORM; MOVE Skill Swap / Entrainment / Worry Seed / Simple Beam / Role Play / Doodle (user and
           printed target); ACTIVATE Mummy / Wandering Spirit / Lingering Aroma (the previous MOVE's user)
  moves    TRANSFORM
Only the first reveal of an item / ability is kept; `taint` bit 8 tracks a public item loss (ENDITEM) for display.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from vgcjax.battle import events as EV
from vgcjax.battle import state as S
from vgcjax.data import ids

I8, I16, I32 = jnp.int8, jnp.int16, jnp.int32
T_ITEM, T_ABILITY, T_MOVES, T_GONE = 1, 2, 4, 8
NEVER = -30000                                            # matches no record field


def _opt(table, name):
    return table.index(name) if name in table else -1


def aeff(name):
    i = _opt(ids.ABILITIES, name)
    return ids.ABILITY_BASE + i - 1 if i > 0 else NEVER


def ieff(name):
    i = _opt(ids.ITEMS, name)
    return ids.ITEM_BASE + i - 1 if i > 0 else NEVER


def mid(name):
    i = _opt(ids.MOVES, name)
    return i if i > 0 else NEVER


def item_of(e):
    """ItemId of an EffectId (0 if not an item)."""
    e = jnp.asarray(e, I32)
    return jnp.where((e >= ids.ITEM_BASE) & (e < ids.ITEM_BASE + len(ids.ITEMS) - 1), e - ids.ITEM_BASE + 1, 0)


def ability_of(e):
    """AbilityId of an EffectId (0 if not an ability)."""
    e = jnp.asarray(e, I32)
    return jnp.where((e >= ids.ABILITY_BASE) & (e < ids.ABILITY_BASE + len(ids.ABILITIES) - 1),
                     e - ids.ABILITY_BASE + 1, 0)


def _isin(x, names, conv):
    vals = [conv(n) for n in names]
    vals = [v for v in vals if v > 0]
    if not vals:
        return jnp.zeros((), bool)
    return jnp.any(jnp.asarray(x, I32) == jnp.asarray(vals, I32))


OTHER_ITEMS = ("rockyhelmet", "jabocaberry", "rowapberry")
OTHER_ABILITIES = ("roughskin", "ironbarbs", "aftermath", "innardsout", "liquidooze", "baddreams", "hospitality")
ABILITY_MOVES = ("skillswap", "entrainment", "worryseed", "simplebeam", "roleplay", "doodle")
CONTACT_ABILITY = ("mummy", "wanderingspirit", "lingeringaroma")


def decode(rec, prev, dex):
    """One record -> reveals (ref, value) for item / ability / ability2 / move, taints (ref, bits) x3, gone / ungone
    refs, and the new `prev` (last MOVE of the turn). rec: i32[8] [t, kind, actor, target, move, v1, v2, flags]."""
    kind, a, t, mv, v1, fl = rec[1], rec[2], rec[3], rec[4], rec[5], rec[7]
    is_ = lambda k: kind == k  # noqa: E731
    frisk = aeff("frisk")
    it_m, ab_m = item_of(mv), ability_of(mv)
    from_ = (is_(EV.EV_DAMAGE) | is_(EV.EV_HEAL)) & ((fl & EV.F_FROM) != 0)
    item_ok = is_(EV.EV_ITEM) & ((v1 == 0) | (v1 == frisk))
    c_item = is_(EV.EV_ENDITEM) | item_ok | is_(EV.EV_MEGA) | is_(EV.EV_ACTIVATE) | \
        (from_ & ~_isin(it_m, OTHER_ITEMS, lambda n: _opt(ids.ITEMS, n)))
    item = jnp.where(c_item, it_m, 0)
    item = jnp.where(is_(EV.EV_STATUS) & ((fl & EV.F_FROM_ITEM) != 0), item_of(v1), item)
    c_ab = is_(EV.EV_ABILITY) | is_(EV.EV_ACTIVATE) | is_(EV.EV_BLOCK) | \
        (from_ & ~_isin(ab_m, OTHER_ABILITIES, lambda n: _opt(ids.ABILITIES, n)))
    ab = jnp.where(c_ab, ab_m, 0)
    lev = _opt(ids.ABILITIES, "levitate")
    ab = jnp.where(is_(EV.EV_IMMUNE), jnp.where((fl & EV.F_LEVITATE) != 0, max(lev, 0), ability_of(v1)), ab)
    ab = jnp.where(is_(EV.EV_FAIL) & ((fl & EV.F_FAIL_UNBOOST) != 0), ability_of(v1), ab)
    ab_ref = jnp.where(is_(EV.EV_BLOCK) & (t >= 0), t, a)
    ab2 = jnp.where(is_(EV.EV_ITEM) & (v1 == frisk), max(_opt(ids.ABILITIES, "frisk"), 0), 0)
    # moves
    same_turn = prev[0] >= 0
    called = same_turn & (prev[0] == a)
    status = dex.move_category[jnp.clip(mv, 0, dex.move_category.shape[0] - 1)] == ids.CAT_STATUS
    reflect = same_turn & (mv == prev[1]) & (prev[2] == a) & (t == prev[0]) & status     # only status moves bounce
    move = jnp.where(is_(EV.EV_MOVE) & (mv > 0) & (mv != ids.MOVE_STRUGGLE) & ~called & ~reflect, mv, 0)
    prev2 = jnp.where(is_(EV.EV_MOVE), jnp.stack([a, mv, t]), jnp.where(is_(EV.EV_TURN), -1, prev))
    # taints
    ab_move = is_(EV.EV_MOVE) & _isin(mv, ABILITY_MOVES, mid)
    t1 = (jnp.where(is_(EV.EV_ITEM) & ~item_ok, a, jnp.where(ab_move, a, jnp.where(is_(EV.EV_TRANSFORM) | is_(EV.EV_MEGA), a, -1))),
          jnp.where(is_(EV.EV_ITEM), T_ITEM, jnp.where(is_(EV.EV_TRANSFORM), T_ABILITY | T_MOVES, T_ABILITY)))
    contact_ab = is_(EV.EV_ACTIVATE) & _isin(mv, CONTACT_ABILITY, aeff)
    t2 = (jnp.where(ab_move, t, jnp.where(contact_ab, prev[0], -1)), jnp.asarray(T_ABILITY))
    wander = is_(EV.EV_ACTIVATE) & (mv == aeff("wanderingspirit"))
    t3 = (jnp.where(wander, a, -1), jnp.asarray(T_ABILITY))
    gone = jnp.where(is_(EV.EV_ENDITEM), a, -1)
    ungone = jnp.where(is_(EV.EV_ITEM), a, -1)
    return dict(item=(a, item), ab=(ab_ref, ab, is_(EV.EV_ABILITY)), ab2=(t, ab2, jnp.zeros((), bool)),
                move=(a, move), taints=(t1, t2, t3), gone=gone, ungone=ungone, prev=prev2)


def sheet_of(st: S.State, ref):
    """(side, sheet index, ok) of a battle ref (side*4 + brought index)."""
    ref = jnp.asarray(ref, I32)
    r = jnp.clip(ref, 0, 7)
    side = r // 4
    sh = st.sides.brought_sheet_idx[side, r % 4].astype(I32)
    return side, jnp.maximum(sh, 0), (ref >= 0) & (ref < 8) & (sh >= 0)


def _hot(side, sh, ok):
    return (jnp.arange(2)[:, None] == side) & (jnp.arange(6)[None, :] == sh) & ok


def legal_ability(dex, species, ab, from_ability_line):
    """`ab` is one of the species' abilities; an '-ability' line of a Trace-capable species is ambiguous."""
    sa = dex.species_abilities[species].astype(I32)
    legal = jnp.any(sa == ab)
    tr = _opt(ids.ABILITIES, "trace")
    trace_cap = jnp.any(sa == tr) if tr > 0 else jnp.zeros((), bool)
    return legal & ~(from_ability_line & trace_cap & (ab != tr))


def fold(rev: S.Revealed, rec, st: S.State, dex) -> S.Revealed:
    """Fold one record (i32[8]) into `rev`."""
    d = decode(rec, rev.prev, dex)
    taint = rev.taint.astype(I32)
    item, ability, moves, over = rev.item, rev.ability, rev.moves, rev.overflow
    # item
    s, i, ok = sheet_of(st, d["item"][0])
    v = d["item"][1]
    acc = ok & (v > 0) & (item[s, i] == 0) & ((taint[s, i] & T_ITEM) == 0)
    item = jnp.where(_hot(s, i, acc), v, item.astype(I32)).astype(I16)
    # abilities
    for key in ("ab", "ab2"):
        ref, v, line = d[key]
        s, i, ok = sheet_of(st, ref)
        sp = st.team.species[s, i].astype(I32)
        acc = ok & (v > 0) & (ability[s, i] == 0) & ((taint[s, i] & T_ABILITY) == 0) & legal_ability(dex, sp, v, line)
        ability = jnp.where(_hot(s, i, acc), v, ability.astype(I32)).astype(I16)
    # move
    s, i, ok = sheet_of(st, d["move"][0])
    v = d["move"][1]
    cur = moves[s, i].astype(I32)
    present = jnp.any(cur == v)
    n = jnp.sum((cur > 0).astype(I32))
    acc = ok & (v > 0) & ((taint[s, i] & T_MOVES) == 0) & ~present
    over = over | (acc & (n >= 4))
    put = _hot(s, i, acc & (n < 4))[:, :, None] & (jnp.arange(4) == n)[None, None, :]
    moves = jnp.where(put, v, moves.astype(I32)).astype(I16)
    # taints (after this record's reveals) and the public item-gone bit
    for ref, bits in d["taints"]:
        s, i, ok = sheet_of(st, ref)
        taint = jnp.where(_hot(s, i, ok), taint | bits, taint)
    s, i, ok = sheet_of(st, d["ungone"])
    taint = jnp.where(_hot(s, i, ok), taint & ~T_GONE, taint)
    s, i, ok = sheet_of(st, d["gone"])
    taint = jnp.where(_hot(s, i, ok), taint | T_GONE, taint)
    return rev.replace(item=item, ability=ability, moves=moves, taint=taint.astype(I8), prev=d["prev"].astype(I32),
                       overflow=over)


def update(st: S.State, dex) -> S.State:
    """Fold the records written since the last update (PublicEvents absolute indices [cursor, count))."""
    ev = st.events
    rev = revealed(st)
    start = jnp.maximum(rev.cursor, ev.count - S.NE)
    rev = rev.replace(overflow=rev.overflow | (rev.cursor < ev.count - S.NE))

    def body(j, rv):
        a = start + j
        rec = ev.buf[a % S.NE].astype(I32)
        new = fold(rv, rec, st, dex)
        return jax.tree_util.tree_map(lambda x, y: jnp.where(a < ev.count, x, y), new, rv)
    rev = lax.fori_loop(0, S.NE, body, rev)
    return st.replace(events=ev.replace(rev=S.pack_revealed(rev.replace(cursor=ev.count))))


def revealed(st: S.State) -> S.Revealed:
    """The unpacked Bo1 reveals of a state."""
    return S.unpack_revealed(st.events.rev)


def known_bits(rev: S.Revealed):
    """i32[2, 6]: bit 0 item, bit 1 ability, bit 2 + j move j (reveal order) known."""
    b = (rev.item > 0).astype(I32) | ((rev.ability > 0).astype(I32) << 1)
    for j in range(4):
        b = b | ((rev.moves[:, :, j] > 0).astype(I32) << (2 + j))
    return b
